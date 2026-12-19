"""The local environment: `gradflo start` and `gradflo check`.

    gradflo start    start MLflow and JupyterLab, wired together
                     (--panel adds a small control panel, see panel.py)
    gradflo check    run the project's scripts and notebooks as a smoke test

Both work on the project in the current directory. Settings come from the
environment or the project's optional `.env` file (see `.env.example`). This
module uses only the standard library.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"
WINDOWS = os.name == "nt"

# Talk to the local servers directly, even if the machine has an HTTP proxy set.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Scripts a template can have, and the module each optional template needs.
SCRIPTS = ("train.py", "evaluate.py")
OPTIONAL = {"vision": "torch", "llm": "openai"}
# Folders `gradflo check` never looks into.
SKIP_DIRS = {"node_modules", "site-packages", "__pycache__", "build", "dist"}


# --------------------------------------------------------------- helpers ---


def project_root(start: Path | None = None) -> Path:
    """The project the command was run in: the nearest folder, from the current
    one upwards, that has a `pyproject.toml`. Otherwise the current folder."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    return here


def child_env() -> dict[str, str]:
    """The environment for everything gradflo launches."""
    env = os.environ.copy()
    # Notebooks and scripts must reach the local MLflow server directly,
    # even on a machine that sends other traffic through an HTTP proxy.
    for name in ("NO_PROXY", "no_proxy"):
        env[name] = ",".join(filter(None, [env.get(name), "127.0.0.1", "localhost"]))
    # MLflow prints emoji, which the default Windows text encoding cannot write
    # to a file or a pipe.
    env.setdefault("PYTHONUTF8", "1")
    return env


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines into the environment. Real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def free_port(preferred: int) -> int:
    """Return `preferred` if it is free, otherwise the next free port."""
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((HOST, port))
            except OSError:
                continue
            return port
    sys.exit(f"No free port found in {preferred}-{preferred + 49}.")


def spawn(cmd: list[str], log: Path, env: dict[str, str], cwd: Path) -> subprocess.Popen:
    """Start a background process in its own group, logging to a file."""
    log.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict = {}
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    with log.open("ab") as out:
        return subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env=env, cwd=cwd, **kwargs,
        )


def stop(*procs: subprocess.Popen | None) -> None:
    """Stop processes started by spawn(), including their children."""
    # A second Ctrl-C must not interrupt the clean-up and leave servers behind.
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    stop_processes(*procs)


def stop_processes(*procs: subprocess.Popen | None) -> None:
    """Stop processes started by spawn(), including their children. Unlike
    stop(), this leaves signal handling alone, so any thread can call it."""
    running = [p for p in procs if p is not None and p.poll() is None]
    for force in (False, True):
        for proc in running:
            if proc.poll() is not None:
                continue
            if WINDOWS:
                subprocess.run(
                    ["taskkill", "/T", "/PID", str(proc.pid)] + (["/F"] if force else []),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 8
        for proc in running:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass


def tail(log: Path, lines: int = 25) -> str:
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def wait_until_up(url: str, proc: subprocess.Popen, log: Path, name: str,
                  timeout: float = 180) -> None:
    """Block until `url` answers, or exit with the log if the process dies."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            sys.exit(f"{name} stopped while starting. Last log lines:\n\n{tail(log)}")
        try:
            with LOCAL.open(url, timeout=3):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    stop(proc)
    sys.exit(f"{name} did not answer within {timeout:.0f}s. Last log lines:\n\n{tail(log)}")


def start_mlflow(state: Path, preferred_port: int, env: dict[str, str], cwd: Path,
                 ) -> tuple[subprocess.Popen, str, Path]:
    """Start a local MLflow server that keeps its data under `state`."""
    state.mkdir(parents=True, exist_ok=True)
    # MLflow's background job workers (used by a few GenAI features in its UI)
    # take about 2 GB of memory. Off unless asked for in .env.
    env = {"MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false", **env}
    port = free_port(preferred_port)
    uri = f"http://{HOST}:{port}"
    log = state / "logs" / "mlflow.log"
    proc = spawn(
        [
            sys.executable, "-m", "mlflow", "server",
            "--host", HOST, "--port", str(port), "--workers", "2",
            "--backend-store-uri", f"sqlite:///{(state / 'mlflow.db').as_posix()}",
            "--artifacts-destination", (state / "artifacts").as_uri(),
        ],
        log, env, cwd,
    )
    wait_until_up(f"{uri}/health", proc, log, "MLflow")
    return proc, uri, log


def jupyter_token(state: Path) -> str:
    """A login token that stays the same between restarts."""
    if os.environ.get("JUPYTER_TOKEN"):
        return os.environ["JUPYTER_TOKEN"]
    path = state / "jupyter_token"
    if not path.exists():
        state.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(24), encoding="utf-8")
        path.chmod(0o600)
    return path.read_text(encoding="utf-8").strip()


def stop_on_signals() -> None:
    """Shut down cleanly when terminated or when the terminal is closed."""
    def handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handler)  # also when started in the background
    signal.signal(signal.SIGTERM, handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, handler)


# ----------------------------------------------------------------- start ---


def cmd_start(args: argparse.Namespace) -> int:
    require_environment()
    root = project_root()
    state = root / ".gradflo"
    load_dotenv(root / ".env")
    env = child_env()
    mlflow_proc = jupyter_proc = panel = None
    mlflow_log = None
    stop_on_signals()
    try:
        remote = env.get("MLFLOW_TRACKING_URI")
        if remote:
            tracking_uri = remote
        else:
            print("Starting MLflow ...", flush=True)
            port = int(env.get("MLFLOW_PORT", "5001"))
            mlflow_proc, tracking_uri, mlflow_log = start_mlflow(state, port, env, root)
            env["MLFLOW_TRACKING_URI"] = tracking_uri

        print("Starting JupyterLab ...", flush=True)
        token = jupyter_token(state)
        port = free_port(int(env.get("JUPYTER_PORT", "8888")))
        env["JUPYTER_TOKEN"] = token
        jupyter_log = state / "logs" / "jupyter.log"
        jupyter_cmd = [
            sys.executable, "-m", "jupyterlab", "--no-browser",
            f"--ServerApp.ip={HOST}", f"--ServerApp.port={port}",
            "--ServerApp.port_retries=0", f"--ServerApp.root_dir={root}",
        ]
        if not WINDOWS and os.geteuid() == 0:  # e.g. inside a container
            jupyter_cmd.append("--allow-root")
        jupyter_proc = spawn(jupyter_cmd, jupyter_log, env, root)
        wait_until_up(f"http://{HOST}:{port}/api", jupyter_proc, jupyter_log, "JupyterLab")
        lab_url = f"http://{HOST}:{port}/lab?token={token}"

        watched = [("JupyterLab", jupyter_proc, jupyter_log)]
        if mlflow_proc is not None:
            watched.append(("MLflow", mlflow_proc, mlflow_log))

        panel_line = ""
        if args.panel:
            from gradflo.panel import Panel  # only loaded when asked for

            panel = Panel(
                root=root, state=state, token=token, env=env, tracking_uri=tracking_uri,
                services=[
                    {"name": "JupyterLab", "url": lab_url, "proc": jupyter_proc,
                     "note": "notebooks, files and terminals"},
                    {"name": "MLflow", "url": tracking_uri, "proc": mlflow_proc,
                     "note": "runs, metrics and models" if mlflow_proc else
                             "remote, from MLFLOW_TRACKING_URI"},
                ])
            panel_url = panel.start(free_port(int(env.get("PANEL_PORT", "8787"))))
            panel_line = f"  Panel       {panel_url}\n"

        where = "remote, from MLFLOW_TRACKING_URI" if remote else "local"
        print(
            "\ngradflo is running\n\n"
            f"{panel_line}"
            f"  JupyterLab  {lab_url}\n"
            f"  MLflow      {tracking_uri}  ({where})\n\n"
            f"  Project     {root}\n"
            "  Data and logs are in .gradflo/\n"
            "  To log from another terminal, set "
            f"MLFLOW_TRACKING_URI={tracking_uri}\n"
            "  Press Ctrl-C to stop.\n",
            flush=True,
        )
        if not args.no_browser:
            webbrowser.open(panel_url if panel else lab_url)

        while True:
            for name, proc, log in watched:
                if proc.poll() is not None:
                    print(f"{name} stopped unexpectedly. Last log lines:\n\n{tail(log)}")
                    return 1
            if panel and panel.stop_requested.is_set():
                print("\nStopped from the control panel.", flush=True)
                return 0
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping ...", flush=True)
        return 0
    finally:
        deployed = panel.close() if panel else []
        stop(*deployed, jupyter_proc, mlflow_proc)


# ----------------------------------------------------------------- check ---


def api(tracking_uri: str, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        f"{tracking_uri}/api/2.0/mlflow/{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with LOCAL.open(request, timeout=30) as response:
        return json.load(response)


def finished_runs_with_metrics(tracking_uri: str) -> int:
    """The number of finished runs, in any experiment, that logged a metric."""
    experiments = api(tracking_uri, "experiments/search", {"max_results": 1000})
    count = 0
    for experiment in experiments.get("experiments", []):
        runs = api(tracking_uri, "runs/search", {
            "experiment_ids": [experiment["experiment_id"]], "max_results": 1000,
        }).get("runs", [])
        count += sum(
            1 for run in runs
            if run["info"]["status"] == "FINISHED" and run["data"].get("metrics")
        )
    return count


def find_templates(root: Path) -> list[Path]:
    """Folders under `root` (and `root` itself) that hold a script and its notebook."""
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        if "walkthrough.ipynb" in files and any(s in files for s in SCRIPTS):
            found.append(Path(folder))
    return found


def run_step(label: str, cmd: list[str], env: dict[str, str], cwd: Path) -> bool:
    print(f"  {label} ... ", end="", flush=True)
    started = time.monotonic()
    result = subprocess.run(
        cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    )
    seconds = time.monotonic() - started
    if result.returncode == 0:
        print(f"ok ({seconds:.0f}s)", flush=True)
        return True
    print(f"FAILED ({seconds:.0f}s)\n", flush=True)
    print("\n".join(result.stdout.splitlines()[-40:]), flush=True)
    return False


def cmd_check(args: argparse.Namespace) -> int:
    """Run the project's scripts and notebooks against a throwaway MLflow server."""
    require_environment()
    root = project_root()
    load_dotenv(root / ".env")
    env = child_env()
    env.pop("MLFLOW_TRACKING_URI", None)  # never test against a real server
    env.update(GRADFLO_QUICK="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    stop_on_signals()

    templates = find_templates(root)
    if args.only:
        templates = [p for p in templates if p.name in args.only]
    if not templates:
        print(f"Nothing to check: no folder in {root} has a walkthrough.ipynb next to "
              f"a {' or '.join(SCRIPTS)}.")
        return 1
    failed: list[str] = []
    skipped: list[str] = []
    ran: list[str] = []
    mlflow_proc = fake_llm = None

    with tempfile.TemporaryDirectory(prefix="gradflo-check-", ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        try:
            print("Starting a temporary MLflow server ...", flush=True)
            mlflow_proc, tracking_uri, _ = start_mlflow(tmp_path / "state", 5101, env, tmp_path)
            env["MLFLOW_TRACKING_URI"] = tracking_uri

            for template in templates:
                name = template.name
                module = OPTIONAL.get(name)
                if module and importlib.util.find_spec(module) is None:
                    print(f"\n{name}: skipped ({module} is not installed)")
                    skipped.append(name)
                    continue
                print(f"\n{name}:", flush=True)

                if (template / "fake_llm.py").exists() and fake_llm is None:
                    # Deterministic stand-in for a model, so no download is needed.
                    port = free_port(5201)
                    fake_llm = spawn(
                        [sys.executable, str(template / "fake_llm.py"), "--port", str(port)],
                        tmp_path / "fake_llm.log", env, tmp_path,
                    )
                    wait_until_up(f"http://{HOST}:{port}/health", fake_llm,
                                  tmp_path / "fake_llm.log", "fake LLM", timeout=30)
                    env.update(LLM_BASE_URL=f"http://{HOST}:{port}/v1",
                               LLM_API_KEY="not-needed", LLM_MODEL="fake")

                before = finished_runs_with_metrics(tracking_uri)
                script = next(s for s in SCRIPTS if (template / s).exists())
                ok = run_step(script, [sys.executable, script], env, template)
                ok = ok and run_step(
                    "walkthrough.ipynb",
                    [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                     "--execute", "--ExecutePreprocessor.timeout=1800",
                     "--output-dir", str(tmp_path / "notebooks" / name), "walkthrough.ipynb"],
                    env, template,
                )
                if not ok:
                    failed.append(name)
                    continue
                recorded = finished_runs_with_metrics(tracking_uri) - before
                print(f"  runs recorded in MLflow: {recorded}")
                if recorded == 0:
                    failed.append(f"{name} (no finished run with metrics in MLflow)")
                else:
                    ran.append(name)
        except KeyboardInterrupt:
            print("\nInterrupted.")
            return 130
        finally:
            stop(fake_llm, mlflow_proc)

    print()
    if skipped:
        print(f"Skipped: {', '.join(skipped)}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    if not ran:
        print("Nothing was checked.")
        return 1
    print(f"All good: {', '.join(ran)}")
    return 0


def require_environment() -> None:
    if importlib.util.find_spec("mlflow") is None:
        sys.exit("MLflow is not installed in this environment. Run gradflo from inside "
                 "a project:\n\n    uv run gradflo start")
