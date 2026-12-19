"""The control panel: `gradflo start --panel` (experimental).

A single page, served on 127.0.0.1 by the `gradflo start` process itself, that

- shows what is running and links to JupyterLab and MLflow,
- lists recent MLflow runs and serves a run's model in real time with one click
  (the same `mlflow models serve` that `gradflo deploy --mode realtime` starts),
- stops everything.

It does not browse files (JupyterLab does) or show runs in depth (MLflow does).

The panel can start and stop processes, so every request must carry the same
token JupyterLab uses, and must be addressed to 127.0.0.1 or localhost. That
keeps other websites open in the browser, and other users of the machine, out.
This module uses only the standard library.
"""

from __future__ import annotations

import base64
import json
import re
import secrets
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gradflo import __version__, local
from gradflo import deploy as d

PAGE = Path(__file__).with_name("panel.html")
FIRST_DEPLOY_PORT = 5050
_MODEL_ID = re.compile(r"^m-[0-9a-f]{32}$")
_LOOPBACK = ("127.0.0.1", "localhost", "[::1]")


class PanelError(Exception):
    """A request the panel cannot carry out; the message is shown on the page."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------- mlflow ---


def _mlflow(tracking_uri: str, path: str, payload: dict, env: dict[str, str]) -> dict:
    request = urllib.request.Request(
        f"{tracking_uri.rstrip('/')}/api/2.0/mlflow/{path}",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    user, password = env.get("MLFLOW_TRACKING_USERNAME"), env.get("MLFLOW_TRACKING_PASSWORD")
    if user and password:
        basic = base64.b64encode(f"{user}:{password}".encode()).decode()
        request.add_header("Authorization", f"Basic {basic}")
    host = urllib.parse.urlsplit(tracking_uri).hostname or ""
    # The local server is reached directly; a remote one through any proxy set.
    direct = host in ("127.0.0.1", "localhost", "::1")
    opener = local.LOCAL if direct else urllib.request.build_opener()
    with opener.open(request, timeout=5) as response:
        return json.load(response)


def recent_runs(tracking_uri: str, env: dict[str, str], limit: int = 12) -> list[dict]:
    """The newest runs across all experiments, with the model each one logged."""
    experiments = _mlflow(tracking_uri, "experiments/search", {"max_results": 1000}, env)
    names = {e["experiment_id"]: e["name"] for e in experiments.get("experiments", [])}
    if not names:
        return []
    found = _mlflow(tracking_uri, "runs/search", {
        "experiment_ids": list(names), "max_results": limit,
        "order_by": ["attributes.start_time DESC"]}, env)
    runs = []
    for run in found.get("runs", []):
        info, data = run["info"], run.get("data", {})
        models = run.get("outputs", {}).get("model_outputs", [])
        runs.append({
            "run_id": info["run_id"],
            "name": info.get("run_name") or info["run_id"][:8],
            "experiment": names.get(info["experiment_id"], info["experiment_id"]),
            "status": info.get("status", ""),
            "started": info.get("start_time"),
            "metrics": [{"key": m["key"], "value": m["value"]}
                        for m in data.get("metrics", [])[:3]],
            "model_id": models[-1]["model_id"] if models else None,
            "url": f"{tracking_uri.rstrip('/')}/#/experiments/"
                   f"{info['experiment_id']}/runs/{info['run_id']}",
        })
    return runs


# ----------------------------------------------------------------- panel ---


class Panel:
    """The panel's state and its HTTP server, which runs in a background thread."""

    def __init__(self, *, root: Path, state: Path, token: str, env: dict[str, str],
                 tracking_uri: str, services: list[dict]):
        self.root, self.state, self.token, self.env = root, state, token, env
        self.tracking_uri = tracking_uri
        self.services = services  # each: name, url, proc (None if not ours), note
        self.stop_requested = threading.Event()
        self.deployments: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.server: ThreadingHTTPServer | None = None
        self.port = 0

    def start(self, port: int) -> str:
        self.server = ThreadingHTTPServer((local.HOST, port), _handler(self))
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://{local.HOST}:{self.port}/?token={self.token}"

    def close(self) -> list[subprocess.Popen]:
        """Stop answering, and hand back the model servers still to be stopped."""
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        with self.lock:
            return [dep["proc"] for dep in self.deployments.values()]

    # ------------------------------------------------------------ status ---

    def status(self) -> dict:
        services = []
        for service in self.services:
            proc = service["proc"]
            services.append({
                "name": service["name"], "url": service["url"], "note": service["note"],
                "state": "remote" if proc is None else
                         "running" if proc.poll() is None else "stopped",
            })
        try:
            runs, runs_error = recent_runs(self.tracking_uri, self.env), None
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            runs, runs_error = [], f"Could not read runs from MLflow: {exc}"
        with self.lock:
            deployments = [self._describe(dep) for dep in self.deployments.values()]
        return {"version": __version__, "project": str(self.root),
                "stopping": self.stop_requested.is_set(), "services": services,
                "runs": runs, "runs_error": runs_error, "deployments": deployments}

    def _describe(self, dep: dict) -> dict:
        proc = dep["proc"]
        if proc.poll() is not None:
            dep["state"] = "failed"
        elif dep["state"] == "starting":
            try:
                with local.LOCAL.open(f"http://{local.HOST}:{dep['port']}/ping", timeout=1):
                    dep["state"] = "running"
            except (urllib.error.URLError, OSError):
                pass
        out = {k: dep[k] for k in ("id", "run_id", "run_name", "model_uri", "port", "state")}
        out["endpoint"] = f"http://{local.HOST}:{dep['port']}/invocations"
        out["log"] = str(dep["log"].relative_to(self.root))
        if dep["state"] == "failed":
            out["error"] = local.tail(dep["log"], 12)
        return out

    # ----------------------------------------------------------- actions ---

    def deploy(self, run_id: str, model_id: str, run_name: str = "") -> dict:
        """Serve a run's model on the next free port, as `gradflo deploy` would."""
        if not d._RUN_ID.match(run_id) or not _MODEL_ID.match(model_id):
            raise PanelError("That does not look like an MLflow run and model.")
        with self.lock:
            for dep in self.deployments.values():
                if dep["model_id"] == model_id and dep["proc"].poll() is None:
                    return self._describe(dep)
            taken = {dep["port"] for dep in self.deployments.values()
                     if dep["proc"].poll() is None}
            port = FIRST_DEPLOY_PORT
            while port in taken or local.free_port(port) != port:
                port += 1
            spec = d.DeploySpec(run=f"models:/{model_id}", mode="realtime", port=port)
            log = self.state / "logs" / f"deploy-{port}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_bytes(b"")  # one deployment per log file
            env = {**self.env, "MLFLOW_TRACKING_URI": self.tracking_uri}
            proc = local.spawn(d.serve_command(spec), log, env, self.root)
            dep = {"id": secrets.token_hex(4), "run_id": run_id, "model_id": model_id,
                   "run_name": str(run_name)[:80] or run_id[:8], "model_uri": spec.model_uri,
                   "port": port, "proc": proc, "log": log, "state": "starting"}
            self.deployments[dep["id"]] = dep
            return self._describe(dep)

    def stop_deployment(self, deployment_id: str) -> None:
        with self.lock:
            dep = self.deployments.pop(deployment_id, None)
        if dep is None:
            raise PanelError("That deployment is no longer running.", 404)
        local.stop_processes(dep["proc"])

    def request_stop(self) -> None:
        """Ask `gradflo start` to shut everything down, as Ctrl-C would."""
        self.stop_requested.set()


# ------------------------------------------------------------------ http ---


def _handler(panel: Panel) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "gradflo-panel"

        def log_message(self, format, *args):  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, status: int = 200) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _allowed(self, token: str | None) -> bool:
            """Only this machine's browser, holding the token, may use the panel.

            The Host check stops a website that points its own domain name at
            127.0.0.1 from talking to the panel.
            """
            host = self.headers.get("Host", "")
            if host not in {f"{name}:{panel.port}" for name in _LOOPBACK}:
                return False
            return bool(token) and secrets.compare_digest(token.encode(), panel.token.encode())

        def do_GET(self) -> None:
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/":
                token = urllib.parse.parse_qs(url.query).get("token", [None])[0]
                if not self._allowed(token):
                    self._send(403, b"Open the Panel address that `gradflo start --panel` "
                                    b"printed: it includes the token.\n", "text/plain")
                    return
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/status":
                if not self._allowed(self.headers.get("X-Gradflo-Token")):
                    self._json({"error": "Not allowed."}, 403)
                    return
                self._json(panel.status())
            else:
                self._send(404, b"Not found.\n", "text/plain")

        def do_POST(self) -> None:
            if not self._allowed(self.headers.get("X-Gradflo-Token")):
                self._json({"error": "Not allowed."}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 65536:
                    raise PanelError("Request too large.", 413)
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
                path = urllib.parse.urlsplit(self.path).path
                if path == "/api/deploy":
                    result = panel.deploy(str(body.get("run_id", "")),
                                          str(body.get("model_id", "")),
                                          str(body.get("run_name", "")))
                elif path == "/api/deployments/stop":
                    panel.stop_deployment(str(body.get("id", "")))
                    result = {"ok": True}
                elif path == "/api/stop":
                    panel.request_stop()
                    result = {"ok": True}
                else:
                    raise PanelError("Not found.", 404)
            except PanelError as exc:
                self._json({"error": str(exc)}, exc.status)
            except ValueError:
                self._json({"error": "The request was not valid JSON."}, 400)
            else:
                self._json(result)

    return Handler
