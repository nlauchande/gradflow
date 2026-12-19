"""Tests for the control panel (`gradflo start --panel`): who may use it, what it
reports, and a model deployed and stopped through it for real."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

import mlflow
import pytest

from gradflo import cli, local, panel

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TOKEN = "test-token"


class FakeProc:
    def poll(self):
        return None


@pytest.fixture
def served(tmp_path, trained, monkeypatch):
    """A running panel over the `trained` store: (panel, base URL, run)."""
    uri, run_id, _ = trained
    model_id = mlflow.get_run(run_id).outputs.model_outputs[-1].model_id
    run = {"run_id": run_id, "name": "ridge", "model_id": model_id}
    # The test store is a file, not a server, so the run list is supplied.
    monkeypatch.setattr(panel, "recent_runs", lambda *a, **k: [run])
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    p = panel.Panel(
        root=tmp_path, state=tmp_path / ".gradflo", token=TOKEN, env=os.environ.copy(),
        tracking_uri=uri,
        services=[{"name": "JupyterLab", "url": "http://127.0.0.1:1/lab?token=x",
                   "proc": FakeProc(), "note": ""},
                  {"name": "MLflow", "url": "https://mlflow.example.com", "proc": None,
                   "note": ""}])
    url = p.start(0)
    try:
        yield p, url.split("/?")[0], run
    finally:
        local.stop_processes(*p.close())


def request(base, path, body=None, token=TOKEN, host=None):
    req = urllib.request.Request(
        base + path, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    if token:
        req.add_header("X-Gradflo-Token", token)
    if host:
        req.add_header("Host", host)
    try:
        with LOCAL.open(req, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_start_has_a_panel_flag():
    assert cli.build_parser().parse_args(["start"]).panel is False
    assert cli.build_parser().parse_args(["start", "--panel"]).panel is True


def test_page_needs_the_token(served):
    _, base, _ = served
    assert request(base, "/", token=None)[0] == 403
    assert request(base, "/?token=wrong", token=None)[0] == 403
    status, body = request(base, f"/?token={TOKEN}", token=None)
    assert status == 200 and b"gradflo" in body


def test_api_needs_the_token_and_a_local_host_name(served):
    p, base, _ = served
    assert request(base, "/api/status", token=None)[0] == 403
    assert request(base, "/api/stop", {}, token="wrong")[0] == 403
    # A website that points its own name at 127.0.0.1 is refused, token or not.
    assert request(base, "/api/stop", {}, host=f"evil.example:{p.port}")[0] == 403
    assert not p.stop_requested.is_set()


def test_status_lists_services_and_runs(served):
    _, base, run = served
    status, body = request(base, "/api/status")
    data = json.loads(body)
    assert status == 200
    assert [(s["name"], s["state"]) for s in data["services"]] == [
        ("JupyterLab", "running"), ("MLflow", "remote")]
    assert data["runs"] == [run] and data["deployments"] == []


def test_stop_asks_gradflo_to_shut_down(served):
    p, base, _ = served
    assert request(base, "/api/stop", {})[0] == 200
    assert p.stop_requested.is_set()
    assert json.loads(request(base, "/api/status")[1])["stopping"] is True


def test_deploy_rejects_anything_but_a_run_and_its_model(served):
    p, base, run = served
    bad = {"run_id": run["run_id"], "model_id": "models:/x; rm -rf ~"}
    assert request(base, "/api/deploy", bad)[0] == 400
    assert request(base, "/api/deployments/stop", {"id": "nope"})[0] == 404
    assert p.deployments == {}


def test_deploy_serves_the_model_and_stop_ends_it(served, trained):
    p, base, run = served
    _, _, X = trained
    status, body = request(base, "/api/deploy", {**run, "run_name": run["name"]})
    dep = json.loads(body)
    assert status == 200 and dep["state"] == "starting"
    # Asking again while it runs does not start a second server.
    assert json.loads(request(base, "/api/deploy", run)[1])["id"] == dep["id"]

    deadline = time.monotonic() + 120
    while dep["state"] == "starting" and time.monotonic() < deadline:
        time.sleep(0.5)
        dep = json.loads(request(base, "/api/status")[1])["deployments"][0]
    assert dep["state"] == "running", dep.get("error")

    payload = {"dataframe_split": X.head(2).to_dict(orient="split")}
    payload["dataframe_split"].pop("index")
    req = urllib.request.Request(dep["endpoint"], data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with LOCAL.open(req, timeout=30) as response:
        assert len(json.load(response)["predictions"]) == 2

    proc = p.deployments[dep["id"]]["proc"]
    assert request(base, "/api/deployments/stop", {"id": dep["id"]})[0] == 200
    assert proc.poll() is not None
    assert json.loads(request(base, "/api/status")[1])["deployments"] == []
