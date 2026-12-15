import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from engine.config import RunConfig
from engine.datasets.registry import ensure_digits


@pytest.fixture
def client(workspace):
    ensure_digits()
    with TestClient(create_app(), base_url="http://127.0.0.1") as c:
        c.headers["X-Flora-Token"] = c.get("/api/session").json()["token"]
        yield c


def test_backend_no_torch(workspace):
    data = subprocess.check_output(
        [sys.executable, "-c", "import backend.app,sys; print('torch' in sys.modules)"], text=True
    )
    assert data.strip() == "False"


def test_refuse_cross_origin_and_untrusted(client):
    r = client.post("/api/runs", json={}, headers={"origin": "https://example.invalid"})
    assert r.status_code == 403
    r = client.post("/api/runs", json={"config": {"model": {"provider": "custom", "code": "pass"}}})
    assert r.status_code == 400
    assert client.get("/api/runs/notexists").status_code == 404
    assert client.post("/api/jobs", json={"task": {"kind": "init", "extra": 1}}).status_code == 422
    client.headers.pop("X-Flora-Token")
    assert client.post("/api/runs", json={"config": {}}).status_code == 403
    assert client.get("/api/session", headers={"host": "invalid.host"}).status_code == 400


def test_presets_and_monitors(client):
    cfg = RunConfig().model_dump(mode="json")
    assert client.post("/api/presets", json={"name": "trial", "config": cfg}).status_code == 200
    assert client.get("/api/presets").json()[0]["config"] == cfg
    assert client.get("/api/system").json()["cpu"]
    assert client.get("/api/datasets").json()[0]["count"] == 1797
    assert client.get("/api/runs").json() == []


def wait_for(client, id_, statuses, timeout=90):
    until = time.time() + timeout
    while time.time() < until:
        row = client.get("/api/runs/" + id_).json()
        state = row["state"]
        if state["status"] in statuses:
            return row
        assert state["status"] != "failed", state
        time.sleep(0.15)
    raise TimeoutError(str(row))


@pytest.mark.slow
def test_api_start_pause_resume(client):
    cfg = {"epochs": 1, "batch_size": 128, "augment": {"size": 8}}
    q = client.post("/api/runs", json={"config": cfg})
    assert q.status_code == 200, q.text
    rid = q.json()["id"]
    wait_for(client, rid, {"running"})
    assert client.post(f"/api/runs/{rid}/pause").status_code == 200
    wait_for(client, rid, {"paused"})
    assert client.post(f"/api/runs/{rid}/resume").status_code == 200
    done = wait_for(client, rid, {"completed"})
    assert done["latest"]["event"] == "val"
    assert "engine-source.zip" in done["files"] and "environment.json" in done["files"]
    assert client.get(f"/api/runs/{rid}/file/engine-source.zip").content.startswith(b"PK")
    assert client.get(f"/api/runs/{rid}/file/db.sqlite").status_code == 422
    assert client.get(f"/api/runs/{rid}/metrics").json()[-1]["event"] == "val"
    assert client.get(f"/api/runs/{rid}/logs").json()["lines"]
    token = client.headers["X-Flora-Token"]
    with client.websocket_connect(f"ws://127.0.0.1/ws/runs/{rid}", subprotocols=["flora", token]) as ws:
        assert ws.receive_json()["metrics"][-1]["event"] == "val"
