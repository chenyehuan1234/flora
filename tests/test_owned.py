import os
import time

from fastapi.testclient import TestClient

from backend.app import create_app
from engine.datasets.registry import ensure_digits


def test_only_owned_training(workspace):
    ensure_digits()
    with TestClient(create_app(), base_url="http://127.0.0.1") as c:
        c.headers["X-Flora-Token"] = c.get("/api/session").json()["token"]
        run = c.post("/api/runs", json={"config": {"epochs": 90}})
        rid = run.json()["id"]
        until = time.monotonic() + 30
        while time.monotonic() < until:
            records = c.get("/api/system").json()["workers"]
            if records:
                break
            time.sleep(0.25)
        assert len(records) == 1 and records[0]["run"] == rid
        target = records[0]
        route = "/api/system/workers/" + rid + "/stop"
        assert c.post(route, json={"pid": os.getpid(), "created": target["created"]}).status_code == 400
        assert (
            c.post(route, json={"pid": target["pid"], "created": target["created"] + 1000}).status_code
            == 400
        )
        assert c.post(route, json={"pid": target["pid"], "created": target["created"]}).is_success
        assert c.get("/api/runs/" + rid).json()["state"]["status"] == "stopped"
        assert (
            c.post(route, json={"pid": target["pid"], "created": target["created"]}).status_code == 400
        )
