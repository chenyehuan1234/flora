import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import create_app
from backend.sweep_types import SweepRequest
from engine.datasets.registry import ensure_digits

CFG = {"epochs": 1, "batch_size": 256, "augment": {"size": 8}, "model": {"name": "MeadowMLP"}}


@pytest.mark.parametrize(
    "axes", [{"lr": [0.1, 0.1]}, {"lr": [0]}, {"seed": []}, {"bad.key": [1]}, {"optimizer": ["bad"]}]
)
def test_bad_axis(axes):
    with pytest.raises(ValidationError):
        SweepRequest(config=CFG, axes=axes)


def test_random_without_replacement(workspace):
    from backend.services.sweeps import fixed

    req = SweepRequest(config=CFG, method="random", axes={"lr": [0.001, 0.01], "seed": [1, 3, 5]})
    assert req.count() == 6
    values = [fixed(req, i) for i in range(req.count())]
    assert values == [fixed(req, i) for i in range(req.count())]
    assert len(set(tuple(sorted(d.items())) for d in values)) == 6


@pytest.mark.parametrize("method", ["grid", "optuna"])
def test_two_real_runs_serial_and_scored(workspace, method):
    ensure_digits()
    with TestClient(create_app(), base_url="http://127.0.0.1") as c:
        c.headers["X-Flora-Token"] = c.get("/api/session").json()["token"]
        request = {"config": CFG, "method": method, "axes": {"lr": [0.001, 0.01]}, "trials": 2}
        posted = c.post("/api/sweeps", json=request)
        assert posted.is_success, posted.text
        stop = time.monotonic() + 110
        while time.monotonic() < stop:
            s = c.get("/api/sweeps").json()[0]
            assert len(c.app.state.control.active) <= 1
            if s["status"] in ["failed", "completed"]:
                break
            time.sleep(0.25)
        assert s["status"] == "completed", s
        assert len(s["trials"]) == 2 and all(t["loss"] is not None for t in s["trials"])
        for t in s["trials"]:
            r = c.get("/api/runs/" + t["run"]).json()
            assert r["config"]["lr"] == t["values"]["lr"] and r["latest"]["loss"] == t["loss"]
        assert len(c.get("/api/runs").json()) == 2
