"""Exercise the remote protocol with temporary peers, never paid infrastructure."""

import json
import shutil
import subprocess
import sys
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from engine.config import Augment, Compute, Recipe, RunConfig, Source
from engine.datasets.acquire import acquire
from engine.datasets.registry import ensure_digits
from engine.jobs import Task, execute
from engine.results import RemotePlan
from engine.store import read_json, snapshot


def tiny():
    return RunConfig(
        epochs=1,
        batch_size=128,
        augment=Augment(size=8),
        backend=Compute(kind="modal", gpu="T4", timeout=90, hourly_rate=0.8),
    )


def test_plan_is_offline_and_confirmed(workspace):
    ensure_digits()
    plan = RemotePlan.model_validate(execute(Task(kind="remote-plan", config=tiny())))
    assert plan.estimate_usd == pytest.approx(0.02) and plan.bytes > 0 and plan.files > 1
    with TestClient(create_app(), base_url="http://127.0.0.1") as c:
        c.headers["X-Flora-Token"] = c.get("/api/session").json()["token"]
        assert c.post("/api/runs", json={"config": tiny().model_dump(mode="json")}).status_code == 400
        assert not c.get("/api/runs").json()


def test_only_indexed_files(workspace, tmp_path):
    from engine.runners.bundle import pack

    path = tmp_path / "text.csv"
    path.write_text("text,label\n" + "A,x\nB,y\n" * 10)
    (tmp_path / "secret.txt").write_text("not-part-of-dataset")
    entry = acquire(Source(provider="local", location=str(path)))
    cfg = tiny().model_copy(update={"dataset": entry.id, "model": Recipe(name="ByteBloom")})
    run = snapshot(cfg)
    (run / "private.py").write_text("# Unwanted")
    archive = tmp_path / "bundle.zip"
    pack(run, archive, False)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert any(n.endswith("text.csv") for n in names)
        assert not any("secret" in n or "private" in n or ".env" in n or "root.json" in n for n in names)


def test_remote_peer_training_and_return(workspace, tmp_path):
    from engine.runners import peer
    from engine.runners.bundle import pack, restore

    run = snapshot(tiny())
    transfer = tmp_path / "peer"
    transfer.mkdir()
    pack(run, transfer / "input.zip", False)
    shutil.copyfile(peer.__file__, transfer / "peer.py")
    (transfer / "pause.request").touch()
    for resume in [False, True]:
        if resume:
            pack(run, transfer / "input.zip", True)
            (transfer / "pause.request").unlink(missing_ok=True)
        p = subprocess.run(
            [sys.executable, "-u", "peer.py", run.name, str(int(resume)), "90"],
            cwd=transfer,
            capture_output=True,
            text=True,
            timeout=100,
        )
        assert p.returncode == 0, p.stderr[-500:]
        events = [json.loads(s) for s in p.stdout.splitlines()]
        assert any(e.get("metrics") for e in events)
        restore(run, transfer / "result.zip")
        assert read_json(run / "state.json")["status"] == ("completed" if resume else "paused")
        assert (run / "ckpts/last.pt").is_file()
    assert read_json(run / "latest.json")["event"] == "val"
    from engine.export.playground import load

    load(run.name, "last.pt")


def test_unsafe_return_and_commands(workspace, tmp_path):
    from engine.runners.bundle import restore

    run = snapshot(tiny())
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../model.py", "not wanted")
    with pytest.raises(ValueError):
        restore(run, z)
    with pytest.raises(ValueError):
        Compute(kind="ssh", ssh_host="host", ssh_python="python; echo bad")
