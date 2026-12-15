import os

import pytest

from engine.config import Augment, RunConfig
from engine.runners.local import LocalRunner
from engine.store import read_json, snapshot


@pytest.mark.slow
def test_local_cli_pause(workspace):
    run = snapshot(RunConfig(epochs=1, batch_size=288, augment=Augment(size=8)))
    local = LocalRunner()
    proc = local.start(run)
    assert proc.pid != os.getpid()
    local.pause(run)
    assert proc.wait(timeout=90) == 0, (run / "train.log").read_text()
    assert read_json(run / "state.json")["status"] == "paused"
    assert local.start(run, resume=True).wait(timeout=90) == 0
    assert read_json(run / "state.json")["status"] == "completed"
    assert "INFO restored" in (run / "train.log").read_text()


def test_forbidden_imports():
    import ast
    import pathlib

    for folder, banned in [
        ("backend", {"torch", "torchvision", "timm", "transformers"}),
        ("engine", {"backend", "fastapi"}),
    ]:
        for path in pathlib.Path(folder).rglob("*.py"):
            tree = ast.parse(path.read_text())
            for x in ast.walk(tree):
                if isinstance(x, ast.ImportFrom):
                    assert (x.module or "").split(".")[0] not in banned, path
                if isinstance(x, ast.Import):
                    for mod in x.names:
                        assert mod.name.split(".")[0] not in banned, path
