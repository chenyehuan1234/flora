import hashlib
import zipfile
from pathlib import Path

import pytest

from engine.config import Augment, RunConfig
from engine.source import SOURCES
from engine.store import checked_config, read_json, snapshot


def test_archive_matches_reviewed_source(workspace):
    package = Path(__file__).resolve().parents[1] / "engine"
    files = {
        p.relative_to(package).as_posix()
        for p in package.rglob("*.py")
        if not any(part.startswith(".") for part in p.relative_to(package).parts)
    }
    assert set(SOURCES) == files
    run = snapshot(RunConfig())
    path = run / "engine-source.zip"
    assert (
        read_json(run / "snapshot.json")["engine_sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist()) == {"engine/" + name for name in SOURCES}
        for name in SOURCES:
            assert z.read("engine/" + name) == (package / name).read_bytes()
    checked_config(run)


def test_hook_copy_is_verified(workspace):
    cfg = RunConfig(augment=Augment(hook="def transform(x,y,index,training):\n    return x,y\n"))
    run = snapshot(cfg)
    checked_config(run)
    (run / "dataset_hook.py").write_text("pass")
    with pytest.raises(ValueError, match="dataset_hook"):
        checked_config(run)
