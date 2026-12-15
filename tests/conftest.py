from pathlib import Path

import pytest
from browser_support import live as live
from browser_support import page as page


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FLORA_HOME", str(tmp_path / "workspace"))
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("FLORA_THREADS", "1")
    return tmp_path / "workspace"
