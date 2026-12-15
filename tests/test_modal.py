"""Exercise vendor integration without billing, accounts, or network traffic."""

import shutil
import threading
from contextlib import contextmanager
from queue import Queue
from types import SimpleNamespace

import pytest

from engine.config import Augment, Compute, Recipe, RunConfig
from engine.store import read_json, snapshot


def test_real_sdk_declaration_only(workspace):
    modal = pytest.importorskip("modal")
    from engine.runners.modal_runner import define

    app = modal.App("flora-offline")
    image = modal.Image.debian_slim(python_version="3.12")
    # Named handles are local declarations until App.run(); never enter it in this test.
    vol = modal.Volume.from_name("flora-offline")
    events = modal.Queue.from_name("flora-telemetry")
    cmd = modal.Queue.from_name("flora-control")
    func = define(app, image, vol, events, cmd, Compute(kind="modal"))
    assert func is not None


def test_modal_local_double(workspace, tmp_path, monkeypatch):
    from engine.runners import modal_runner
    from engine.runners.remote import dispatch

    mount = tmp_path / "volume"
    mount.mkdir()
    calls = []

    class FakeVol:
        @classmethod
        @contextmanager
        def ephemeral(cls):
            yield cls()

        @contextmanager
        def batch_upload(self, **kw):
            yield self

        def put_file(self, src, dest):
            shutil.copyfile(src, mount / dest.lstrip("/"))

        def read_file(self, path):
            with (mount / path.lstrip("/")).open("rb") as f:
                yield from iter(lambda: f.read(1 << 20), b"")

        def commit(self):
            calls.append("commit")

    class Commands(Queue):
        @classmethod
        @contextmanager
        def ephemeral(cls):
            yield cls()

    class FakeCall:
        def __init__(self, fn, args):
            self.exc = None
            self.result = None

            def target():
                try:
                    self.result = fn(*args)
                except Exception as exc:
                    self.exc = exc

            self.thread = threading.Thread(target=target)
            self.thread.start()

        def get(self, timeout=None):
            self.thread.join(timeout)
            if self.thread.is_alive():
                raise TimeoutError
            if self.exc:
                raise self.exc
            return self.result

        def cancel(self, **kw):
            calls.append("cancel")

    class FakeApp:
        def __init__(self, *args):
            pass

        @contextmanager
        def run(self):
            yield self

        def function(self, **opts):
            assert opts["gpu"] == "A10" and opts["timeout"] == 120
            return lambda fn: SimpleNamespace(spawn=lambda *args: FakeCall(fn, args))

    sdk = SimpleNamespace(Volume=FakeVol, Queue=Commands, App=FakeApp)
    monkeypatch.setattr(modal_runner, "sdk", lambda: sdk)
    monkeypatch.setattr(modal_runner, "runtime", lambda *args: None)
    monkeypatch.setattr(modal_runner, "MOUNT", str(mount))
    run = snapshot(
        RunConfig(
            epochs=1,
            batch_size=256,
            model=Recipe(name="MeadowMLP"),
            augment=Augment(size=8),
            backend=Compute(kind="modal", gpu="A10G", timeout=120),
        )
    )
    dispatch(run)
    assert read_json(run / "state.json")["status"] == "completed"
    assert read_json(run / "latest.json")["event"] == "val"
    assert calls == ["commit"]
