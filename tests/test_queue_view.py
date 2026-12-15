from threading import RLock

import pytest

from backend.db.metadata import Registry
from backend.services.queue import Controller
from engine.config import RunConfig
from engine.store import read_json, snapshot


def test_queue_order_and_stale_removal_safety(workspace):
    # Same controller methods as production, without a runner thread.
    control = Controller.__new__(Controller)
    control.lock = RLock()
    control.active = {}
    control.db = Registry(workspace / "db.sqlite")
    runs = [snapshot(RunConfig(name=name)) for name in ("Oldest", "Second", "Last")]
    for i, run in enumerate(runs):
        control.db.put("queue", run.name, {"queued": 4 + i})
    control.active[runs[0].name] = object()
    rows = control.queue_view()
    assert [(r.name, r.active, r.position) for r in rows] == [
        ("Oldest", True, None),
        ("Second", False, 1),
        ("Last", False, 2),
    ]
    with pytest.raises(ValueError, match="no longer waiting"):
        control.remove_waiting(runs[0].name)
    assert runs[0].name in control.active
    control.remove_waiting(runs[1].name)
    assert read_json(runs[1] / "state.json")["status"] == "stopped"
    assert control.queue_view()[-1].position == 1
    control.db.close()
