from engine.export.evaluation_cache import find, identity, save
from engine.store import write_json


def test_report_survives_reopen_but_never_follows_changed_weights(tmp_path):
    run = tmp_path / "run"
    (run / "ckpts").mkdir(parents=True)
    f = run / "ckpts" / "last.pt"
    f.write_bytes(b"trained model A")
    write_json(run / "snapshot.json", {"dataset": "abc"})
    token = identity(run, "last.pt")
    assert save(run, "last.pt", token, {"count": 180})
    assert find(run, "last.pt") == {"count": 180}
    f.write_bytes(b"trained model B")
    assert find(run, "last.pt") is None
    assert not save(run, "last.pt", token, {"count": 1})
    f.write_bytes(b"trained model A")
    write_json(run / "snapshot.json", {"dataset": "xyz"})
    assert find(run, "last.pt") is None
