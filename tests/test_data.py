import pytest

from engine.config import Source
from engine.datasets.registry import ensure_digits, read_entry, split_labels
from engine.store import data_dir, read_json


def test_immutable_digits(workspace):
    d = ensure_digits()
    assert read_entry("digits") == d
    assert d.count == 1797 and d.classes == list("0123456789")
    s = read_json(data_dir("digits") / "split.json")
    idx = sum(s.values(), [])
    assert len(set(idx)) == len(idx) == 1797
    assert ensure_digits() == d


def test_splits_fair():
    labels = [i % 7 for i in range(1099)]
    src = Source()
    a = split_labels(labels, src)
    assert a == split_labels(labels, src)
    assert a != split_labels(labels, Source(seed=43))
    assert sorted(sum(a.values(), [])) == list(range(len(labels)))
    for ids in a.values():
        assert (
            max(sum(labels[i] == t for i in ids) for t in range(7))
            - min(sum(labels[i] == t for i in ids) for t in range(7))
            <= 2
        )


def test_path_defense(workspace):
    with pytest.raises(ValueError):
        data_dir("../../other")
