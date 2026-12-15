import json

import pytest
from pydantic import ValidationError

from engine.config import RunConfig, Source
from engine.datasets.local import index, verify
from engine.datasets.registry import version_for
from engine.store import checked_config, data_dir, read_json, snapshot, write_json


def setup_table(tmp_path, phases, *, name="records.jsonl", **overrides):
    path = tmp_path / name
    with path.open("w", encoding="utf-8") as out:
        for i, phase in enumerate(phases):
            row = {"text": "review " + str(i), "label": i % 2, "partition": phase, "uid": "r" + str(i)}
            out.write(json.dumps(row) + "\n")
    source = Source(
        name="Official reviews",
        provider="local",
        location=str(path),
        split_column="partition",
        split_id_column="uid",
        **overrides,
    )
    return path, source


def test_fixed_membership_in_snapshot(workspace, tmp_path):
    path, source = setup_table(tmp_path, ["train", "train", "validation", "test", "test"])
    entry = index(path, source)
    assert entry.splits == {"train": 2, "val": 1, "test": 2}
    expected = {"train": [0, 1], "val": [2], "test": [3, 4]}
    folder = data_dir(entry.id)
    assert read_json(folder / "split.json") == expected
    run = snapshot(RunConfig(dataset=entry.id))
    assert read_json(run / "split.json") == expected
    checked_config(run)
    write_json(folder / "split.json", {"train": [3, 1], "val": [2], "test": [0, 4]})
    with pytest.raises(ValueError, match="Fixed split changed"):
        verify(entry)
    with pytest.raises(ValueError, match="split changed"):
        checked_config(run)
    with pytest.raises(ValueError, match="Fixed split changed"):
        snapshot(RunConfig(dataset=entry.id))


def test_train_only_holdout(workspace, tmp_path):
    phases = ["train"] * 24 + ["test"] * 14
    file, source = setup_table(tmp_path, phases, holdout_validation=0.25)
    entry = index(file, source)
    locked = read_json(data_dir(entry.id) / "split.json")
    assert entry.splits == {"train": 18, "val": 6, "test": 14}
    assert locked["test"] == list(range(24, 38))
    assert not set(locked["train"]).intersection(locked["val"])
    assert set(locked["train"]) | set(locked["val"]) == set(range(24))
    assert sum(i % 2 for i in locked["val"]) == 3
    assert index(file, source).version == entry.version
    second = index(file, source.model_copy(update={"seed": source.seed + 1}))
    assert second.version != entry.version
    assert read_json(data_dir(second.id) / "split.json")["test"] == locked["test"]


@pytest.mark.parametrize(
    ("phases", "holdout", "error"),
    [
        (["train", "train", "", "test"], None, "Invalid split"),
        (["train", "train", "val", "val"], None, "nonempty train and test"),
        (["train", "train", "test", "test"], None, "Provide validation rows"),
        (["train", "train", "val", "test"], 0.25, "Validation rows already exist"),
    ],
)
def test_invalid_splits(workspace, tmp_path, phases, holdout, error):
    path, source = setup_table(tmp_path, phases, holdout_validation=holdout)
    with pytest.raises(ValueError, match=error):
        index(path, source)


def test_duplicate_key_and_missing_data(workspace, tmp_path):
    path, source = setup_table(tmp_path, ["train", "train", "val", "test", "test"])
    original = path.read_text()
    path.write_text(original.replace('"uid": "r4"', '"uid": "r0"'))
    with pytest.raises(ValueError, match="Duplicate row ID"):
        index(path, source)
    path.write_text(original.replace('"text": "review 4"', '"text": null'))
    with pytest.raises(ValueError, match="repair missing"):
        index(path, source)


def test_fixed_schema_and_legacy_version():
    with pytest.raises(ValidationError):
        Source(provider="huggingface", split_column="partition")
    with pytest.raises(ValidationError):
        Source(provider="local", holdout_validation=0.2)
    import hashlib

    s = Source()
    raw = s.model_dump(mode="json", exclude={"split_column", "split_id_column", "holdout_validation"})
    old = hashlib.sha256(json.dumps(raw, sort_keys=True).encode() + b"payload").hexdigest()
    assert version_for(s, "payload") == old


def test_official_split_column_never_silently_randomized(workspace, tmp_path):
    path, source = setup_table(tmp_path, ["train", "train", "val", "test"])
    path.write_text(path.read_text().replace('"partition"', '"official_split"'))
    with pytest.raises(ValueError, match="Use fixed splits"):
        index(path, Source(provider="local", location=str(path), name=source.name))
