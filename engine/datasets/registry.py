"""Versioned, immutable dataset indexes. Only the local root map is host-specific."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from filelock import FileLock

from ..config import Entry, Source
from ..store import atomic, data_dir, home, read_json, write_json


def split_labels(labels: list, source: Source) -> dict[str, list[int]]:
    if len(labels) < 3:
        raise ValueError("At least three valid records are required")
    rng = np.random.default_rng(source.seed)
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[str(label) if source.stratified else "*"].append(i)
    # Carry rounding debt across strata. Prevents all rare classes being put into train.
    parts = [[], [], []]
    ratios = np.array(source.ratios)
    debt = np.zeros(3)
    for key in sorted(groups):
        rows = groups[key]
        rng.shuffle(rows)
        expected = ratios * len(rows) + debt
        counts = np.maximum(np.floor(expected), 0).astype(int)
        while counts.sum() < len(rows):
            counts[(expected - counts).argmax()] += 1
        while counts.sum() > len(rows):
            counts[np.where(counts > 0, counts - expected, -1e9).argmax()] -= 1
        debt = expected - counts
        start = 0
        for j, n in enumerate(counts):
            parts[j].extend(rows[start : start + n])
            start += n
    for part in parts:
        if not part:
            part.append(max(parts, key=len).pop())
        rng.shuffle(part)
    return dict(zip(("train", "val", "test"), parts))


def version_for(source: Source, content: str) -> str:
    values = source.model_dump(mode="json")
    # Preserve the exact fingerprint of datasets created before fixed splits.
    for key in ("split_column", "split_id_column", "holdout_validation"):
        if values.get(key) is None:
            values.pop(key, None)
    h = hashlib.sha256(json.dumps(values, sort_keys=True).encode())
    h.update(content.encode())
    return h.hexdigest()


def ensure_digits() -> Entry:
    d = data_dir("digits")
    d.mkdir(parents=True, exist_ok=True)
    with FileLock(str(d / ".lock"), timeout=180):
        if (d / "manifest.json").is_file() and (d / "digits.npz").is_file():
            return Entry.model_validate(read_json(d / "manifest.json"))
        from sklearn.datasets import load_digits

        raw = load_digits()
        x = (raw.images / 16 * 255).round().astype(np.uint8)
        y = raw.target.astype(np.int64)
        src = Source()
        split = split_labels(y.tolist(), src)
        with atomic(d / "digits.npz") as tmp:
            np.savez_compressed(tmp, x=x, y=y)
        version = version_for(src, hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest())
        entry = Entry(
            id="digits",
            name="Digits",
            version=version,
            count=len(y),
            classes=list("0123456789"),
            kind="image",
            splits={k: len(a) for k, a in split.items()},
            source=src,
            stats={
                "classes": dict(Counter(map(str, y))),
                "missing": 0,
                "corrupt": 0,
                "dimensions": {"8×8": len(y)},
                "origin": "scikit-learn / UCI digits",
            },
        )
        write_json(d / "split.json", split)
        write_json(d / "manifest.json", entry.model_dump(mode="json"))
        return entry


def read_entry(key: str) -> Entry:
    p = data_dir(key) / "manifest.json"
    if key == "digits" and not p.is_file():
        return ensure_digits()
    if not p.is_file():
        raise ValueError(f"Unknown dataset: {key}")
    return Entry.model_validate(read_json(p))


def list_entries() -> list[Entry]:
    return [
        read_entry(p.parent.name)
        for p in sorted((home() / "datasets").glob("*/manifest.json"))
        if not p.parent.name.startswith(".")
    ]
