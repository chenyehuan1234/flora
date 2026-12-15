"""Build a content-addressed index. All references stay beneath the selected root."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from filelock import FileLock
from PIL import Image

from ..config import Entry, Source
from ..store import data_dir, digest, read_json, write_json
from .annotations import image_rows, mask_for
from .records import TABLES, infer, missing, read_row, rows, safe_file, values
from .registry import read_entry, split_labels, version_for
from .splits import FixedSplit


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def infer_columns(row, src):
    if not isinstance(row, dict):
        raise ValueError("Expected objects with named fields")
    if src.label not in row:
        raise ValueError(f"Missing target column {src.label!r}. Available: {', '.join(list(row)[:15])}")
    kind, features = infer(
        {k: v for k, v in row.items() if k not in (src.split_column, src.split_id_column)}, src
    )
    required = {src.label, *features}
    if kind != "tabular":
        required.add(getattr(src, kind))
    if not required.issubset(row):
        raise ValueError(f"Columns not found: {', '.join(required - set(row))}")
    return kind, features, required


def index(path: Path, src: Source, progress=lambda *_: None):
    path = path.expanduser().resolve()
    if not path.exists():
        raise ValueError("Choose an existing local path")
    root = path if path.is_dir() else path.parent
    if src.provider == "local":
        src = src.model_copy(update={"location": str(path)})
    stats = {"missing": 0, "corrupt": 0}
    sizes = Counter()
    files = {}
    records = []
    labels = []
    classes = set()
    features = []
    expanded = []
    columns = []
    kind = None
    fixed = FixedSplit(src) if src.split_column else None

    def track(file):
        f = safe_file(root, file)
        name = f.relative_to(root).as_posix()
        if name not in files:
            files[name] = digest(f)
        return name

    table = path if path.is_file() and path.suffix.lower() in TABLES else None
    if path.is_dir():
        flat = [f for f in path.iterdir() if f.is_file() and f.suffix.lower() in TABLES]
        if (
            len(flat) == 1
            and not (path / "labels").is_dir()
            and not (path / "annotations.json").is_file()
        ):
            table = flat[0]
    if fixed and not table:
        raise ValueError("Fixed splits require a local CSV, JSONL or Parquet classification table")
    if table:
        if src.task == "segmentation":
            raise ValueError("Use an annotated COCO or YOLO directory for masks")
        stats["format"] = table.suffix[1:].upper()
        rel = track(table)
        for n, (ptr, row) in enumerate(rows(table)):
            if n % 1000 == 0:
                progress(0.1 + 0.8 * n / (10000 + n), f"Checking row {n + 1:,}")
            if fixed:
                fixed.add(row, n + 1)
            if not isinstance(row, dict):
                stats["corrupt"] += 1
                continue
            if src.provider == "local" and not fixed and "official_split" in row:
                raise ValueError("Use fixed splits for a table with an official_split column")
            if not kind:
                columns = list(row)
                kind, features, required = infer_columns(row, src)
            if any(missing(row.get(k)) for k in required):
                stats["missing"] += 1
                continue
            try:
                value = values(row, kind, src, features, root)
                if kind == "image":
                    image = row[src.image]
                    if isinstance(image, dict):
                        image = image.get("bytes") or image.get("path")
                    if not isinstance(image, bytes):
                        track(str(image))
                    sizes[f"{value.width}×{value.height}"] += 1
                elif kind == "text":
                    sizes[str(len(value))] += 1
                else:
                    if not expanded:
                        for key in features:
                            v = row[key]
                            if isinstance(v, (list, tuple)):
                                expanded.extend(f"{key}[{i}]" for i in range(len(v)))
                            else:
                                expanded.append(key)
                    if len(value) != len(expanded):
                        raise ValueError("Inconsistent vector shape")
                label = str(row[src.label])
                records.append({"row": ptr, "file": rel})
                labels.append(label)
                classes.add(label)
            except (OSError, ValueError, TypeError, KeyError):
                stats["corrupt"] += 1
    else:
        if path.is_file() and path.suffix.lower() != ".json":
            raise ValueError("Choose ImageFolder, COCO, YOLO, CSV, JSONL or Parquet")
        kind = "segmentation" if src.task == "segmentation" else "image"
        if kind == "segmentation":
            classes.add("(background)")
        for n, (ptr, label, (w, h)) in enumerate(image_rows(root, src, track, stats)):
            if n % 100 == 0:
                progress(0.1 + 0.8 * n / (2000 + n), f"Checking image {n + 1:,}")
            sizes[f"{w}×{h}"] += 1
            records.append(ptr)
            labels.append(label)
            classes.add(label)
            if kind == "segmentation":
                classes.update(x["class"] for x in ptr["objects"])
    if fixed and (stats["missing"] or stats["corrupt"]):
        raise ValueError("Fixed split rejected: repair missing or damaged records before import")
    if len(records) < 3 or len(classes) < 2:
        raise ValueError(
            f"Need 3 valid records and 2 classes; found {len(records)} records, {len(classes)} classes, {stats['missing']} missing and {stats['corrupt']} damaged."
        )
    ordered = sorted(
        classes,
        key=lambda s: (s != "(background)", not s.isdecimal(), int(s) if s.isdecimal() else s, s),
    )
    class_map = {k: i for i, k in enumerate(ordered)}
    for r, label in zip(records, labels):
        r["label"] = class_map[label]
    if sizes:
        stats["lengths" if kind == "text" else "dimensions"] = dict(sizes.most_common(128))
    stats.update(classes=dict(Counter(labels)), files=len(files))
    if kind == "segmentation":
        stats["objects"] = dict(Counter(a["class"] for r in records for a in r["objects"]))
    progress(0.93, "Locking split and version")
    split = fixed.finish(labels) if fixed else split_labels(labels, src)
    index = {"schema": 1, "files": files, "records": records, "columns": columns, "features": features}
    if fixed:
        index["split_sha256"] = fingerprint(split)
    version = version_for(src, fingerprint(index))
    entry = Entry(
        id="d-" + version[:24],
        name=src.name,
        version=version,
        count=len(records),
        classes=ordered,
        kind=kind,
        splits={k: len(v) for k, v in split.items()},
        source=src,
        features=expanded,
        stats=stats,
    )
    dest = data_dir(entry.id)
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest / ".lock"), timeout=180):
        if not (dest / "manifest.json").is_file():
            write_json(dest / "index.json", index)
            write_json(dest / "split.json", split)
            write_json(dest / "root.json", {"path": str(root)})
            write_json(dest / "manifest.json", entry.model_dump(mode="json"))
    return read_entry(entry.id)


def verify_fixed_split(entry: Entry, split):
    if not entry.source.split_column:
        return
    raw = read_json(data_dir(entry.id) / "index.json")
    if not raw or raw.get("split_sha256") != fingerprint(split):
        raise ValueError("Fixed split changed; re-import to restore the original membership")


def verify(entry: Entry):
    if entry.id == "digits":
        import numpy as np

        with np.load(data_dir("digits") / "digits.npz") as z:
            actual = version_for(
                entry.source, hashlib.sha256(z["x"].tobytes() + z["y"].tobytes()).hexdigest()
            )
        if actual != entry.version:
            raise ValueError("Digits content changed; re-initialize the index")
        return
    d = data_dir(entry.id)
    raw = read_json(d / "index.json")
    if not raw or version_for(entry.source, fingerprint(raw)) != entry.version:
        raise ValueError("Dataset index changed; re-import to create a new version")
    if entry.source.split_column and raw.get("split_sha256") != fingerprint(read_json(d / "split.json")):
        raise ValueError("Fixed split changed; re-import to restore the original membership")
    root = Path(read_json(d / "root.json")["path"]).resolve()
    for name, sha in raw["files"].items():
        if digest(safe_file(root, name)) != sha:
            raise ValueError(f"Dataset content changed: {name}. Re-import to make a new version.")


@lru_cache(maxsize=2)
def _index(path, version, modified_ns):
    # Same version can be read by both validation and the training loader each epoch.
    return read_json(path)


class IndexedData:
    def __init__(self, d: Path, entry: Entry):
        self.root = Path(read_json(d / "root.json")["path"]).resolve()
        self.entry = entry
        index = d / "index.json"
        self.index = _index(index, entry.version, index.stat().st_mtime_ns)

    def get(self, i):
        e = self.entry
        ptr = self.index["records"][i]
        path = safe_file(self.root, ptr["file"])
        if "row" in ptr:
            row = read_row(path, ptr["row"], self.index["columns"], e.version)
            x = values(row, e.kind, e.source, self.index["features"], self.root)
        else:
            with Image.open(path) as f:
                x = f.convert("RGB")
        mask = mask_for(x.size, ptr["objects"], e.classes) if e.kind == "segmentation" else None
        return x, ptr["label"], mask
