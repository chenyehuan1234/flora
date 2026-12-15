"""Physical row indexes: raw CSV/JSONL offsets and Parquet row-group addresses."""

from __future__ import annotations

import csv
import io
import json
import math
import threading
from collections import OrderedDict
from pathlib import Path

from PIL import Image

TABLES = {".csv", ".jsonl", ".ndjson", ".parquet"}


def safe_file(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"A data path is missing or outside the selected directory: {name}")
    return p


def text_lines(stream):
    for line in stream:
        yield line.decode("utf-8-sig")


def rows(path: Path):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        table = pq.ParquetFile(path)
        for g in range(table.num_row_groups):
            index = 0
            for batch in table.iter_batches(batch_size=512, row_groups=[g]):
                for r in batch.to_pylist():
                    yield {"group": g, "index": index}, r
                    index += 1
        return
    with path.open("rb") as f:
        if path.suffix.lower() == ".csv":
            reader = csv.reader(text_lines(f), strict=True)
            keys = next(reader)
            if len(set(keys)) != len(keys):
                raise ValueError("Column names must be unique")
            while True:
                offset = f.tell()
                try:
                    row = next(reader)
                except StopIteration:
                    return
                except (csv.Error, UnicodeError):
                    yield {}, None
                    continue
                if row:
                    yield {"offset": offset, "length": f.tell() - offset}, dict(zip(keys, row))
        else:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    return
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    row = None
                yield {"offset": offset, "length": len(line)}, row


class ArrowRows:
    """Keep at most 64 MiB per worker. Avoid converting thousands of image rows per random seek."""

    def __init__(self, budget=64 << 20):
        self.budget = budget
        self.cache = OrderedDict()
        self.cost = 0
        self.lock = threading.Lock()

    def row(self, path, version, group, i):
        import pyarrow.parquet as pq

        # For unusually large groups read bounded batches, not a whole image corpus.
        block = i // 512
        key = (path, version, group)
        with self.lock:
            for k in (key, (*key, block)):
                if k in self.cache:
                    table, start = self.cache[k]
                    self.cache.move_to_end(k)
                    break
            else:
                with pq.ParquetFile(path) as file:
                    if file.metadata.row_group(group).total_byte_size <= self.budget:
                        table = file.read_row_group(group, use_threads=False)
                        k, start = key, 0
                    else:
                        start = 0
                        k = (*key, block)
                        for table in file.iter_batches(
                            batch_size=512, row_groups=[group], use_threads=False
                        ):
                            if start <= i < start + table.num_rows:
                                break
                            start += table.num_rows
                        else:
                            raise ValueError("Parquet row missing; re-index dataset")
                if table.nbytes <= self.budget:
                    while self.cache and (
                        len(self.cache) >= 32 or self.cost + table.nbytes > self.budget
                    ):
                        self.cost -= self.cache.popitem(last=False)[1][0].nbytes
                    self.cache[k] = (table, start)
                    self.cost += table.nbytes
            return table.slice(i - start, 1).to_pylist()[0]


_arrow = ArrowRows()


def read_row(path, pointer, keys, version):
    if "group" in pointer:
        return _arrow.row(path, version, pointer["group"], pointer["index"])
    with path.open("rb") as f:
        f.seek(pointer["offset"])
        value = f.read(pointer["length"]).decode("utf-8-sig")
    if path.suffix.lower() == ".csv":
        return dict(zip(keys, next(csv.reader(io.StringIO(value)))))
    return json.loads(value)


def decode_image(x, root):
    if isinstance(x, dict):
        x = x.get("bytes") or x.get("path")
    if isinstance(x, bytes):
        f = io.BytesIO(x)
    else:
        f = safe_file(root, str(x))
    with Image.open(f) as im:
        return im.convert("RGB")


def missing(x):
    return x is None or isinstance(x, str) and not x.strip()


def infer(row, s):
    if s.features:
        return "tabular", s.features
    if s.image in row:
        return "image", []
    if s.text in row:
        return "text", []
    features = [key for key in row if key != s.label]
    if not features:
        raise ValueError("Choose numeric feature columns, an image column or a text column")
    return "tabular", features


def values(row, kind, s, features, root):
    if kind == "image":
        return decode_image(row[s.image], root)
    if kind == "text":
        return str(row[s.text])
    data = []
    for key in features:
        x = row[key]
        data.extend(float(v) for v in (x if isinstance(x, (list, tuple)) else [x]))
    if not all(math.isfinite(v) for v in data):
        raise ValueError("Feature is not finite")
    return data
