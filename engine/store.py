"""No implicit database; snapshots and checkpoints also work with the CLI alone."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import yaml

from .config import ProcessState, RunConfig


def home() -> Path:
    return Path(os.getenv("FLORA_HOME", "workspace")).expanduser().resolve()


def safe_child(parent: Path, name: str) -> Path:
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", name):
        raise ValueError("Invalid workspace identifier")
    target = parent / name
    if target.is_symlink():
        raise ValueError("Refusing workspace symlink")
    return target


def data_dir(dataset: str) -> Path:
    return safe_child(home() / "datasets", dataset)


def run_dir(run_id: str) -> Path:
    return safe_child(home() / "runs", run_id)


def new_id(prefix="r") -> str:
    return f"{prefix}{time.strftime('%y%m%d-%H%M%S')}-{secrets.token_hex(4)}"


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def atomic(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, n = tempfile.mkstemp(prefix="." + path.stem, suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        yield Path(n)
        with open(n, "rb") as f:
            os.fsync(f.fileno())
        os.replace(n, path)
    finally:
        Path(n).unlink(missing_ok=True)


def write_text(path: Path, body: str):
    with atomic(path) as tmp:
        tmp.write_text(body, encoding="utf-8")


def write_json(path: Path, obj):
    write_text(path, json.dumps(obj, allow_nan=False, ensure_ascii=False, sort_keys=True, indent=2))


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def state(run: Path, status: str, message: str = "", **values):
    current = read_json(run / "state.json", {})
    current.update(status=status, message=message, updated=time.time(), **values)
    value = ProcessState.model_validate(current)
    write_json(run / "state.json", value.model_dump())
    return value


def read_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def snapshot(cfg: RunConfig, run_id: str | None = None) -> Path:
    from .datasets.local import verify_fixed_split
    from .datasets.registry import read_entry
    from .models.scaffold import source_for
    from .source import capture

    data = read_entry(cfg.dataset)
    root = data_dir(cfg.dataset)
    split = read_json(root / "split.json")
    verify_fixed_split(data, split)
    run = run_dir(run_id or new_id())
    run.mkdir(parents=True, exist_ok=False)
    (run / "ckpts").mkdir()
    (run / "qualitative").mkdir()
    write_text(
        run / "config.yaml",
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
    )
    write_text(run / "model.py", source_for(cfg.model))
    write_json(run / "dataset.json", data.model_dump(mode="json"))
    write_json(run / "split.json", split)
    if cfg.augment.hook:
        write_text(run / "dataset_hook.py", cfg.augment.hook)
    files = ["config.yaml", "model.py", "dataset.json", "split.json"]
    if cfg.augment.hook:
        files.append("dataset_hook.py")
    engine_hash = capture(run)
    write_json(
        run / "snapshot.json",
        {
            "created": time.time(),
            "seed": cfg.seed,
            "dataset": data.version,
            "engine_sha256": engine_hash,
            "sha256": {name: digest(run / name) for name in files},
        },
    )
    state(run, "queued")
    return run


def checked_config(run: Path, verify_data=True) -> RunConfig:
    info = read_json(run / "snapshot.json")
    for name in ("config.yaml", "model.py", "dataset.json", "split.json"):
        if digest(run / name) != info["sha256"][name]:
            raise ValueError(f"Immutable input changed: {name}. Create a new run instead.")
    cfg = read_config(run / "config.yaml")
    if cfg.augment.hook and "dataset_hook.py" in info["sha256"]:
        if digest(run / "dataset_hook.py") != info["sha256"]["dataset_hook.py"]:
            raise ValueError("Immutable input changed: dataset_hook.py")
    archive = run / "engine-source.zip"
    if archive.is_file() and info.get("engine_sha256") and digest(archive) != info["engine_sha256"]:
        raise ValueError("Archived engine source has changed")
    if verify_data:
        from .datasets.registry import read_entry

        entry = read_entry(cfg.dataset)
        if entry.version != info["dataset"] or read_json(
            data_dir(cfg.dataset) / "split.json"
        ) != read_json(run / "split.json"):
            raise ValueError("Dataset version or split changed; resume refused")
        from .datasets.local import verify

        verify(entry)
    return cfg
