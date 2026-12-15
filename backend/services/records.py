from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import get_args

from engine.store import home, read_config, read_json, run_dir

from ..contracts import LogPage, RunArtifact, RunDetail, RunSummary


def exists(id_):
    run = run_dir(id_)
    if not (run / "state.json").is_file():
        raise FileNotFoundError("Run not found")
    return run


def tail_metrics(run: Path, n=64):
    p = run / "metrics.jsonl"
    if not p.exists():
        return []
    with p.open("rb") as f:
        pos = max(0, p.stat().st_size - 64 * 1024)
        f.seek(pos)
        if pos:
            f.readline()
        lines = deque(f, maxlen=n)
    return [json.loads(v) for v in lines if v.endswith(b"\n")]


def record(run: Path, detail=False):
    cfg = read_config(run / "config.yaml")
    state = read_json(run / "state.json")
    snap = read_json(run / "snapshot.json")
    kwargs = dict(
        id=run.name,
        name=cfg.name,
        created=snap["created"],
        dataset=cfg.dataset,
        model=cfg.model.name,
        backend=cfg.backend.kind,
        state=state,
        latest=read_json(run / "latest.json"),
        history=[m["loss"] for m in tail_metrics(run) if m["event"] == "train"],
        resumable=(run / "ckpts/last.pt").is_file()
        and state["status"] in {"paused", "stopped", "failed", "interrupted"},
    )
    if detail:
        return RunDetail(
            **kwargs,
            config=cfg,
            snapshot=snap,
            code=(run / "model.py").read_text(encoding="utf-8"),
            files=[
                name
                for name in get_args(RunArtifact)
                if (run / name).is_file() and not (run / name).is_symlink()
            ],
            artifacts=sorted(p.name for p in (run / "qualitative").glob("*.json")),
        )
    return RunSummary(**kwargs)


def list_runs():
    items = []
    for p in (home() / "runs").glob("*/state.json"):
        if p.parent.is_symlink():
            continue
        try:
            items.append(record(p.parent))
        except (ValueError, KeyError, OSError):
            continue
    return sorted(items, key=lambda r: -r.created)


def lines_from(path: Path, offset=0, limit=1024):
    if not path.exists():
        return LogPage(cursor=0, lines=[])
    lines = []
    size = path.stat().st_size
    with path.open("rb") as f:
        f.seek(offset if 0 <= offset <= size else 0)
        while len(lines) < limit:
            pos = f.tell()
            line = f.readline()
            if not line or not line.endswith(b"\n"):
                f.seek(pos)
                break
            lines.append(line.decode("utf-8", "replace").rstrip("\r\n"))
        cursor = f.tell()
    return LogPage(cursor=cursor, lines=lines, more=cursor < size and len(lines) == limit)
