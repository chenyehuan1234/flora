from __future__ import annotations

import csv
import io
import re
from typing import Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from engine.config import Metric
from engine.results import Qualitative
from engine.store import read_json

from ..contracts import LogPage, RunArtifact, RunDetail, RunSummary, Start
from ..services.records import exists, lines_from, list_runs, record

router = APIRouter(prefix="/api/runs")


@router.post("")
def start(request: Request, body: Start) -> RunSummary:
    return record(request.app.state.control.submit(body))


@router.get("")
def runs() -> list[RunSummary]:
    return list_runs()


@router.get("/{rid}")
def run(rid: str) -> RunDetail:
    return record(exists(rid), True)


@router.get("/{rid}/metrics")
def metrics(rid: str) -> list[Metric]:
    p = exists(rid) / "metrics.jsonl"
    if not p.exists():
        return []
    with p.open("rb") as f:
        return [Metric.model_validate_json(line) for line in f if line.endswith(b"\n")]


@router.get("/{rid}/metrics.csv")
def metric_csv(rid: str):
    path = exists(rid) / "metrics.jsonl"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("No training metrics yet")

    def encode():
        fields = tuple(Metric.model_fields)
        scratch = io.StringIO(newline="")
        writer = csv.DictWriter(scratch, fields)
        with path.open("rb") as f:
            stop = f.seek(0, 2)
            f.seek(0)
            writer.writeheader()
            yield scratch.getvalue()
            for line in f:
                if f.tell() > stop or not line.endswith(b"\n"):
                    break
                scratch.seek(0)
                scratch.truncate()
                writer.writerow(Metric.model_validate_json(line).model_dump(mode="json"))
                yield scratch.getvalue()

    return StreamingResponse(
        encode(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{rid}-metrics.csv"'},
    )


@router.get("/{rid}/logs")
def logs(rid: str, cursor: int = Query(0, ge=0), limit: int = Query(2000, ge=1, le=10000)) -> LogPage:
    return lines_from(exists(rid) / "train.log", cursor, limit)


@router.get("/{rid}/file/{name}")
def download(
    rid: str,
    name: RunArtifact,
):
    p = exists(rid) / name
    if not p.is_file() or p.is_symlink():
        raise FileNotFoundError("Artifact absent")
    return FileResponse(p, filename=f"{rid}-{name}", media_type="application/octet-stream")


@router.get("/{rid}/qualitative/{name}")
def qualitative(rid: str, name: str) -> Qualitative:
    if not re.fullmatch(r"[0-9]+\.json", name):
        raise ValueError("Bad epoch name")
    p = exists(rid) / "qualitative" / name
    if not p.is_file() or p.is_symlink():
        raise FileNotFoundError("Epoch not yet recorded")
    return read_json(p)


@router.post("/{rid}/{action}")
def control(
    request: Request,
    rid: str,
    action: Literal["pause", "resume", "kill"],
    confirm: bool = False,
    trust: bool = False,
) -> RunDetail:
    request.app.state.control.control(rid, action, confirm, trust)
    return record(exists(rid), True)


@router.get("/{rid}/evaluation/{name}")
def confusion(rid: str, name: str):
    if not re.fullmatch(r"confusion-(export-)?(last|best-[0-9]+)\.npz", name):
        raise ValueError("Invalid confusion matrix")
    root = exists(rid) / "evaluations"
    f = root / name
    if not f.is_file() or f.is_symlink() or root.is_symlink():
        raise FileNotFoundError("Evaluation not found")
    return FileResponse(f, filename=rid + "-" + name, media_type="application/octet-stream")
