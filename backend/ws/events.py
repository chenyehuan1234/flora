from __future__ import annotations

import asyncio
import hmac

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from engine.config import Metric
from engine.store import read_json

from ..contracts import LogEvent
from ..services.records import exists, lines_from

router = APIRouter()


async def connect(ws: WebSocket):
    origin = ws.headers.get("origin")
    host = ws.headers.get("host")
    protocols = ws.scope.get("subprotocols", [])
    if (
        (origin and origin not in {f"http://{host}", f"https://{host}"})
        or len(protocols) != 2
        or protocols[0] != "flora"
        or not hmac.compare_digest(protocols[1], ws.app.state.token)
    ):
        await ws.close(code=1008)
        return False
    await ws.accept(subprotocol="flora")
    return True


def at_boundary(path, cursor):
    if cursor == 0:
        return True
    if cursor < 0 or not path.is_file():
        return False
    with path.open("rb") as stream:
        stream.seek(cursor - 1)
        return stream.read(1) == b"\n"


def event(run, metric_cursor, log_cursor):
    metric_path = run / "metrics.jsonl"
    log_path = run / "train.log"
    reset = not at_boundary(metric_path, metric_cursor) or not at_boundary(log_path, log_cursor)
    metrics = lines_from(metric_path, 0 if reset else metric_cursor)
    logs = lines_from(log_path, 0 if reset else log_cursor)
    return LogEvent(
        metrics=[Metric.model_validate_json(x) for x in metrics.lines],
        metric_cursor=metrics.cursor,
        log=logs,
        state=read_json(run / "state.json"),
        reset=reset,
    ), metrics.more or logs.more


async def until_next(ws, delay):
    # Await receive as well as time so the server drops inactive streams promptly.
    try:
        msg = await asyncio.wait_for(ws.receive(), timeout=delay)
        return msg["type"] != "websocket.disconnect"
    except asyncio.TimeoutError:
        return True


@router.websocket("/ws/runs/{rid}")
async def stream(ws: WebSocket, rid: str, metrics: int = 0, logs: int = 0):
    if not await connect(ws):
        return
    try:
        run = exists(rid)
    except (ValueError, FileNotFoundError):
        await ws.close(code=1008)
        return
    try:
        prev = None
        while True:
            ev, more = await asyncio.to_thread(event, run, metrics, logs)
            if ev.metrics or ev.log.lines or ev.state != prev or ev.reset:
                await ws.send_text(ev.model_dump_json())
            metrics, logs, prev = ev.metric_cursor, ev.log.cursor, ev.state
            if not await until_next(ws, 0.01 if more else 0.28):
                break
    except (WebSocketDisconnect, RuntimeError, OSError):
        return


@router.websocket("/ws/system")
async def system(ws: WebSocket):
    if not await connect(ws):
        return
    try:
        while True:
            data = await asyncio.to_thread(ws.app.state.monitor.read)
            await ws.send_text(data.model_dump_json())
            if not await until_next(ws, 1.0):
                return
    except (WebSocketDisconnect, RuntimeError, OSError):
        return
