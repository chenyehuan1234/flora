"""Reconnect must neither split JSON/UTF-8 records nor busy-poll an unfinished line."""

import json

from backend.ws.events import event
from engine.config import RunConfig
from engine.store import snapshot


def test_mid_row_cursor_and_partial_writes(workspace):
    run = snapshot(RunConfig())
    log = run / "train.log"
    log.write_bytes("INFO 花\nunfinished".encode())
    row = dict(
        event="train", epoch=1, step=1, total_steps=2, timestamp=1, loss=0.3, accuracy=0.7, lr=0.1
    )
    metrics = run / "metrics.jsonl"
    metrics.write_text(json.dumps(row) + "\n" + '{"epoch":')
    first, more = event(run, 0, 0)
    assert not more and len(first.metrics) == 1 and first.log.lines == ["INFO 花"]
    replay, more = event(run, 3, 6)
    assert (
        not more
        and replay.reset
        and replay.metrics == first.metrics
        and replay.log.lines == first.log.lines
    )
    with log.open("ab") as out:
        out.write(b" line\n")
    second, more = event(run, first.metric_cursor, first.log.cursor)
    assert not more and not second.metrics and second.log.lines == ["unfinished line"]
