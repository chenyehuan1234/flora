import csv
import io
import json

from fastapi.testclient import TestClient

from backend.app import app
from engine.config import RunConfig
from engine.store import snapshot


def test_csv_exports_complete_metrics_not_partial_rows(workspace):
    run = snapshot(RunConfig())
    p = run / "metrics.jsonl"
    row = dict(
        event="train", epoch=1, step=1, total_steps=2, timestamp=2.0, loss=0.1, accuracy=0.98, lr=0.02
    )
    with TestClient(app, base_url="http://127.0.0.1") as c:
        missing = c.get(f"/api/runs/{run.name}/metrics.csv")
        assert missing.status_code == 404
        p.write_text(json.dumps(row) + "\n" + '{"epoch":2')
        results = c.get(f"/api/runs/{run.name}/metrics.csv")
        assert results.status_code == 200
        assert results.headers["content-type"].startswith("text/csv")
        exported = list(csv.DictReader(io.StringIO(results.text)))
        assert len(exported) == 1 and exported[0]["loss"] == "0.1"
        assert exported[0]["event"] == "train"
