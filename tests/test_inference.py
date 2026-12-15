import base64
import io
import json

import pytest
import torch
from PIL import Image

from engine.config import Augment, Recipe, RunConfig, Source
from engine.core.trainer import train
from engine.datasets.acquire import acquire
from engine.jobs import Task, execute
from engine.results import Evaluation, Prediction
from engine.store import read_json, snapshot


@pytest.fixture
def trained(workspace):
    cfg = RunConfig(epochs=2, augment=Augment(size=8), batch_size=128, ema=0.8)
    run = snapshot(cfg)
    train(run)
    return run


def test_prediction_and_cam(trained):
    for name in ["last.pt", next((trained / "ckpts").glob("best-*.safetensors")).name]:
        p = Prediction.model_validate(
            execute(Task(kind="predict", run=trained.name, weight=name, sample=0))
        )
        assert p.heatmap.startswith("data:image/png;") and p.image and p.elapsed_ms > 0
        assert p.expected and len(p.scores) == 10 and abs(sum(v for _, v in p.scores) - 1) < 1e-5
        assert p.label == p.scores[0][0]
    value = json.dumps(torch.ones((1, 8, 8)).tolist())
    assert (
        execute(Task(kind="predict", run=trained.name, kind_input="tensor", value=value))["sample"]
        is None
    )
    buff = io.BytesIO()
    Image.new("RGB", (12, 18)).save(buff, "PNG")
    value = base64.b64encode(buff.getvalue()).decode()
    assert execute(Task(kind="predict", run=trained.name, kind_input="image", value=value))["image"]


def test_eval_matches_test_split(trained):
    metrics = Evaluation.model_validate(execute(Task(kind="evaluate", run=trained.name)))
    assert (
        metrics.count
        == len(read_json(trained / "split.json")["test"])
        == sum(map(sum, metrics.confusion))
    )
    assert metrics.roc and metrics.pr and metrics.auroc is not None
    assert metrics.highest_loss[0].loss >= metrics.highest_loss[-1].loss
    assert all(r.expected != r.prediction for r in metrics.confident_errors)
    item = metrics.highest_loss[0]
    p = execute(Task(kind="predict", run=trained.name, sample=item.sample))
    assert p["expected"] == item.expected and p["label"] == item.prediction


def test_text_prediction(workspace, tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("text,label\na,a\nb,b\n" * 1 + "left,a\nright,b\n" * 10)
    entry = acquire(Source(name="Letters", location=str(path), provider="local"))
    cfg = RunConfig(dataset=entry.id, epochs=1, model=Recipe(name="ByteBloom"))
    run = snapshot(cfg)
    train(run)
    assert (
        execute(Task(kind="predict", run=run.name, kind_input="text", value="hello"))["text"] == "hello"
    )


def test_wrong_provenance(trained):
    path = trained / "ckpts/last.pt"
    data = torch.load(path, weights_only=True)
    data["snapshot"] = "bad"
    torch.save(data, path)
    with pytest.raises(ValueError, match="provenance"):
        execute(Task(kind="predict", run=trained.name))


def test_weight_metadata_and_download(trained):
    from fastapi.testclient import TestClient

    from backend.app import create_app

    with TestClient(create_app(), base_url="http://127.0.0.1") as c:
        c.headers["X-Flora-Token"] = c.get("/api/session").json()["token"]
        weights = c.get("/api/weights").json()
        assert len(weights) == 2 and all(w["run"] == trained.name for w in weights)
        path = "/api/weights/" + trained.name + "/last.pt"
        assert c.post(path, json={"note": "promising", "star": True}).is_success
        assert next(w for w in c.get("/api/weights").json() if w["file"] == "last.pt")["annotation"][
            "star"
        ]
        assert c.get(path).content == (trained / "ckpts/last.pt").read_bytes()
        assert not c.get("/api/weights/" + trained.name + "/config.yaml").is_success
