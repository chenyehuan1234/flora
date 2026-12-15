import json

import pytest
import torch

from engine.config import Augment, Recipe, RunConfig
from engine.core.trainer import train
from engine.store import read_json, snapshot


def test_resume_is_exact(workspace):
    cfg = RunConfig(
        epochs=2,
        batch_size=96,
        accumulate=3,
        ema=0.97,
        model=Recipe(name="MeadowMLP"),
        augment=Augment(size=8, flip=True),
        best_k=1,
    )
    baseline = snapshot(cfg)
    train(baseline)
    other = snapshot(cfg)
    (other / "pause.request").touch()
    train(other)
    assert read_json(other / "state.json")["status"] == "paused"
    first = torch.load(other / "ckpts/last.pt", weights_only=True)
    assert first["progress"]["step"] == 1 and first["progress"]["batch"] == 3
    for name in ("rng", "optimizer", "scheduler", "grad_scaler", "ema", "model"):
        assert name in first
    # A meaninful test: emulate trailing metrics after an unclean exit.
    with (other / "metrics.jsonl").open("ab") as f:
        f.write(b'{"step":999}\n')
    train(other, resume=True)

    def seq(run):
        return [
            (m["step"], m["event"], m["loss"], m["lr"], m["accuracy"])
            for m in map(json.loads, (run / "metrics.jsonl").read_text().splitlines())
        ]

    assert seq(other) == seq(baseline)

    def weights(run):
        return torch.load(run / "ckpts/last.pt", weights_only=True)

    a, b = weights(baseline), weights(other)
    for key in ("model", "ema"):
        assert all(torch.equal(a[key][k], b[key][k]) for k in a[key])
    assert len(list((other / "ckpts").glob("best*.safetensors"))) == 1
    assert read_json(other / "state.json")["status"] == "completed"
    assert read_json(other / "qualitative/0002.json")["examples"]
    assert read_json(other / "snapshot.json")["dataset"]


def test_shape_snapshot_guard(workspace):
    cfg = RunConfig()
    run = snapshot(cfg)
    (run / "model.py").write_text("pass")
    with pytest.raises(ValueError, match="Immutable"):
        train(run)


def test_restricted_worker_fallback(monkeypatch, capsys):
    import socket

    from engine.core.runtime import loader_workers

    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix descriptor test")
    monkeypatch.setattr(torch.multiprocessing, "get_sharing_strategy", lambda: "file_descriptor")

    def unavailable(*args):
        raise PermissionError("No local socket")

    monkeypatch.setattr(socket, "socket", unavailable)
    assert loader_workers(2) == 0
    assert "workers=0" in capsys.readouterr().out


def test_early_stop_before_max_and_keep_best(workspace):
    code = """import torch
from torch import nn
class Model(nn.Module):
    def __init__(self,num_classes):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(1,num_classes))
    def forward(self,x):
        return (self.bias*0).expand(len(x),-1)
"""
    cfg = RunConfig(
        epochs=6,
        batch_size=128,
        patience=1,
        best_k=1,
        augment=Augment(size=8),
        model=Recipe(provider="custom", code=code),
    )
    run = snapshot(cfg)
    result = train(run)
    assert result.epoch == 2 and result.message == "Early stopping"
    assert (run / "ckpts/last.pt").is_file() and (run / "ckpts/best-0001.safetensors").is_file()
    assert len(list((run / "ckpts").glob("*.safetensors"))) == 1
