import pytest
import torch

from engine.config import Recipe, RunConfig
from engine.jobs import Task, execute
from engine.models.factory import build
from engine.store import snapshot


def test_frozen_and_lora(workspace):
    plain = RunConfig(model=Recipe(freeze_backbone=True))
    model = build(plain)
    assert [key for key, p in model.named_parameters() if p.requires_grad] == [
        "classifier.weight",
        "classifier.bias",
    ]
    adapted = RunConfig(model=Recipe(lora_rank=2))
    model = build(adapted)
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.1)
    before = {k: v.clone() for k, v in model.named_parameters()}
    output = model(torch.randn(2, 1, 28, 28))
    output.sum().backward()
    optim.step()
    changed = {k for k, v in model.named_parameters() if not torch.equal(before[k], v)}
    assert any("lora" in k for k in changed)
    assert all("lora" in k or "classifier" in k for k in changed)


@pytest.mark.parametrize("provider", ["torchvision", "timm"])
def test_registry_and_vision_head(workspace, provider):
    pytest.importorskip(provider)
    hits = execute(Task(kind="catalog", provider=provider, query="resnet18"))
    assert "resnet18" in hits["models"]
    cfg = RunConfig(model=Recipe(provider=provider, name="resnet18", freeze_backbone=True))
    run = snapshot(cfg)
    model = build(cfg, run=run)
    assert model.eval()(torch.rand(2, 1, 28, 28)).shape == (2, 10)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 5130


def test_transformers_tiny(workspace, tmp_path):
    pytest.importorskip("transformers")
    from engine.config import Source
    from engine.datasets.acquire import acquire

    data = tmp_path / "letters.csv"
    data.write_text("text,label\n" + "e,easy\nh,hard\n" * 8)
    entry = acquire(Source(provider="local", location=str(data)))
    cfg = RunConfig(
        dataset=entry.id, model=Recipe(provider="transformers", name="flora/tiny-bert", lora_rank=2)
    )
    run = snapshot(cfg)
    model = build(cfg, run=run)
    assert model(torch.ones(2, 64, dtype=torch.long)).shape == (2, 2)
    assert (run / "provider.json").is_file()
    restored = build(cfg, run=run, restore=True)
    restored.load_state_dict(model.state_dict())


def test_hub_id_no_local_path(workspace):
    with pytest.raises(ValueError):
        build(RunConfig(model=Recipe(provider="transformers", name="../not-a-hub-model")), shape=[64])
