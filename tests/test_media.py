"""Epoch media and real per-pixel validation on a tiny annotated dataset."""

import pytest
import torch
from PIL import Image, ImageDraw

from engine.config import Augment, Recipe, RunConfig, Source
from engine.core.trainer import train
from engine.datasets.acquire import acquire
from engine.jobs import Task, execute
from engine.models.scaffold import SEG
from engine.results import Qualitative
from engine.store import read_json, snapshot


def test_masks_generated_and_test_matrix(workspace, tmp_path):
    root = tmp_path / "sample"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for i in range(24):
        img = Image.new("L", (16, 16), color=i)
        ImageDraw.Draw(img).rectangle([4, 4, 11, 11], fill=255)
        img.save(root / f"images/{i}.png")
        (root / f"labels/{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    entry = acquire(Source(provider="local", location=str(root), task="segmentation"))
    code = (
        SEG
        + """
    def generate_samples(self,x):
        # Show a segmentation model's generated matte alongside the source and thresholded mask.
        return self(x).softmax(1)[:,1:2]
"""
    )
    cfg = RunConfig(
        dataset=entry.id,
        model=Recipe(provider="custom", code=code),
        augment=Augment(size=16, flip=True, rand_augment=True),
        epochs=2,
        batch_size=5,
    )
    run = snapshot(cfg)
    train(run)
    for ep in (1, 2):
        gallery = Qualitative.model_validate(read_json(run / "qualitative" / f"{ep:04d}.json"))
        assert 0 <= gallery.scores["miou"] <= 1
        assert all(
            s.truth_mask and s.prediction_mask and s.generated.startswith("data:image/png")
            for s in gallery.examples
        )
    assert execute(Task(kind="predict", run=run.name, sample=0))["overlay"]
    result = execute(Task(kind="evaluate", run=run.name))
    assert sum(map(sum, result["confusion"])) == entry.splits["test"] * 16 * 16


def test_generated_rng_isolation(workspace):
    from engine.core.quality import generated

    class Toy:
        def generate_samples(self, x):
            return torch.rand_like(x)

    rng = torch.random.get_rng_state().clone()
    assert len(generated(Toy(), torch.ones(2, 3, 8, 8))) == 2
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="generate_samples"):
        generated(Toy(), torch.ones(2, 3))


def test_bf16(workspace):
    cfg = RunConfig(
        epochs=1, amp="bf16", model=Recipe(name="MeadowMLP"), augment=Augment(size=8), batch_size=128
    )
    run = snapshot(cfg)
    train(run)
    assert read_json(run / "latest.json")["loss"] > 0
