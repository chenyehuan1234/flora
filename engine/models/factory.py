"""Trusted Python plug-ins run only inside the isolated engine process."""

from __future__ import annotations

import inspect
from pathlib import Path

import torch
from torch import nn

from ..config import RunConfig
from ..datasets.pipeline import infer_shape
from ..datasets.registry import read_entry
from .scaffold import source_for


def build(cfg: RunConfig, *, shape=None, run: Path | None = None, restore=False):
    entry = read_entry(cfg.dataset)
    classes = cfg.model.classes or len(entry.classes)
    shape = shape or cfg.input_shape or infer_shape(cfg, entry)
    if classes < len(entry.classes):
        raise ValueError("Classifier is too small for this dataset")
    recipe = cfg.model
    if recipe.provider in ("native", "custom"):
        src = (run / "model.py").read_text(encoding="utf-8") if run else source_for(recipe)
        env = {"torch": torch, "nn": nn, "__name__": "flora_model"}
        exec(compile(src, str(run / "model.py") if run else "model.py", "exec"), env)
        ctor = env.get("Model")
        if not isinstance(ctor, type) or not issubclass(ctor, nn.Module):
            raise TypeError("Define class Model(nn.Module)")
        params = inspect.signature(ctor).parameters
        kwargs = {
            k: v for k, v in {"input_shape": tuple(shape), "num_classes": classes}.items() if k in params
        }
        model = ctor(**kwargs)
    else:
        from .providers import external

        if run and (run / "model.py").read_text(encoding="utf-8") != source_for(recipe):
            raise ValueError(
                "The installed model adapter differs from this saved run. Restore its source version first."
            )
        model = external(recipe, classes, shape, restore, run)
    if recipe.freeze_backbone or recipe.lora_rank:
        from .adapt import adapt

        model = adapt(model, recipe)
    return model


def logits(output):
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict):
        return output["out"]
    return output
