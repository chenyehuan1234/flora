"""Trusted code, untrusted data: weights-only loads with run snapshot checks."""

from __future__ import annotations

import base64
import io
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn

from ..config import Entry, RunConfig
from ..core.quality import overlay
from ..core.runtime import device_for, seed_all, sync
from ..datasets.pipeline import (
    Samples,
    as_picture,
    image_uri,
    infer_shape,
    load_hook,
    samples,
    transform_input,
)
from ..datasets.registry import read_entry
from ..models.factory import build, logits
from ..results import Prediction
from ..store import checked_config, digest, run_dir
from .assets import asset


@dataclass
class Loaded:
    run: Path
    cfg: RunConfig
    entry: Entry
    device: torch.device
    model: nn.Module
    name: str

    def label(self, index):
        return self.entry.classes[index] if 0 <= index < len(self.entry.classes) else str(index)


def load(rid, name):
    run = run_dir(rid)
    path = asset(run, name)
    cfg = checked_config(run)
    seed_all(cfg)
    entry = read_entry(cfg.dataset)
    device = device_for(cfg.backend.device if cfg.backend.kind == "local" else "auto")
    expected = digest(run / "snapshot.json")
    if path.suffix == ".pt":
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if checkpoint.get("snapshot") != expected:
            raise ValueError("Checkpoint provenance mismatch")
        weights = checkpoint.get("ema") or checkpoint["model"]
        del checkpoint
    else:
        with safe_open(path, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            if metadata.get("snapshot") != expected or metadata.get("run") != rid:
                raise ValueError("Safetensors provenance mismatch")
            weights = {k: f.get_tensor(k) for k in f.keys()}
    model = build(cfg, run=run, restore=True)
    model.load_state_dict(weights, strict=True)
    return Loaded(run, cfg, entry, device, model.to(device).eval(), name)


def single(ctx, task):
    cfg, e = ctx.cfg, ctx.entry
    i = None
    y = None
    text = None
    if task.kind_input == "sample":
        ds = samples(cfg, "test", training=False)
        i = task.sample if task.sample is not None else secrets.randbelow(len(ds))
        if i >= len(ds):
            raise ValueError(f"Choose a test index from 0 to {len(ds) - 1}")
        x, y = ds[i]
        if e.kind in {"text", "tabular"}:
            original = Samples(cfg, "test", training=False)
            if i < len(original):
                text = str(original.raw(original.ids[i])[0])[:1500]
    elif task.kind_input == "tensor":
        x = torch.tensor(json.loads(task.value), dtype=torch.long if e.kind == "text" else torch.float32)
        shape = tuple(cfg.input_shape or infer_shape(cfg, e))
        if tuple(x.shape) == (1, *shape):
            x = x[0]
        if tuple(x.shape) != shape:
            raise ValueError(f"Expected one model-ready tensor of shape {list(shape)}")
        text = str(x.flatten()[:24].tolist())
    else:
        if task.kind_input == "image":
            if e.kind not in {"image", "segmentation"}:
                raise ValueError("Choose image weights first")
            payload = task.value.split(",")[-1]
            decoded = base64.b64decode(payload, validate=True)
            with Image.open(io.BytesIO(decoded)) as im:
                if im.width * im.height > 40_000_000:
                    raise ValueError("Image exceeds 40 megapixels")
                raw = im.convert("RGB")
        else:
            if e.kind != "text":
                raise ValueError("Choose text weights first")
            raw = task.value
            text = raw[:1500]
        x, _ = transform_input(raw, e.kind, cfg.augment, False)
        if cfg.augment.hook:
            fn = load_hook(cfg.augment.hook).get("transform")
            if fn:
                x, _ = fn(x, torch.tensor(-1), -1, False)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("Input contains NaN or infinity")
    return x.unsqueeze(0).to(ctx.device), y, i, text


def grad_cam(model, x, target, image):
    maps = []

    def capture(m, inputs, out):
        if torch.is_tensor(out) and out.ndim == 4 and min(out.shape[-2:]) > 1:
            maps.append(out)

    hooks = [m.register_forward_hook(capture) for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not hooks:
        return None
    try:
        with torch.enable_grad():
            outs = logits(model(x.detach().requires_grad_(True)))
            score = outs[0, target].mean()
            if not score.requires_grad:
                return None
            for a in reversed(maps):
                if not a.requires_grad:
                    continue
                gradient = torch.autograd.grad(score, a, allow_unused=True, retain_graph=True)[0]
                if gradient is None:
                    continue
                cam = (gradient.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True).relu()
                cam = nn.functional.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)
                cam = cam.detach().cpu().numpy()[0, 0]
                cam = cam / (cam.max() + 1e-12)
                base = np.asarray(image.convert("RGB")).astype(float)
                color = np.stack([225 + 30 * cam, 100 + 126 * cam, 176 - 120 * cam], axis=-1)
                alpha = 0.8 * cam[..., None]
                return image_uri(Image.fromarray((base * (1 - alpha) + color * alpha).astype(np.uint8)))
    except (RuntimeError, ValueError):
        return None
    finally:
        for h in hooks:
            h.remove()


def predict(ctx, task):
    x, y, i, text = single(ctx, task)
    with torch.inference_mode():
        logits(ctx.model(x))
        sync(ctx.device)
        start = perf_counter()
        out = logits(ctx.model(x))
        sync(ctx.device)
        ms = (perf_counter() - start) * 1000
        probs = out.float().softmax(1)[0]
        if not bool(torch.isfinite(probs).all()):
            raise ValueError("Invalid model output")
        values = probs.flatten(1).mean(1) if probs.ndim == 3 else probs
        order = values.argsort(descending=True)
        target = int(order[0])
        scores = [(ctx.label(j), float(values[j])) for j in order[:1024].tolist()]
        mask = probs.argmax(0) if probs.ndim == 3 else None
    image = cam = paint = None
    notes = ["Warm forward only; excludes input preprocessing and explanation."]
    if ctx.entry.kind in {"image", "segmentation"} and x.ndim == 4 and x.shape[1] in (1, 3):
        pic = as_picture(x[0], ctx.cfg.augment)
        image = image_uri(pic)
        cam = grad_cam(ctx.model, x, target, pic)
        if cam is None:
            notes.append("No differentiable spatial convolution found for Grad-CAM.")
        if mask is not None:
            paint = overlay(pic, mask)
            notes.append("Scores are mean class probabilities over pixels.")
    if len(order) > 1024:
        notes.append("Showing top 1,024 classes.")
    return Prediction(
        label=ctx.label(target),
        confidence=float(values[target]),
        scores=scores,
        elapsed_ms=ms,
        sample=i,
        expected=ctx.label(int(y)) if y is not None and y.ndim == 0 else None,
        image=image,
        text=text,
        heatmap=cam,
        overlay=paint,
        note=" ".join(notes),
    )


def perform(task, progress):
    progress(0.02, "Verifying selected weight and dataset")
    evaluation_token = None
    if task.kind == "evaluate":
        from .evaluation_cache import identity

        evaluation_token = identity(run_dir(task.run), task.weight)
    ctx = load(task.run, task.weight)
    progress(0.1, "Model loaded · " + str(ctx.device))
    if task.kind == "predict":
        result = predict(ctx, task)
    elif task.kind == "evaluate":
        from .evaluation import evaluate

        result = evaluate(ctx, progress)
        from .evaluation_cache import save

        save(ctx.run, task.weight, evaluation_token, result.model_dump(mode="json"))
    elif task.kind == "export":
        from .deploy import export

        result = export(ctx, task.format, progress)
    elif task.kind == "benchmark":
        from .deploy import benchmark

        result = benchmark(ctx, task.batches, task.iterations, progress)
    else:
        raise ValueError("Unknown model operation")
    return result.model_dump(mode="json")
