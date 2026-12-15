"""CPU accumulators for pixel or example classification."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..datasets.pipeline import as_picture, image_uri, samples
from ..datasets.registry import read_entry
from ..models.factory import logits
from ..store import write_json
from .runtime import get_rng, objective, put_rng


def confusion_scores(cm):
    tp = np.diag(cm).astype(float)
    actual = cm.sum(1)
    predicted = cm.sum(0)

    def average(d, t):
        active = d > 0
        return float((t[active] / d[active]).mean()) if active.any() else 0.0

    return {
        "accuracy": float(tp.sum() / max(1, cm.sum())),
        "f1": average(actual + predicted, 2 * tp),
        "miou": average(actual + predicted - tp, tp),
    }


def overlay(image, mask):
    from PIL import Image

    pix = np.asarray(image.convert("RGB")).copy()
    classes = mask.detach().cpu().numpy()
    colors = np.stack([(classes * k) % 155 + 80 for k in [109, 53, 17]], axis=-1)
    mask = classes > 0
    pix[mask] = pix[mask] * 0.48 + colors[mask] * 0.52
    return image_uri(Image.fromarray(pix))


def qualitative(x, target, pred, entry, cfg):
    item = {}
    if entry.kind in ("image", "segmentation"):
        image = as_picture(x, cfg.augment)
        item["image"] = image_uri(image)
    else:
        item["text"] = str(x.cpu().flatten()[:30].tolist())
    if target.ndim > 0:
        item["truth_mask"] = overlay(image, target)
        item["prediction_mask"] = overlay(image, pred)
    else:
        item.update(
            truth=entry.classes[target.item()],
            prediction=str(pred.item())
            if pred.item() >= len(entry.classes)
            else entry.classes[pred.item()],
        )
    return item


@torch.inference_mode()
def generated(model, x):
    """Optional image renderer: preserve the training RNG even for stochastic generation."""
    render = getattr(model, "generate_samples", None)
    if not callable(render):
        return []
    rng = get_rng()
    try:
        values = render(x.detach().clone())
        if (
            not torch.is_tensor(values)
            or values.ndim != 4
            or len(values) != len(x)
            or values.shape[1] not in (1, 3)
        ):
            raise ValueError("generate_samples(x) must return B x (1 or 3) x H x W")
        if min(values.shape[-2:]) < 1 or values.numel() > 64_000_000 or not torch.isfinite(values).all():
            raise ValueError("generate_samples(x) returned an empty, excessive or non-finite image")
        from torchvision.transforms.functional import to_pil_image

        return [image_uri(to_pil_image(row)) for row in values.detach().cpu().float().clamp(0, 1)]
    finally:
        put_rng(rng)


@torch.inference_mode()
def validate(cfg, model, device, run, epoch):
    val = samples(cfg, "val", epoch)
    entry = read_entry(cfg.dataset)
    k = cfg.model.classes or len(entry.classes)
    if k > 4096:
        raise ValueError("Dense confusion matrix is limited to 4096 labels")
    cm = np.zeros((k, k), dtype=np.int64)
    items = []
    total = 0
    loss = 0.0
    model.eval()
    loader = DataLoader(
        val, batch_size=cfg.batch_size, generator=torch.Generator().manual_seed(cfg.seed)
    )
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = logits(model(x))
        loss += float(objective(model, cfg.loss, out, y)) * len(x)
        total += len(x)
        pred = out.argmax(1)
        keys = (y * k + pred).reshape(-1).cpu()
        cm += torch.bincount(keys, minlength=k * k).reshape(k, k).numpy()
        n = min(len(x), 6 - len(items))
        previews = generated(model, x[:n]) if n else []
        for j in range(n):
            item = qualitative(x[j], y[j], pred[j], entry, cfg)
            if previews:
                item["generated"] = previews[j]
            items.append(item)
    scores = confusion_scores(cm)
    scores["loss"] = loss / max(1, total)
    write_json(
        run / "qualitative" / f"{epoch:04d}.json",
        {
            "epoch": epoch,
            "examples": items,
            "confusion": cm.tolist() if k <= 256 else [],
            "labels": entry.classes,
            "scores": scores,
        },
    )
    return scores
