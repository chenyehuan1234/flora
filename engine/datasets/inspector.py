"""Preview the exact same preprocessing path used by training."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from ..results import Preview, PreviewItem
from .pipeline import Samples, as_picture, image_uri, samples


def color_mask(y):
    mask = np.asarray(y, dtype=np.int64)
    colors = (np.arange(256)[:, None] * np.array([[91, 53, 121]]) + np.array([[135, 41, 98]])) % 256
    colors[0] = [19, 21, 27]
    return Image.fromarray(colors[mask % 256].astype(np.uint8))


def preview(config, offset, limit, partition="all"):
    training = partition in {"all", "train"}
    ds = Samples(config, partition, training=training)
    wrapped = samples(config, partition, training=training) if config.augment.hook else ds
    rows = []
    for i in range(offset, min(len(wrapped), offset + limit)):
        if i >= len(ds.ids):
            break
        original_index = ds.ids[i]
        raw, label, _ = ds.raw(original_index)
        x, y = wrapped[i]
        img = ds.entry.kind in {"image", "segmentation"}
        caption = ds.entry.classes[label]
        if img:
            original = image_uri(raw)
            transformed = image_uri(as_picture(x, config.augment))
        else:
            original = str(raw)[:1000]
            transformed = json.dumps(x.flatten().tolist()[:256])
        rows.append(
            PreviewItem(
                index=original_index,
                label=caption,
                shape=list(x.shape),
                original=original,
                transformed=transformed,
                mask=image_uri(color_mask(y)) if y.ndim == 2 else None,
                minimum=x.min().item(),
                maximum=x.max().item(),
            )
        )
    return Preview(offset=offset, total=len(wrapped), items=rows).model_dump(mode="json")
