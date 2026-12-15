"""Dataset readers and repeatable per-record preprocessing; torch is worker-only."""

from __future__ import annotations

import base64
import io
import random
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import RandAugment
from torchvision.transforms import functional as F

from ..config import Augment, Entry, RunConfig
from ..store import data_dir, read_json
from .registry import read_entry


def image_uri(img: Image.Image, max_side=240) -> str:
    img = img.copy().convert("RGB")
    img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def as_picture(x: torch.Tensor, a: Augment) -> Image.Image:
    x = x.detach().clone().cpu().float()
    if a.normalize:
        x = x * torch.tensor(a.std)[:, None, None] + torch.tensor(a.mean)[:, None, None]
    return F.to_pil_image(x.clamp(0, 1))


@lru_cache(maxsize=3)
def tokenizer(name):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, trust_remote_code=False)


def transform_input(value, kind: str, a: Augment, training=False, mask=None):
    if kind == "text":
        if a.tokenizer == "byte":
            ids = [b + 1 for b in str(value).encode("utf-8")[: a.length]]
            return torch.tensor(ids + [0] * (a.length - len(ids)), dtype=torch.long), None
        encoded = tokenizer(a.tokenizer)(
            str(value), truncation=True, padding="max_length", max_length=a.length, return_tensors="pt"
        )
        return encoded.input_ids[0], None
    if kind == "tabular":
        return torch.as_tensor(value, dtype=torch.float32), None
    img = value.convert("L" if a.channels == 1 else "RGB").resize(
        (a.size, a.size), Image.Resampling.BILINEAR
    )
    if mask is not None:
        mask = mask.resize(img.size, Image.Resampling.NEAREST)
    if training and a.flip and torch.rand(1).item() < 0.5:
        img = F.hflip(img)
        if mask is not None:
            mask = F.hflip(mask)
    if training and a.rand_augment:
        if mask is not None:
            # Geometry of image and target must remain paired.
            img = F.adjust_contrast(img, 0.65 + torch.rand(1).item() * 0.7)
            img = F.adjust_brightness(img, 0.75 + torch.rand(1).item() * 0.5)
        else:
            img = RandAugment()(img)
    x = F.to_tensor(img)
    if a.normalize:
        x = F.normalize(x, a.mean, a.std)
    y = None if mask is None else torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())
    return x, y


@contextmanager
def seeded(seed):
    py = random.getstate()
    n = np.random.get_state()
    t = torch.random.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(py)
        np.random.set_state(n)
        torch.random.set_rng_state(t)


def infer_shape(cfg: RunConfig, data: Entry):
    a = cfg.augment
    if data.kind == "text":
        return [a.length]
    if data.kind == "tabular":
        return [len(data.features)]
    return [a.channels, a.size, a.size]


def load_hook(source: str):
    env = {}
    exec(compile(source, "dataset_hook.py", "exec"), env)
    if not callable(env.get("transform")) and not callable(env.get("build_dataset")):
        raise ValueError("Define transform(x, y, index, training) or build_dataset(base, training)")
    return env


class Samples(Dataset):
    def __init__(self, cfg: RunConfig, phase="train", epoch=0, training=None, seed_offset=0):
        self.cfg, self.phase, self.epoch = cfg, phase, epoch
        self.training = phase == "train" if training is None else training
        self.seed_offset = seed_offset
        self.entry = read_entry(cfg.dataset)
        d = data_dir(cfg.dataset)
        self.ids = (
            read_json(d / "split.json")[phase] if phase != "all" else list(range(self.entry.count))
        )
        self.hook = None
        if cfg.dataset == "digits":
            with np.load(d / "digits.npz") as raw:
                self.x, self.y = raw["x"], raw["y"]
        else:
            from .local import IndexedData

            self.reader = IndexedData(d, self.entry)

    def raw(self, index):
        if self.cfg.dataset == "digits":
            return Image.fromarray(self.x[index]), int(self.y[index]), None
        return self.reader.get(index)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, offset):
        i = self.ids[offset]
        value, label, mask = self.raw(i)
        with seeded(self.cfg.seed + self.epoch * 1_000_003 + i + self.seed_offset):
            x, y = transform_input(value, self.entry.kind, self.cfg.augment, self.training, mask)
            y = torch.tensor(label, dtype=torch.long) if y is None else y
            if self.cfg.augment.hook:
                if self.hook is None:
                    self.hook = load_hook(self.cfg.augment.hook)
                if "transform" in self.hook:
                    x, y = self.hook["transform"](x, y, i, self.training)
        return x, y


def samples(cfg, phase, epoch=0, training=None, seed_offset=0):
    ds = Samples(cfg, phase, epoch, training, seed_offset)
    if cfg.augment.hook:
        wrapping = load_hook(cfg.augment.hook).get("build_dataset")
        if wrapping:
            return wrapping(ds, ds.training)
    return ds
