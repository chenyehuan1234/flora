"""Low-rank weight deltas for Linear and dense Conv; first forward equals the base."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class Delta(nn.Module):
    def __init__(self, w, rank):
        super().__init__()
        out, size = w.shape[0], w[0].numel()
        r = min(rank, size, out)
        self.lora_a = nn.Parameter(w.new_empty((r, size)))
        self.lora_b = nn.Parameter(w.new_zeros((out, r)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = 1 / math.sqrt(r)

    def forward(self, base):
        return base + (self.lora_b @ self.lora_a).reshape_as(base) * self.scale


def is_head(path):
    return any(
        n
        in {
            "classifier",
            "fc",
            "head",
            "heads",
            "score",
            "last_linear",
            "lm_head",
            "classification_head",
        }
        for n in path.split(".")
    )


def fix_bn(module, _):
    if module.training:
        for name, m in module.named_modules():
            if not is_head(name) and isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def adapt(model, recipe):
    layers = list(model.named_modules())
    if not any(is_head(n) for n, _ in layers):
        raise ValueError(
            "Name a classifier module 'classifier', 'fc', 'head' or 'score' for freezing and LoRA"
        )
    for key, p in model.named_parameters():
        p.requires_grad_(is_head(key))
    n = 0
    if recipe.lora_rank:
        for key, m in layers:
            if is_head(key) or not isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                continue
            if getattr(m, "groups", 1) > 1:
                continue
            parametrize.register_parametrization(m, "weight", Delta(m.weight, recipe.lora_rank))
            n += 1
        if not n:
            raise ValueError("No eligible backbone Linear or dense convolution layers for LoRA")
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("No trainable head parameters")
    model.register_forward_pre_hook(fix_bn)
    return model


def merged(model):
    """Fold deltas on a private model for tracing and portable export, not the live optimizer."""
    with torch.no_grad():
        for module in list(model.modules()):
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
    return model
