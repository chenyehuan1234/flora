from __future__ import annotations

import math

import torch
from torch import nn

from ..config import RunConfig
from ..datasets.pipeline import infer_shape
from ..datasets.registry import read_entry
from ..models.factory import build, logits


def inspect_model(cfg: RunConfig):
    data = read_entry(cfg.dataset)
    shape = cfg.input_shape or infer_shape(cfg, data)
    batch = 2
    if math.prod(shape) * batch > 32_000_000:
        raise ValueError("Dry-run shape exceeds the 32M-element safety budget")
    x = torch.zeros([batch, *shape], dtype=torch.long if data.kind == "text" else torch.float32)
    if data.kind == "text":
        x.fill_(1)
    model = build(cfg, shape=shape)
    layers = []
    macs = 0
    acts = 0

    dense = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)

    def hook(name):
        def record(m, inputs, output):
            nonlocal macs, acts
            if not torch.is_tensor(output):
                return
            count = output.numel()
            acts += count * output.element_size()
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                macs += count * (m.in_channels // m.groups) * math.prod(m.kernel_size)
            elif isinstance(m, nn.Linear):
                macs += count * m.in_features
            layers.append(
                {
                    "name": name,
                    "type": type(m).__name__,
                    "shape": list(output.shape),
                    "params": sum(p.numel() for p in m.parameters(recurse=isinstance(m, dense))),
                }
            )

        return record

    handles = [
        m.register_forward_hook(hook(n))
        for n, m in model.named_modules()
        if "parametrizations" not in n.split(".") and (isinstance(m, dense) or not list(m.children()))
    ]
    try:
        with torch.inference_mode():
            out = logits(model.eval()(x))
    finally:
        for h in handles:
            h.remove()
    expected = [batch, cfg.model.classes or len(data.classes)]
    if data.kind == "segmentation":
        expected.extend(shape[1:])
    if list(out.shape) != expected:
        raise ValueError(f"Logits shape {list(out.shape)}; expected {expected} for this dataset")
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite outputs in preflight")
    params = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # FP32 params + grads + optimizer states + a forward/backward activation estimate.
    estimate = (
        4 * (params * (2 if cfg.ema else 1) + train * (2 if cfg.optimizer == "sgd" else 3))
        + 2 * (acts + x.numel() * x.element_size()) * cfg.batch_size // batch
    )
    return {
        "input": list(x.shape),
        "output": list(out.shape),
        "params": params,
        "trainable": train,
        "layers": layers,
        "macs": macs // batch,
        "flops": 2 * macs // batch,
        "estimated_bytes": estimate,
        "note": "Conv/Linear MACs per example; memory proxy for configured batch, not measured peak.",
    }
