from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch import nn

from ..config import RunConfig


def device_for(request="auto"):
    cuda = torch.cuda.is_available()
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if request == "auto":
        request = "cuda" if cuda else "mps" if mps else "cpu"
    if request == "cuda" and not cuda or request == "mps" and not mps:
        raise ValueError(f"{request.upper()} unavailable. Choose Auto or CPU.")
    return torch.device(request)


def seed_all(cfg: RunConfig):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, int(os.getenv("FLORA_THREADS", min(4, os.cpu_count() or 1)))))
    torch.use_deterministic_algorithms(cfg.deterministic)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = not cfg.deterministic
        torch.backends.cudnn.deterministic = cfg.deterministic


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "mps":
        torch.mps.synchronize()


def get_rng():
    n = np.random.get_state()
    return {
        "py": random.getstate(),
        "numpy": (n[0], n[1].tolist(), *n[2:]),
        "cpu": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
    }


def put_rng(v):
    random.setstate(v["py"])
    n = v["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    torch.random.set_rng_state(v["cpu"])
    if v["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(v["cuda"])
    if v["mps"] is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(v["mps"])


def objective(original: nn.Module, method: str, pred, target):
    if method == "custom":
        if not hasattr(original, "compute_loss"):
            raise ValueError("Define compute_loss(self, logits, targets)")
        return original.compute_loss(pred, target)
    if method == "mse":
        one_hot = nn.functional.one_hot(target, num_classes=pred.shape[1]).movedim(-1, 1)
        return nn.functional.mse_loss(pred, one_hot.float())
    if method == "nll":
        return nn.functional.nll_loss(pred.log_softmax(dim=1), target)
    return nn.functional.cross_entropy(pred, target)


def optimizer_for(cfg, model):
    cls = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg.optimizer]
    other = {"momentum": 0.9} if cfg.optimizer == "sgd" else {}
    opt = cls(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        **other,
    )
    if cfg.scheduler == "cosine":
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    elif cfg.scheduler == "step":
        sch = torch.optim.lr_scheduler.StepLR(opt, max(1, cfg.epochs // 3), gamma=0.5)
    else:
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    return opt, sch


@torch.no_grad()
def update_average(average, model, decay):
    if average is None:
        return
    state = model.state_dict()
    for k, v in average.state_dict().items():
        if v.is_floating_point():
            v.lerp_(state[k], 1 - decay)
        else:
            v.copy_(state[k])


def loader_workers(requested):
    """Do not leave DataLoader waiting forever if the OS forbids sharing descriptors."""
    import socket

    if (
        requested
        and hasattr(socket, "AF_UNIX")
        and torch.multiprocessing.get_sharing_strategy() == "file_descriptor"
    ):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
                pass
        except OSError as exc:
            print(f"WARN Local descriptor sharing unavailable: {exc}. Using workers=0.", flush=True)
            return 0
    return requested
