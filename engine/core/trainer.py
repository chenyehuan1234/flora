"""One isolated training worker. Pauses only at optimizer boundaries."""

from __future__ import annotations

import math
import os
import platform
import time
import traceback
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from filelock import FileLock
from torch.utils.data import DataLoader

from ..config import Metric
from ..datasets.pipeline import samples
from ..models.factory import build, logits
from ..store import checked_config, state, write_json
from .checkpoint import Checkpoints, append_metric
from .quality import validate
from .runtime import device_for, loader_workers, objective, optimizer_for, seed_all, update_average


def environment(device):
    libs = {}
    for name in (
        "torch",
        "torchvision",
        "timm",
        "scikit-learn",
        "numpy",
        "pillow",
        "transformers",
        "safetensors",
    ):
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            pass
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "device": str(device),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "libs": libs,
    }


def train(run: Path, resume=False, on_step=None):
    with FileLock(str(run / ".train.lock"), timeout=0):
        try:
            return _train(run, resume, on_step)
        except BaseException as exc:
            print(traceback.format_exc(), flush=True)
            state(run, "failed", str(exc)[:1600], pid=None)
            raise


def _train(run, resume, on_step):
    cfg = checked_config(run)
    seed_all(cfg)
    device = device_for(cfg.backend.device)
    if cfg.amp == "fp16" and device.type != "cuda":
        raise ValueError("fp16 training requires CUDA")
    if cfg.amp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bf16")
    if device.type == "mps" and cfg.amp != "off":
        raise ValueError("Use full precision on MPS")
    meta = environment(device)
    meta["loader_workers"] = loader_workers(cfg.workers)
    write_json(run / ("resume-environment.json" if resume else "environment.json"), meta)
    print(f"INFO {cfg.name} · {device} · seed {cfg.seed} · torch {torch.__version__}", flush=True)
    state(run, "running", started=time.time(), pid=os.getpid())
    model = build(cfg, run=run, restore=resume).to(device)
    avg = deepcopy(model).eval().requires_grad_(False) if cfg.ema else None
    opt, sch = optimizer_for(cfg, model)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp == "fp16")
    runner = torch.compile(model) if cfg.compile else model
    ck = Checkpoints(run, model, avg, opt, sch, scaler)
    if resume:
        p = ck.restore()
        print(f"INFO restored epoch={p.epoch} batch={p.batch} step={p.step}", flush=True)
    elif ck.last.exists():
        raise ValueError("Existing checkpoint: use resume")
    else:
        p = ck.progress
    if p.finished:
        return state(run, "completed", "Checkpoint already complete", pid=None)
    while p.epoch < cfg.epochs:
        ds = samples(cfg, "train", p.epoch)
        generator = torch.Generator().manual_seed(cfg.seed + p.epoch * 1009)
        order = torch.randperm(len(ds), generator=generator).tolist()
        batches = math.ceil(len(ds) / cfg.batch_size)
        total = math.ceil(batches / cfg.accumulate) * cfg.epochs
        loader = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            sampler=order[p.batch * cfg.batch_size :],
            num_workers=meta["loader_workers"],
            timeout=180 if meta["loader_workers"] else 0,
            generator=generator,
            pin_memory=device.type == "cuda",
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        iterator = iter(loader)
        while p.batch < batches:
            start = time.perf_counter()
            remaining = min(cfg.accumulate, batches - p.batch)
            examples = min(remaining * cfg.batch_size, len(order) - p.batch * cfg.batch_size)
            losses = 0.0
            correct = 0
            labels = 0
            for _ in range(remaining):
                x, y = next(iterator)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type,
                    enabled=cfg.amp != "off",
                    dtype=torch.float16 if cfg.amp == "fp16" else torch.bfloat16,
                ):
                    out = logits(runner(x))
                    loss = objective(model, cfg.loss, out, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss * (len(x) / examples)).backward()
                losses += float(loss.detach()) * len(x)
                correct += int((out.detach().argmax(1) == y).sum())
                labels += y.numel()
                p.batch += 1
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip or float("inf"), error_if_nonfinite=cfg.amp != "fp16"
            )
            lr = opt.param_groups[0]["lr"]
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                update_average(avg, model, cfg.ema)
            opt.zero_grad(set_to_none=True)
            p.step += 1
            append_metric(
                run,
                Metric(
                    event="train",
                    epoch=p.epoch + 1,
                    step=p.step,
                    total_steps=total,
                    timestamp=time.time(),
                    loss=losses / examples,
                    accuracy=correct / labels,
                    lr=lr,
                    grad_norm=float(norm) if torch.isfinite(norm) else None,
                    throughput=examples / max(time.perf_counter() - start, 1e-9),
                ),
            )
            if on_step:
                on_step(run, p)
            pause = run / "pause.request"
            if pause.exists() or p.step % cfg.checkpoint_steps == 0:
                ck.save()
            if pause.exists():
                pause.unlink(missing_ok=True)
                print("INFO paused; full state saved", flush=True)
                return state(run, "paused", pid=None, epoch=p.epoch, step=p.step)
            state(run, "running", step=p.step, epoch=p.epoch)
        scores = validate(cfg, avg if avg is not None else model, device, run, p.epoch + 1)
        append_metric(
            run,
            Metric(
                event="val",
                epoch=p.epoch + 1,
                step=p.step,
                total_steps=total,
                timestamp=time.time(),
                lr=opt.param_groups[0]["lr"],
                **scores,
            ),
        )
        sch.step()
        p.epoch += 1
        p.batch = 0
        ck.rank(scores["loss"], scores["accuracy"], cfg.best_k)
        p.finished = p.epoch == cfg.epochs or bool(cfg.patience and p.stale >= cfg.patience)
        ck.save()
        if p.finished:
            break
        if (run / "pause.request").exists():
            (run / "pause.request").unlink()
            return state(run, "paused", pid=None, epoch=p.epoch, step=p.step)
    msg = "Early stopping" if p.epoch < cfg.epochs else "All epochs completed"
    print("INFO " + msg, flush=True)
    return state(run, "completed", msg, pid=None, epoch=p.epoch, step=p.step)
