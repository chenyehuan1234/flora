from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..config import Metric
from ..store import atomic, digest, write_json
from .runtime import get_rng, put_rng


@dataclass
class Progress:
    epoch: int = 0
    step: int = 0
    batch: int = 0
    stale: int = 0
    best: list[dict] = field(default_factory=list)
    finished: bool = False


def append_metric(run: Path, m: Metric):
    # One line per append; each read is valid as soon as the worker publishes state.
    with (run / "metrics.jsonl").open("ab") as f:
        f.write(m.model_dump_json().encode() + b"\n")
    write_json(run / "latest.json", m.model_dump())
    print(
        f"[{m.event}] Epoch {m.epoch} · Step {m.step}/{m.total_steps} · loss {m.loss:.5f} · acc {m.accuracy:.2%}",
        flush=True,
    )


class Checkpoints:
    def __init__(self, run, model, average, optimizer, scheduler, scaler):
        self.run = run
        self.root = run / "ckpts"
        self.last = self.root / "last.pt"
        self.metrics = run / "metrics.jsonl"
        self.objects = {
            "model": model,
            "ema": average,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "grad_scaler": scaler,
        }
        self.progress = Progress()
        self.fingerprint = digest(run / "snapshot.json")

    def save(self):
        obj = {k: v.state_dict() if v is not None else None for k, v in self.objects.items()}
        obj.update(
            progress=asdict(self.progress),
            rng=get_rng(),
            snapshot=self.fingerprint,
            epoch=self.progress.epoch,
            step=self.progress.step,
            metrics_bytes=self.metrics.stat().st_size if self.metrics.exists() else 0,
        )
        with atomic(self.last) as tmp:
            torch.save(obj, tmp)
        write_json(
            self.root / "index.json",
            {
                "last": {
                    "file": "last.pt",
                    "epoch": self.progress.epoch,
                    "step": self.progress.step,
                    "updated": time.time(),
                },
                "best": self.progress.best,
            },
        )
        # Prune only after the new last checkpoint and index are durable.
        keep = {a["file"] for a in self.progress.best}
        for p in self.root.glob("best-*.safetensors"):
            if p.name not in keep:
                p.unlink()

    def restore(self):
        obj = torch.load(self.last, map_location="cpu", weights_only=True)
        if obj["snapshot"] != self.fingerprint:
            raise ValueError("Checkpoint provenance mismatch")
        for k, v in self.objects.items():
            if v is not None:
                v.load_state_dict(obj[k])
        self.progress = Progress(**obj["progress"])
        n = obj["metrics_bytes"]
        if n and (not self.metrics.exists() or self.metrics.stat().st_size < n):
            raise ValueError("Metrics file incomplete for this checkpoint")
        if self.metrics.exists():
            with self.metrics.open("r+b") as f:
                f.truncate(n)
            if n:
                with self.metrics.open("rb") as f:
                    f.seek(max(0, n - 65536))
                    write_json(self.run / "latest.json", json.loads(f.read().splitlines()[-1]))
        put_rng(obj["rng"])
        return self.progress

    def rank(self, score, accuracy, k):
        p = self.progress
        prev = p.best[0]["loss"] if p.best else float("inf")
        p.stale = 0 if score < prev else p.stale + 1
        if len(p.best) >= k and score >= p.best[-1]["loss"]:
            return
        model = self.objects["ema"] if self.objects["ema"] is not None else self.objects["model"]
        name = f"best-{p.epoch:04d}.safetensors"
        weights = {n: w.detach().cpu().clone().contiguous() for n, w in model.state_dict().items()}
        with atomic(self.root / name) as tmp:
            save_file(
                weights,
                str(tmp),
                metadata={
                    "run": self.run.name,
                    "snapshot": self.fingerprint,
                    "epoch": str(p.epoch),
                    "val_loss": str(score),
                },
            )
        p.best.append(
            {"file": name, "loss": score, "accuracy": accuracy, "epoch": p.epoch, "step": p.step}
        )
        p.best.sort(key=lambda b: b["loss"])
        p.best = p.best[:k]
