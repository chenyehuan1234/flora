"""Serializable worker functions. Workers always receive files, never shell commands."""

from __future__ import annotations

import os
import traceback
from typing import Literal

from pydantic import Field

from .config import Contract, Dimension, Identifier, RunConfig, Source, WeightName
from .store import home, read_json, safe_child, state, write_json


class Task(Contract):
    kind: Literal[
        "init",
        "preflight",
        "preview",
        "embedding",
        "import",
        "catalog",
        "predict",
        "evaluate",
        "export",
        "benchmark",
        "remote-plan",
    ]
    config: RunConfig | None = None
    source: Source | None = None
    run: Identifier | None = None
    weight: WeightName = "last.pt"
    sample: int | None = Field(None, ge=0)
    partition: Literal["all", "train", "val", "test"] = "all"
    offset: int = Field(0, ge=0)
    limit: int = Field(8, ge=1, le=32)
    provider: Literal["native", "torchvision", "timm", "transformers"] = "native"
    projection: Literal["pca", "tsne"] = "pca"
    query: str = Field("", max_length=128)
    kind_input: Literal["sample", "image", "text", "tensor"] = "sample"
    value: str = Field("", max_length=16_000_000)
    format: Literal["torchscript", "onnx", "safetensors"] = "safetensors"
    batches: list[Dimension] = Field(default_factory=lambda: [1, 8, 32], min_length=1, max_length=12)
    iterations: int = Field(10, ge=2, le=1000)


def execute(task: Task, progress=lambda *_: None):
    if task.kind == "init":
        from .datasets.registry import ensure_digits

        return ensure_digits().model_dump(mode="json")
    if task.kind == "preflight":
        from .core.dryrun import inspect_model

        return inspect_model(task.config or RunConfig())
    if task.kind == "embedding":
        from .datasets.projection import projection

        return projection((task.config or RunConfig()).dataset, task.projection, progress)
    if task.kind == "preview":
        from .datasets.inspector import preview

        return preview(task.config or RunConfig(), task.offset, task.limit, task.partition)
    if task.kind == "import":
        from .datasets.acquire import acquire

        if task.source is None:
            raise ValueError("Source required")
        return acquire(task.source, progress).model_dump(mode="json")
    if task.kind == "catalog":
        from .models.providers import catalog

        return catalog(task.provider, task.query)
    if task.kind == "remote-plan":
        from .runners.bundle import plan

        if task.config is None:
            raise ValueError("Run configuration required")
        return plan(task.config)
    from .export.playground import perform

    if not task.run:
        raise ValueError("Select a run")
    return perform(task, progress)


def job_dir(key):
    return safe_child(home() / "jobs", key)


def handle(key):
    path = job_dir(key)
    state(path, "running", pid=os.getpid())

    def progress(fraction, detail):
        write_json(path / "progress.json", {"fraction": min(1.0, max(0.0, fraction)), "detail": detail})

    try:
        task = Task.model_validate(read_json(path / "request.json"))
        write_json(path / "result.json", execute(task, progress))
        progress(1, "Finished")
        state(path, "completed", pid=None)
    except Exception as e:
        snippet = traceback.format_exc()
        print(snippet, flush=True)
        write_json(
            path / "error.json",
            {"type": type(e).__name__, "message": str(e)[:2000], "traceback": snippet[-6000:]},
        )
        state(path, "failed", str(e)[:1000], pid=None)
        raise
