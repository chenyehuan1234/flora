"""Exports are published only after a load from disk and a fresh numerical check."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from safetensors.torch import load_file, save_file
from torch import nn

from ..core.runtime import sync
from ..datasets.pipeline import samples
from ..models.adapt import merged
from ..models.factory import logits
from ..results import Benchmark, BenchRow, ExportResult
from ..store import atomic, digest, write_json
from .assets import stamp


class Inference(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return logits(self.model(x))


def _onnx(module, path, x):
    import onnx
    import onnxruntime as ort

    # The legacy tracer supports PyTorch 2.6+, including machines without onnxscript.
    torch.onnx.export(
        module,
        (x,),
        str(path),
        dynamo=False,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        external_data=False,
    )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    return lambda a: torch.from_numpy(session.run(["logits"], {"input": a.numpy()})[0])


def _save_and_read(ctx, fmt, path, x):
    if fmt == "safetensors":
        weights = {k: v.detach().cpu().contiguous().clone() for k, v in ctx.model.state_dict().items()}
        meta = {"snapshot": digest(ctx.run / "snapshot.json"), "run": ctx.run.name}
        save_file(weights, str(path), metadata=meta)
        del weights
        ctx.model.load_state_dict(load_file(str(path)), strict=True)
        return Inference(ctx.model).eval()
    module = Inference(merged(ctx.model)).eval()
    if fmt == "torchscript":
        torch.jit.trace(module, x).save(str(path))
        return torch.jit.load(str(path), map_location="cpu").eval()
    return _onnx(module, path, x)


@torch.no_grad()
def export(ctx, fmt, progress):
    suffix = {"safetensors": "safetensors", "torchscript": "ts", "onnx": "onnx"}[fmt]
    folder = ctx.run / "exports"
    if folder.is_symlink():
        raise ValueError("Refusing a redirected exports folder")
    folder.mkdir(exist_ok=True)
    stem = Path(ctx.name).stem.removeprefix("export-")
    name = f"export-{stem}.{suffix}"
    path = folder / name
    origin = stamp(ctx.run, ctx.name)
    progress(0.17, "Building native CPU references")
    data = samples(ctx.cfg, "test", training=False)
    x = data[0][0].cpu().unsqueeze(0)
    inputs = [x, torch.cat([x, data[1 % len(data)][0].cpu().unsqueeze(0)])]
    model = Inference(ctx.model.cpu()).eval()
    refs = [model(a).detach().clone() for a in inputs]
    progress(0.35, "Writing " + fmt)
    with FileLock(str(path) + ".lock", timeout=15):
        with atomic(path) as tmp:
            portable = _save_and_read(ctx, fmt, tmp, x)
            progress(0.8, "Reloading and comparing batched outputs")
            errors = []
            for a, ref in zip(inputs, refs):
                test = portable(a)
                if test.shape != ref.shape or not (
                    torch.isfinite(ref).all() and torch.isfinite(test).all()
                ):
                    raise ValueError(
                        "Nonfinite values or changed output shape; export was not published"
                    )
                errors.append((test.double() - ref.double()).abs().max().item())
                if not torch.allclose(ref.double(), test.double(), atol=1e-5, rtol=1e-4):
                    raise ValueError(
                        f"Parity failed (max diff {errors[-1]:.6g}); export was not published"
                    )
            del portable
            result = ExportResult(
                filename=name,
                source=ctx.name,
                format=fmt,
                sha256=digest(tmp),
                bytes=tmp.stat().st_size,
                max_diff=max(errors),
                verified=True,
                checked_batches=[1, 2],
                note="CPU logits on two batches · atol 1e-5 · rtol 1e-4. "
                + (
                    "Weights only; load with the saved architecture."
                    if fmt == "safetensors"
                    else "Trace uses the run’s input shape and preprocessing; only batch size is dynamic."
                ),
            )
        write_json(folder / (name + ".json"), {"origin": origin, **result.model_dump()})
    return result


@torch.inference_mode()
def benchmark(ctx, batches, iterations, progress):
    sample = samples(ctx.cfg, "test", training=False)[0][0].unsqueeze(0)
    batches = list(dict.fromkeys(batches))
    if max(batches) > 4096 or sample.numel() * sample.element_size() * max(batches) > 1 << 30:
        raise ValueError("Use batches ≤4096 and at most 1 GiB of input per batch")
    device = ctx.device
    rows = []
    warmup = 3
    for i, batch in enumerate(batches):
        progress(0.15 + 0.8 * i / len(batches), f"Timing batch {batch} on {device}")
        x = sample.to(device).expand(batch, *sample.shape[1:]).contiguous()
        for _ in range(warmup):
            ctx.model(x)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ns = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            ctx.model(x)
            sync(device)
            ns.append(time.perf_counter_ns() - start)
        ms = np.array(ns) / 1e6
        rows.append(
            BenchRow(
                batch=batch,
                median_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms, 95)),
                samples_s=batch * 1000 / float(ms.mean()),
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            )
        )
        del x
    return Benchmark(
        device=str(device),
        warmup=warmup,
        iterations=iterations,
        rows=rows,
        note="Native PyTorch · synchronized forward on repeated model-ready input. Excludes I/O and preprocessing.",
    )
