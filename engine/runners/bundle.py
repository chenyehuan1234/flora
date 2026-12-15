"""Explicit allowlists for outgoing and returning training artifacts."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from ..config import Metric, ProcessState
from ..datasets.records import safe_file
from ..datasets.registry import read_entry
from ..results import RemotePlan
from ..source import paths
from ..store import atomic, checked_config, data_dir, read_json, state, write_json

# GPU-only reference rates. User input always overrides this snapshot.
# Source: https://modal.com/pricing (2026-12-14); pricing can change.
RATES = {"T4": 0.000150, "L4": 0.000206, "A10G": 0.000275, "A100": 0.000608, "H100": 0.001192}
SKU = {"T4": "T4", "L4": "L4", "A10G": "A10", "A100": "A100-40GB", "H100": "H100"}
OUTPUT = r"(?:state|latest|environment|resume-environment|provider)\.json|metrics\.jsonl|ckpts/(?:best-[0-9]+\.safetensors|last\.pt|index\.json)|qualitative/[0-9]+\.json"


def inputs(entry):
    yield from paths()
    root = data_dir(entry.id)
    prefix = f"workspace/datasets/{entry.id}/"
    for name in ("manifest.json", "split.json", "digits.npz" if entry.id == "digits" else "index.json"):
        yield safe_file(root, name), prefix + name
    if entry.id != "digits":
        source = Path(read_json(root / "root.json")["path"]).resolve()
        for name in read_json(root / "index.json")["files"]:
            if "\\" in name or ":" in name:
                raise ValueError("A dataset filename is not portable")
            yield safe_file(source, name), "payload/" + name


def plan(cfg):
    entry = read_entry(cfg.dataset)
    b = cfg.backend
    total = count = 0
    for path, _ in inputs(entry):
        count += 1
        total += path.stat().st_size
    rate = b.hourly_rate
    modal = b.kind == "modal"
    if modal and rate is None:
        rate = RATES[b.gpu] * 3600
    return RemotePlan(
        backend=b.kind,
        destination="Modal ephemeral volume" if modal else (b.ssh_host or "Local"),
        memory_gpu=SKU[b.gpu] if modal else b.device,
        duration_s=b.timeout,
        hourly_usd=rate,
        estimate_usd=round(rate * b.timeout / 3600, 6) if rate is not None else None,
        files=count,
        bytes=total,
        scope=f"Flora engine, all indexed files for {entry.name} ({entry.version[:12]}), source paths and labels, model, hook and run configuration. Resume also transfers checkpoints and metric history.",
        notice="Size excludes per-run metadata and resume state. Estimate is GPU or supplied hourly rate × timeout, not a spending cap. Other charges and provider rates can vary.",
        pricing_source="https://modal.com/pricing" if modal else None,
    ).model_dump(mode="json")


def pack(run, dest, resume):
    cfg = checked_config(run)
    entry = read_entry(cfg.dataset)
    names = ["model.py", "dataset.json", "snapshot.json", "config.yaml", "split.json"]
    if cfg.augment.hook:
        names.append("dataset_hook.py")
    if resume:
        if not (run / "ckpts/last.pt").is_file():
            raise ValueError("Resume requires last.pt")
        names += ["ckpts/last.pt", "ckpts/index.json", "metrics.jsonl", "latest.json", "provider.json"]
        names += [
            p.relative_to(run).as_posix()
            for p in (run / "ckpts").glob("best-*.safetensors")
            if re.fullmatch(r"best-[0-9]+\.safetensors", p.name)
        ]
    with atomic(dest) as tmp, zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for path, name in inputs(entry):
            if path.is_symlink():
                raise ValueError("Refusing a linked file")
            z.write(path, name)
        for name in names:
            p = run / name
            if p.is_file():
                z.write(safe_file(run, p), f"workspace/runs/{run.name}/{name}")
        z.writestr("bundle.json", json.dumps({"run": run.name, "dataset": entry.id}))


def restore(run, archive):
    """Validate every remote path before replacing any local file. State is committed last."""
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=run) as tmp:
        names = z.namelist()
        if (
            "state.json" not in names
            or len(names) != len(set(names))
            or any(not re.fullmatch(OUTPUT, n) for n in names)
        ):
            raise ValueError("Unexpected files in result archive")
        free = shutil.disk_usage(run).free
        if sum(i.file_size for i in z.infolist()) > free * 0.92:
            raise OSError("Insufficient space to retrieve results")
        for name in names:
            out = Path(tmp) / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as inp, out.open("wb") as f:
                shutil.copyfileobj(inp, f, 1 << 20)
        final = ProcessState.model_validate(read_json(Path(tmp) / "state.json"))
        if final.status not in {"failed", "completed", "paused", "stopped"}:
            raise ValueError("Invalid remote terminal state")
        if final.status in {"completed", "paused"} and "ckpts/last.pt" not in names:
            raise ValueError("Remote run did not return the required checkpoint")
        if "metrics.jsonl" in names:
            with (Path(tmp) / "metrics.jsonl").open("rb") as f:
                for line in f:
                    Metric.model_validate_json(line)
        for name in names:
            if name == "state.json":
                continue
            dest = run / name
            if dest.parent.is_symlink() or dest.is_symlink():
                raise ValueError("Linked artifact refused")
            dest.parent.mkdir(exist_ok=True)
            os.replace(Path(tmp) / name, dest)
        if "ckpts/index.json" in names:
            for p in (run / "ckpts").glob("best-*.safetensors"):
                if re.fullmatch(r"best-[0-9]+\.safetensors", p.name) and f"ckpts/{p.name}" not in names:
                    p.unlink()
        state(run, final.status, final.message, pid=None, step=final.step, epoch=final.epoch)


def consume(run, packet):
    """Append durable rows before the local WebSocket reader sees them."""
    if text := packet.get("log"):
        print(str(text), end="", flush=True)
    if rows := packet.get("metrics"):
        with (run / "metrics.jsonl").open("ab") as f:
            for row in rows:
                m = Metric.model_validate(row)
                f.write(m.model_dump_json().encode() + b"\n")
        write_json(run / "latest.json", m.model_dump())
        state(run, "running", step=m.step, epoch=m.epoch, pid=os.getpid())
