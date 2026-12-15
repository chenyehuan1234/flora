"""The full engine can run without installing FastAPI or visiting the web console."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from .config import RunConfig, Source
from .jobs import Task, execute
from .store import read_config, read_json, run_dir, snapshot


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.log.write(s)
        self.log.flush()
        return self.stream.write(s)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def parser():
    p = argparse.ArgumentParser(prog="flora", description="Flora • local-first deep learning workbench")
    p.add_argument("--workspace", type=Path, help="defaults to FLORA_HOME or ./workspace")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("init", help="Index built-in offline Digits")
    s.add_parser("example", help="Print starter YAML to standard output")
    for cmd in ("train", "dry-run", "preview", "remote-plan"):
        a = s.add_parser(cmd)
        a.add_argument("--config", type=Path)
        if cmd == "train":
            a.add_argument("--allow-remote", action="store_true")
    a = s.add_parser("import", help="Ingest Source YAML")
    a.add_argument("source", type=Path)
    a = s.add_parser("catalog")
    a.add_argument("provider")
    a.add_argument("--query", default="")
    for cmd in ("resume", "pause", "worker", "status", "evaluate", "predict", "export", "benchmark"):
        a = s.add_parser(cmd)
        a.add_argument("run")
        if cmd == "worker":
            a.add_argument("--resume", action="store_true")
        if cmd == "resume":
            a.add_argument("--allow-remote", action="store_true")
        if cmd in ("predict", "evaluate", "export", "benchmark"):
            a.add_argument("--weight", default="last.pt")
        if cmd == "predict":
            g = a.add_mutually_exclusive_group()
            g.add_argument("--sample", type=int)
            g.add_argument("--image", type=Path)
            g.add_argument("--text")
            g.add_argument("--tensor", help="JSON array")
        if cmd == "export":
            a.add_argument("--format", choices=["torchscript", "onnx", "safetensors"], required=True)
        if cmd == "benchmark":
            a.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    s.add_parser("job").add_argument("id")
    a = s.add_parser("remote", help="Remote monitor used by the controller")
    a.add_argument("--allow-remote", action="store_true", required=True)
    a.add_argument("run")
    a.add_argument("--resume", action="store_true")
    return p


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    a = parser().parse_args()
    if a.workspace:
        os.environ["FLORA_HOME"] = str(a.workspace.resolve())
    if a.cmd == "example":
        print(yaml.safe_dump(RunConfig().model_dump(mode="json"), sort_keys=False), end="")
        return 0
    if a.cmd == "job":
        from .jobs import handle

        handle(a.id)
        return 0
    if a.cmd == "remote":
        from .runners.remote import dispatch

        dispatch(run_dir(a.run), a.resume)
        return 0
    if a.cmd == "worker":
        from .core.trainer import train

        train(run_dir(a.run), a.resume)
        return 0
    if a.cmd in ("status", "pause"):
        run = run_dir(a.run)
        if not run.exists():
            raise ValueError("Unknown run")
        if a.cmd == "pause":
            if read_json(run / "state.json")["status"] not in ("running", "queued", "pausing"):
                raise ValueError("Run is not active")
            (run / "pause.request").touch()
        emit(read_json(run / "state.json"))
        return 0
    if a.cmd in ("train", "resume"):
        if a.cmd == "train":
            cfg = read_config(a.config) if a.config else RunConfig()
        else:
            run = run_dir(a.run)
            cfg = read_config(run / "config.yaml")
        if cfg.backend.kind != "local" and not a.allow_remote:
            raise ValueError("Review transfer/cost with remote-plan and explicitly pass --allow-remote.")
        if a.cmd == "train":
            run = snapshot(cfg)
        elif not (run / "ckpts/last.pt").is_file():
            raise ValueError("No last.pt checkpoint")
        print(f"Run: {run.name}", flush=True)
        if cfg.backend.kind == "local":
            from .core.trainer import train

            with (run / "train.log").open("a", encoding="utf-8") as f:
                stdout = sys.stdout
                try:
                    sys.stdout = Tee(stdout, f)
                    train(run, resume=a.cmd == "resume")
                finally:
                    sys.stdout = stdout
        else:
            from .runners.remote import dispatch

            dispatch(run, a.cmd == "resume")
        return 0
    if a.cmd == "import":
        source = Source.model_validate(yaml.safe_load(a.source.read_text(encoding="utf-8")))
        t = Task(kind=a.cmd, source=source)
    elif a.cmd in ("preview", "dry-run", "remote-plan"):
        t = Task(
            kind="preflight" if a.cmd == "dry-run" else a.cmd,
            config=read_config(a.config) if a.config else RunConfig(),
        )
    elif a.cmd == "catalog":
        t = Task(kind="catalog", provider=a.provider, query=a.query)
    elif a.cmd == "init":
        t = Task(kind="init")
    else:
        t = Task(kind=a.cmd, run=a.run, weight=a.weight)
        if a.cmd == "export":
            t.format = a.format
        if a.cmd == "benchmark":
            t = Task(kind=a.cmd, run=a.run, weight=a.weight, batches=a.batches)
        if a.cmd == "predict":
            if a.image:
                import base64

                t.kind_input = "image"
                t.value = base64.b64encode(a.image.read_bytes()).decode("ascii")
            elif a.text is not None:
                t.kind_input = "text"
                t.value = a.text
            elif a.tensor:
                t.kind_input = "tensor"
                t.value = a.tensor
            else:
                t.sample = a.sample
    emit(execute(t, lambda f, msg: print(f"{f:.0%} {msg}", file=sys.stderr)))
    return 0
