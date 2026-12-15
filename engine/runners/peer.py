"""Self-contained remote bootstrap. Requires just Python stdlib before engine import."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


def unpack(path, root, rid):
    with zipfile.ZipFile(path) as z:
        info = json.loads(z.read("bundle.json"))
        if info["run"] != rid or not re.fullmatch(r"[A-Za-z0-9_-]+", info["dataset"]):
            raise ValueError("Mismatched run")
        for name in z.namelist():
            target = root / name
            if not target.resolve().is_relative_to(root) or "\\" in name or ":" in name:
                raise ValueError("Invalid input path")
            target.parent.mkdir(exist_ok=True, parents=True)
            with z.open(name) as inp, target.open("wb") as f:
                shutil.copyfileobj(inp, f, 1 << 20)
    if info["dataset"] != "digits":
        d = root / "workspace/datasets" / info["dataset"]
        (d / "root.json").write_text(json.dumps({"path": str(root / "payload")}), encoding="utf-8")


def emit(packet):
    print(json.dumps(packet, ensure_ascii=True, allow_nan=False), flush=True)


def advance(run, offsets):
    event = {}
    more = False
    for filename, key in [("train.log", "log"), ("metrics.jsonl", "metrics")]:
        file = run / filename
        if not file.exists():
            continue
        offset = offsets.get(filename, 0)
        with file.open("rb") as f:
            f.seek(offset if offset <= file.stat().st_size else 0)
            if key == "metrics":
                items = []
                for _ in range(120):
                    pos = f.tell()
                    line = f.readline()
                    if not line.endswith(b"\n"):
                        f.seek(pos)
                        break
                    items.append(json.loads(line))
                if items:
                    event[key] = items
            else:
                block = f.read(65536)
                if block:
                    event[key] = block.decode("utf-8", errors="replace")
            offsets[filename] = f.tell()
            if f.tell() < file.stat().st_size and key in event:
                more = True
    if event:
        emit(event)
    return more


def pack(run, path):
    with zipfile.ZipFile(path, "w", allowZip64=True) as z:
        for f in run.rglob("*"):
            name = f.relative_to(run).as_posix()
            if (
                f.is_file()
                and not f.is_symlink()
                and re.fullmatch(
                    r"(?:state|latest|environment|resume-environment|provider)\.json|metrics\.jsonl|ckpts/(?:best-[0-9]+\.safetensors|last\.pt|index\.json)|qualitative/[0-9]+\.json",
                    name,
                )
            ):
                z.write(f, name)


def supervise(root, rid, resume, timeout):
    control = Path.cwd()
    run = root / "workspace/runs" / rid
    env = dict(os.environ, FLORA_HOME=str(root / "workspace"), PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    start = time.monotonic()
    metrics = run / "metrics.jsonl"
    offsets = {"metrics.jsonl": metrics.stat().st_size if metrics.exists() else 0}
    command = [sys.executable, "-u", "-m", "engine", "worker", rid] + (["--resume"] if resume else [])
    status = ""
    reason = ""
    with (run / "train.log").open("wb") as log:
        p = subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while p.poll() is None:
                if (control / "pause.request").is_file():
                    (run / "pause.request").touch()
                if (control / "kill.request").is_file():
                    status, reason = "stopped", "Terminated by user"
                if time.monotonic() - start >= timeout:
                    status, reason = "failed", "Remote timeout reached"
                if status:
                    break
                if not advance(run, offsets):
                    time.sleep(0.23)
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, AttributeError):
                    p.kill()
                p.wait(timeout=8)
        while advance(run, offsets):
            pass
    path = run / "state.json"
    if not path.is_file() or status:
        path.write_text(
            json.dumps(
                dict(
                    status=status or "failed",
                    message=reason or "Peer could not start engine; inspect logs",
                    updated=time.time(),
                )
            ),
            encoding="utf-8",
        )
    pack(run, control / "result.zip")


if __name__ == "__main__":
    rid, resume, timeout = sys.argv[1:]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", rid):
        raise ValueError("Invalid run")
    with tempfile.TemporaryDirectory(prefix="flora-") as tmp:
        root = Path(tmp).resolve()
        unpack(Path("input.zip"), root, rid)
        supervise(root, rid, bool(int(resume)), int(timeout))
