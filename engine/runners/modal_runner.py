"""One ephemeral app, private volume and two bounded control streams per launch."""

from __future__ import annotations

import json
import queue
import sys
import time
from importlib.metadata import version
from pathlib import Path

from . import peer
from .bundle import SKU, consume

MOUNT = "/flora-transfer"


def sdk():
    import modal

    return modal


def runtime(modal, cfg):
    packages = [
        "torch",
        "torchvision",
        "numpy",
        "pillow",
        "scikit-learn",
        "safetensors",
        "PyYAML",
        "pydantic",
        "filelock",
    ]
    if cfg.dataset != "digits":
        packages.append("pyarrow")
    if cfg.model.provider == "timm" or cfg.model.provider == "custom":
        packages.append("timm")
    if cfg.model.provider in ("transformers", "custom") or cfg.augment.tokenizer != "byte":
        packages.append("transformers")
    pins = [name + "==" + version(name).split("+")[0] for name in packages]
    return modal.Image.debian_slim(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}"
    ).pip_install(*pins)


def define(app, image, volume, events, commands, b):
    mount = MOUNT

    @app.function(
        image=image,
        serialized=True,
        volumes={mount: volume},
        gpu=SKU[b.gpu],
        timeout=b.timeout,
        max_containers=1,
        scaledown_window=10,
        retries=0,
    )
    def train(rid, resume, timeout):
        import queue
        import shutil
        import subprocess
        import sys
        import tempfile
        import threading
        from pathlib import Path

        with tempfile.TemporaryDirectory(prefix="flora-control-") as scratch:
            folder = Path(scratch)
            (folder / "input.zip").symlink_to(Path(mount) / "input.zip")
            done = threading.Event()

            def listen():
                while not done.is_set():
                    try:
                        cmd = commands.get(timeout=1)
                    except queue.Empty:
                        continue
                    if cmd in ("pause", "kill"):
                        (folder / (cmd + ".request")).touch()

            listener = threading.Thread(target=listen, daemon=True)
            listener.start()
            try:
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(mount) / "peer.py"),
                    rid,
                    str(int(resume)),
                    str(max(1, timeout - min(30, timeout // 5))),
                ]
                with subprocess.Popen(
                    cmd, cwd=folder, stdout=subprocess.PIPE, text=True, encoding="utf-8"
                ) as p:
                    for line in p.stdout:
                        events.put(line, timeout=30)
                    if p.wait():
                        raise RuntimeError("Remote bootstrap failed; inspect the app logs")
                shutil.copyfile(folder / "result.zip", Path(mount) / "result.zip")
                volume.commit()
                events.put("done", timeout=30)
                return "ready"
            finally:
                done.set()
                listener.join(3)

    return train


def collect(run, call, events, commands, timeout):
    signalled = False
    start = time.monotonic()
    while True:
        if (run / "kill.request").exists():
            call.cancel(terminate_containers=True)
            raise InterruptedError("Modal cancellation submitted")
        if (run / "pause.request").exists() and not signalled:
            commands.put("pause", timeout=5)
            signalled = True
        if time.monotonic() - start > timeout + 180:
            call.cancel(terminate_containers=True)
            raise TimeoutError("Remote worker exceeded the monitor deadline")
        try:
            item = events.get(timeout=1)
        except queue.Empty:
            try:
                if call.get(timeout=0) == "ready":
                    break
            except TimeoutError:
                continue
        else:
            if item == "done":
                if call.get(timeout=60) != "ready":
                    raise ValueError("Modal did not report a complete return bundle")
                break
            consume(run, json.loads(item))


def transfer(run, cfg, work, resume):
    modal = sdk()
    app = modal.App("flora-" + run.name)
    print("INFO Uploading selected input to an ephemeral Modal Volume", flush=True)
    with (
        modal.Volume.ephemeral() as volume,
        modal.Queue.ephemeral() as events,
        modal.Queue.ephemeral() as commands,
    ):
        with volume.batch_upload(force=True) as files:
            files.put_file(str(work / "input.zip"), "/input.zip")
            files.put_file(str(Path(peer.__file__)), "/peer.py")
        if (run / "kill.request").exists():
            raise InterruptedError("Cancelled before cloud launch")
        fn = define(app, runtime(modal, cfg), volume, events, commands, cfg.backend)
        with app.run():
            if (run / "kill.request").exists():
                raise InterruptedError("Cancelled before cloud launch")
            call = fn.spawn(run.name, resume, cfg.backend.timeout)
            collect(run, call, events, commands, cfg.backend.timeout)
            with (work / "result.zip").open("wb") as out:
                for chunk in volume.read_file("/result.zip"):
                    out.write(chunk)
