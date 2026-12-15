"""Remote monitors are isolated processes too. Never transfer on a plan request."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from filelock import FileLock

from ..store import checked_config, read_json, state
from .base import BaseRunner
from .bundle import pack, plan, restore
from .local import cli_process


class RemoteRunner(BaseRunner):
    kind: str

    def start(self, run, resume=False):
        (run / "kill.request").unlink(missing_ok=True)
        return cli_process(
            ["remote", run.name, "--allow-remote"] + (["--resume"] if resume else []), run / "train.log"
        )

    def kill(self, run, process):
        (run / "kill.request").touch()
        # Ask the adapter to terminate the actual job, not just the local monitor.
        stop = time.monotonic() + 9
        while process.poll() is None:
            if time.monotonic() > stop:
                raise ValueError(
                    "Remote cancellation requested, not yet confirmed. Inspect logs before retrying."
                )
            time.sleep(0.08)

    def transfer(self, run, cfg, work, resume):
        raise NotImplementedError


class ModalRunner(RemoteRunner):
    kind = "modal"

    def transfer(self, run, cfg, work, resume):
        from .modal_runner import transfer

        transfer(run, cfg, work, resume)


class SSHRunner(RemoteRunner):
    kind = "ssh"

    def transfer(self, run, cfg, work, resume):
        from .ssh_runner import transfer

        transfer(run, cfg, work, resume)


def runner_for_backend(kind):
    if kind == "modal":
        return ModalRunner()
    if kind == "ssh":
        return SSHRunner()
    raise ValueError("Choose a supported compute backend")


def dispatch(run, resume=False):
    with FileLock(str(run / ".remote.lock"), timeout=0):
        state(run, "running", pid=os.getpid(), started=time.time())
        try:
            cfg = checked_config(run)
            runner = runner_for_backend(cfg.backend.kind)
            info = plan(cfg)
            print(
                f"INFO Preparing {runner.kind} · {info['files']} files + run metadata · timeout {cfg.backend.timeout}s",
                flush=True,
            )
            with tempfile.TemporaryDirectory(dir=run, prefix=".transfer-") as name:
                work = Path(name)
                pack(run, work / "input.zip", resume)
                if (run / "kill.request").exists():
                    raise InterruptedError("Transfer cancelled")
                runner.transfer(run, cfg, work, resume)
                restore(run, work / "result.zip")
            if read_json(run / "state.json")["status"] == "failed":
                raise ValueError(read_json(run / "state.json")["message"] or "Remote worker failed")
        except InterruptedError as exc:
            state(run, "stopped", str(exc), pid=None)
        except Exception as exc:
            state(run, "failed", str(exc)[:750], pid=None)
            raise
