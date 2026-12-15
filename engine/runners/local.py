from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from ..store import home
from .base import BaseRunner


def cli_process(arguments: list[str], log: Path):
    env = dict(os.environ, FLORA_HOME=str(home()), PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(key, "2")
    flags = (
        {"start_new_session": True}
        if os.name != "nt"
        else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    )
    with log.open("ab") as stream:
        return subprocess.Popen(
            [sys.executable, "-u", "-m", "engine", *arguments],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            **flags,
        )


class LocalRunner(BaseRunner):
    def start(self, run: Path, resume: bool = False):
        return cli_process(["worker", run.name] + (["--resume"] if resume else []), run / "train.log")

    def kill(self, run: Path, process):
        if process.poll() is not None:
            return
        try:
            if os.name == "nt":
                # Only the new process group spawned by this runner.
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False, capture_output=True
                )
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
