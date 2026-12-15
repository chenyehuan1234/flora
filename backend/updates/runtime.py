"""Stable launcher: activate only after a new loopback child reports a healthy boot."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

from .remote import UpdateError, fail, version
from .staging import folder, verify_installed
from .trust import WORKSPACE_SCHEMA

ROOT = Path(__file__).resolve().parents[2]


def installed_version(root=ROOT):
    v = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    version(v)
    return v


def write_pointer(root, install):
    base = folder(root)
    fd, raw = tempfile.mkstemp(dir=base, prefix="pointer-")
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"install": install.name}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, base / "active.json")
    finally:
        tmp.unlink(missing_ok=True)


def active(root, *, verifier=verify_installed):
    pointer = folder(root) / "active.json"
    if not pointer.exists():
        return None
    if pointer.resolve() != pointer.absolute() or not pointer.is_file() or pointer.stat().st_size > 512:
        raise fail("The update location is not safe.")
    try:
        candidate = json.loads(pointer.read_bytes())["install"]
    except (ValueError, KeyError, TypeError) as exc:
        raise fail("The update location is not safe.") from exc
    if not isinstance(candidate, str) or not candidate.isascii() or Path(candidate).name != candidate:
        raise fail("The update location is not safe.")
    dest = verifier(pointer.parent / candidate)
    if version(installed_version(dest)) < version(installed_version(root)):
        raise fail("Older versions cannot be installed.")
    return dest


def arguments(port, workspace, *, open_browser=False):
    return [
        sys.executable,
        "-m",
        "backend.launch",
        "--port",
        str(port),
        "--workspace",
        str(workspace),
        *(["--open"] if open_browser else []),
    ]


def child_environment(root):
    env = dict(os.environ, FLORA_INSTALL_ROOT=str(root), PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    env.pop("FLORA_UPDATE_READY_FILE", None)
    return env


def launch_active(root, dest, port, workspace, open_browser=False):
    return subprocess.call(
        arguments(port, workspace, open_browser=open_browser),
        cwd=dest,
        env=child_environment(root),
    )


def probe(dest, root):
    try:
        subprocess.run(
            [sys.executable, "-m", "backend.updates.probe"],
            cwd=dest,
            env=child_environment(root),
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=25,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise fail("The new version could not start. Flora kept the previous version.") from exc


def check_workspace(workspace):
    db = workspace / "db.sqlite"
    if db.is_file():
        try:
            with sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True) as c:
                expected = c.execute("PRAGMA user_version").fetchone()[0]
            if expected != WORKSPACE_SCHEMA:
                raise ValueError("Unsupported workspace schema")
        except (sqlite3.Error, ValueError) as exc:
            raise fail("The update does not support this workspace format.") from exc


def apply(root, install, port, workspace, *, verifier=verify_installed, preflight=probe, seconds=35):
    # The old server has returned and released its workspace lock before this runs.
    dest = verifier(install)
    check_workspace(workspace)
    preflight(dest, root)
    base = folder(root)
    with tempfile.TemporaryDirectory(dir=base, prefix="boot-") as temp:
        ready = Path(temp) / "ready"
        env = child_environment(root) | {"FLORA_UPDATE_READY_FILE": str(ready)}
        p = subprocess.Popen(arguments(port, workspace), cwd=dest, env=env)
        try:
            until = time.monotonic() + seconds
            while time.monotonic() < until:
                if p.poll() is not None:
                    break
                if ready.is_file() and ready.read_text(encoding="utf-8") == str(p.pid):
                    write_pointer(root, install)
                    return p.wait()
                time.sleep(0.15)
        except (OSError, KeyboardInterrupt):
            if p.poll() is None:
                terminate(p)
            raise
        else:
            if p.poll() is None:
                terminate(p)
        raise fail("The new version could not start. Flora kept the previous version.")


def terminate(p):
    p.terminate()
    try:
        p.wait(timeout=8)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=5)


def last_failure(root, message: str):
    try:
        (folder(root) / "last-error.txt").write_text(message, encoding="utf-8")
    except OSError:
        pass


def initial_app(root, *, windows):
    if not windows:
        return None
    try:
        return active(root)
    except (OSError, UpdateError, KeyError, ValueError):
        msg = "The active update could not be verified. Flora started the original version."
        last_failure(root, msg)
        print(msg, file=sys.stderr)
        return None
