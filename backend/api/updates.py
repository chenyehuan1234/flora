"""Opt-in, loopback CSRF-protected check/install flow. Browsers never fetch releases."""

from __future__ import annotations

import sys
import threading

from fastapi import APIRouter, Request
from pydantic import Field

from engine.config import Contract

from ..updates.remote import Releases, connection
from ..updates.runtime import installed_version
from ..updates.staging import stage
from ..updates.trust import REPOSITORY

router = APIRouter(prefix="/api/system/update")


class UpdateStatus(Contract):
    current: str
    available: str | None = None
    supported: bool
    repository: str
    last_error: str | None = None


class UpdateApproval(Contract):
    version: str = Field(max_length=24)


def is_windows():
    return sys.platform == "win32"


def capability(request):
    return getattr(request.app.state, "update_launcher", None)


def status_for(request, *, available=None):
    options = capability(request)
    root = options[0] if options else None
    failure = None
    if root:
        p = root / ".flora-updates" / "last-error.txt"
        if p.is_file() and p.resolve() == p.absolute() and p.stat().st_size <= 300:
            failure = p.read_text(encoding="utf-8", errors="replace")
    return UpdateStatus(
        current=installed_version(),
        available=available,
        repository=REPOSITORY,
        supported=is_windows() and options is not None,
        last_error=failure,
    )


@router.get("")
def status(request: Request) -> UpdateStatus:
    return status_for(request)


@router.post("/check")
def check(request: Request) -> UpdateStatus:
    st = status_for(request)
    with connection() as client:
        found = Releases(client).resolve(st.current)
    st.available = found[0].version if found else None
    return st


@router.post("/install")
def install(request: Request, approval: UpdateApproval) -> UpdateStatus:
    st = status_for(request)
    if not st.supported:
        raise ValueError("Start Flora with the Windows launcher to install updates.")
    state = request.app.state
    root, schedule = capability(request)
    gate = getattr(state, "update_gate", threading.Lock())
    if not gate.acquire(blocking=False):
        raise ValueError("A Flora update is already being prepared.")
    try:
        with connection() as client:
            r = Releases(client)
            choice = r.resolve(st.current)
            if not choice or approval.version != choice[0].version:
                raise ValueError("The release changed. Check for updates again.")
            with state.control.lock:
                if not state.control.can_update():
                    raise ValueError("Wait for Flora jobs to finish before installing an update.")
            staged = stage(root, r, *choice)
            with state.control.lock:
                if not state.control.can_update():
                    raise ValueError("Wait for Flora jobs to finish before installing an update.")
                state.control.updating = True
                schedule(staged)
                st.available = choice[0].version
                return st
    finally:
        gate.release()
