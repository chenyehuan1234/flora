"""Loopback-only trusted local control plane. No torch imports, no permissive CORS."""

from __future__ import annotations

import hmac
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .api import base, runs, sweeps, updates, weights
from .services.hardware import Monitor
from .services.queue import Controller
from .updates.runtime import installed_version
from .ws import events


@asynccontextmanager
async def lifespan(app):
    c = Controller()
    app.state.control = c
    app.state.monitor = Monitor(c)
    app.state.update_gate = threading.Lock()
    app.state.token = secrets.token_urlsafe(32)
    try:
        yield
    finally:
        c.close()


def create_app():
    app = FastAPI(
        title="Flora Workstation",
        version=installed_version(),
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )

    @app.middleware("http")
    async def csrf(req: Request, call_next):
        origin = req.headers.get("origin")
        if origin and origin not in {"http://" + req.headers["host"], "https://" + req.headers["host"]}:
            return JSONResponse({"detail": "Local origin required"}, status_code=403)
        if req.method not in ("GET", "HEAD", "OPTIONS") and not hmac.compare_digest(
            req.headers.get("X-Flora-Token", ""), req.app.state.token
        ):
            return JSONResponse({"detail": "Session expired; reload Flora"}, status_code=403)
        response = await call_next(req)
        if req.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.exception_handler(ValueError)
    async def invalid(req, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(FileNotFoundError)
    async def missing(req, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.include_router(base.router)
    app.include_router(runs.router)
    app.include_router(weights.router)
    app.include_router(updates.router)
    app.include_router(sweeps.router)
    app.include_router(events.router)
    dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
