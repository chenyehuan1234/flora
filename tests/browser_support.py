"""Isolated loopback acceptance. No personal browser state or external URLs."""

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


def evidence(page, name):
    path = os.getenv("FLORA_EVIDENCE")
    if path:
        out = Path(path)
        out.mkdir(exist_ok=True, parents=True)
        page.evaluate("document.fonts.ready")
        page.screenshot(path=out / f"{name}.png", full_page=True, animations="disabled")


@pytest.fixture
def live(workspace):
    if not (ROOT / "frontend/dist/index.html").is_file():
        pytest.skip("Build the UI first: cd frontend && npm ci && npm run build")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (workspace.parent / "server.log").open("w+") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "backend.launch", "--port", str(port), "--workspace", str(workspace)],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(120):
                try:
                    if httpx.get(url + "/api/session", trust_env=False).is_success:
                        break
                except httpx.TransportError:
                    pass
                if server.poll() is not None:
                    log.seek(0)
                    pytest.fail(log.read())
                time.sleep(0.1)
            else:
                pytest.fail("Workstation did not start")
            yield url
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


@pytest.fixture
def page(live):
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        exe = (
            os.getenv("FLORA_CHROME")
            or (p.chromium.executable_path if Path(p.chromium.executable_path).is_file() else None)
            or shutil.which("chromium")
            or shutil.which("google-chrome")
            or p.chromium.executable_path
        )
        if not Path(exe).is_file():
            pytest.skip("Install Chromium: python -m playwright install chromium")
        browser = p.chromium.launch(executable_path=exe, headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 960}, locale="en-US")
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda err: errors.append(str(err)))
        pg.set_default_timeout(20000)
        pg.goto(live)
        pg.locator(".hero-intro").filter(has_text="Start with Digits").wait_for()
        try:
            yield pg
            assert not errors, errors
        finally:
            ctx.close()
            browser.close()
