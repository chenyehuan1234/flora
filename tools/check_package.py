"""Verify an extracted release. Optionally exercise its local launcher on synthetic data."""

import argparse
import hashlib
import os
import shutil
import socket
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path


def verify(root):
    manifest = (root / "SHA256SUMS.txt").read_text(encoding="utf-8")
    n = 0
    for line in manifest.splitlines():
        sha, name = line.split("  ", 1)
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid member: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch: {name}")
        n += 1
    print(n, "checksums match", (root / "REVISION.txt").read_text().strip())


def exercise(page):
    page.goto("http://127.0.0.1:8765/")
    page.locator(".hero-intro").filter(has_text="Start with Digits").wait_for(timeout=60000)
    page.get_by_role("link", name="New run", exact=True).click()
    page.get_by_label("Epochs", exact=True).fill("1")
    page.get_by_role("button", name="Start run", exact=True).click()
    page.get_by_text("completed", exact=True).wait_for(timeout=90000)
    page.locator(".uplot canvas").first.wait_for()
    page.get_by_label("Inspect run", exact=True).click()
    with page.expect_download() as info:
        page.get_by_role("link", name="engine-source.zip", exact=True).click()
    with zipfile.ZipFile(info.value.path()) as code:
        assert "engine/core/trainer.py" in code.namelist() and code.testzip() is None
    page.get_by_label("Close", exact=True).click()
    page.get_by_role("link", name="Open weights", exact=True).click()
    page.get_by_role("button", name="Run prediction", exact=True).click()
    page.get_by_alt_text("Grad-CAM", exact=True).wait_for(timeout=60000)
    print("PASS launcher → Digits → train → chart → source download → inference / Grad-CAM")


def smoke(root):
    import httpx
    from playwright.sync_api import sync_playwright

    if os.name != "posix":
        raise SystemExit("This launcher smoke test exercises Flora.sh on POSIX only")
    if not (root / ".venv/.flora-ready").is_file():
        raise SystemExit("Run python install_flora.py first")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8765))
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "launch.log"
        env = dict(
            os.environ,
            FLORA_HOME=str(Path(tmp) / "workspace"),
            BROWSER=shutil.which("true") or "/bin/true",
        )
        with log.open("wb") as stream:
            proc = subprocess.Popen(
                ["sh", "Flora.sh"],
                cwd=root,
                stdin=subprocess.DEVNULL,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                for _ in range(120):
                    if proc.poll() is not None:
                        raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-1200:])
                    try:
                        if httpx.get("http://127.0.0.1:8765/api/session", trust_env=False).is_success:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.15)
                else:
                    raise RuntimeError("Local launcher did not start")
                with sync_playwright() as browser:
                    chrome = browser.chromium.launch(
                        executable_path=os.getenv("FLORA_CHROME") or None, headless=True
                    )
                    try:
                        page = chrome.new_page()
                        page.set_default_timeout(25000)
                        exercise(page)
                    finally:
                        chrome.close()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    p.add_argument(
        "--smoke", action="store_true", help="Also run the installed POSIX launcher and a browser test"
    )
    args = p.parse_args()
    verify(args.root.resolve())
    if args.smoke:
        smoke(args.root.resolve())
