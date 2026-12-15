"""Bind to loopback and preserve the original Python and workspace across updates."""

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from .updates.runtime import ROOT, apply, initial_app, last_failure, launch_active
from .updates.staging import folder


def when_ready(server, port, ready, open_browser):
    while not server.started:
        if server.should_exit:
            return
        time.sleep(0.15)
    if ready:
        ready.write_text(str(os.getpid()), encoding="utf-8")
    if open_browser:
        webbrowser.open_new_tab(f"http://127.0.0.1:{port}/")


def serve(port, installation, workspace, open_browser=False):
    from .app import app

    queued = None
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False)
    )

    def schedule(staged):
        nonlocal queued
        queued = staged
        server.should_exit = True

    app.state.update_launcher = (installation, schedule)
    pending = os.environ.pop("FLORA_UPDATE_READY_FILE", None)
    if pending or open_browser:
        threading.Thread(
            target=when_ready,
            args=(server, port, Path(pending) if pending else None, open_browser),
            daemon=True,
        ).start()
    server.run()
    if queued is not None:
        try:
            (folder(installation) / "last-error.txt").unlink(missing_ok=True)
            return apply(installation, queued, port, workspace)
        except (OSError, ValueError):
            msg = "The new version could not start. Flora kept the previous version."
            last_failure(installation, msg)
            print(msg, file=sys.stderr)
            return serve(port, installation, workspace)
    return 0


def main():
    p = argparse.ArgumentParser(prog="flora-web")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--workspace", type=Path)
    p.add_argument("--open", action="store_true", help="Open a browser after startup")
    p.add_argument("--original", action="store_true", help="Start the original app; ignore updates")
    a = p.parse_args()
    if not 1 <= a.port <= 65535:
        p.error("Use a port between 1 and 65535")
    workspace = (a.workspace or Path(os.getenv("FLORA_HOME", "workspace"))).expanduser().resolve()
    os.environ["FLORA_HOME"] = str(workspace)
    installation = Path(os.getenv("FLORA_INSTALL_ROOT", str(ROOT))).resolve()
    if installation == ROOT and not a.original:
        dest = initial_app(installation, windows=sys.platform == "win32")
        if dest is not None:
            return launch_active(installation, dest, a.port, workspace, a.open)
    if not (ROOT / "frontend/dist/index.html").is_file():
        print("INFO Backend only. Build the UI in frontend with npm ci and npm run build.")
    return serve(a.port, installation, workspace, a.open)


if __name__ == "__main__":
    raise SystemExit(main())
