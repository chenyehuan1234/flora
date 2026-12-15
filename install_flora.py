"""Create a dedicated environment. Never install into the user's global Python."""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*args):
    subprocess.run([str(PYTHON), *args], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description="Install Flora Workstation into .venv")
    p.add_argument(
        "--profile",
        choices=["cpu", "existing", "pypi"],
        default="cpu",
        help="cpu: tested CPU wheels on Windows/Linux x64. existing: preserve a manually provisioned PyTorch. pypi: use default platform wheels.",
    )
    p.add_argument(
        "--test", action="store_true", help="Add test tools. Browser binary is installed separately."
    )
    a = p.parse_args()
    if sys.version_info < (3, 11):
        p.error("Flora requires Python 3.11+; 3.12 is recommended.")
    if not (ROOT / "frontend/dist/index.html").is_file():
        p.error("The release includes the built UI. From source: cd frontend, npm ci, npm run build.")
    if ENV.is_symlink():
        p.error("A dedicated .venv directory is required.")
    if not PYTHON.is_file():
        venv.EnvBuilder(with_pip=True).create(ENV)
    if not (ENV / "pyvenv.cfg").is_file():
        p.error("Expected a Python virtual environment at .venv")
    if a.profile == "existing":
        run("-c", "import torch,torchvision; print('Using existing torch',torch.__version__)")
    elif a.profile == "cpu":
        import platform

        if sys.platform != "darwin" and platform.machine().lower() in ("amd64", "x86_64"):
            run(
                "-m",
                "pip",
                "install",
                "torch==2.9.1",
                "torchvision==0.24.1",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            )
        else:
            run("-m", "pip", "install", "torch==2.9.1", "torchvision==0.24.1")
    extras = "web,hub,export,remote" + (",test" if a.test else "")
    run("-m", "pip", "install", "-e", f".[{extras}]")
    run("-m", "pip", "check")
    run(
        "-c",
        "import torch, torchvision, onnxruntime, fastapi, engine, backend; print('Flora ready:', torch.__version__)",
    )
    (ENV / ".flora-ready").write_text("1\n", encoding="ascii")
    print("Launch Flora.cmd or ./Flora.sh from this folder.")


if __name__ == "__main__":
    main()
