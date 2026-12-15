"""Build an allow-listed, reproducible local ZIP. No uploads and no embedded workspace."""

import argparse
import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "frontend"
TOP = {
    "README.md",
    "SPEC.md",
    "AGENTS.md",
    "pyproject.toml",
    "Flora.sh",
    "Flora.cmd",
    "install_flora.py",
    ".gitignore",
}
FOLDERS = {"tests", "engine", "backend", "frontend", "tools", "docs", "examples"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def notices():
    lock = json.loads((FRONT / "package-lock.json").read_text(encoding="utf-8"))
    lines = [
        "Flora bundled UI - dependency notices\nFonts and client libraries are distributed under the terms below.\n"
    ]
    for key, row in sorted(lock["packages"].items()):
        if not key or row.get("dev"):
            continue
        folder = FRONT / key
        licenses = sorted(
            p
            for p in folder.iterdir()
            if p.name.lower().startswith(("licen", "copying", "thirdpartynotice")) and p.is_file()
        )
        if not licenses:
            raise ValueError("Missing license for " + key)
        lines.append(
            f"\n{'=' * 75}\n{key.removeprefix('node_modules/')} {row['version']} · {row['license']}\n"
        )
        for p in licenses:
            lines.append(p.read_text(encoding="utf-8-sig", errors="replace"))
    return "\n".join(lines).encode()


def checked(path):
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError("Unexpected archive member: " + str(path))
    return path.read_bytes()


def contents():
    status = git("status", "--porcelain")
    if status:
        raise ValueError("Commit reviewed sources before packaging:\n" + status[:1000])
    files = {}
    for name in git("ls-files", "-z").strip("\0").split("\0"):
        if name == ".github/workflows/publish-signed-release.yml":
            continue  # CI publisher is repository-only.
        path = Path(name)
        if path.parts[0] not in FOLDERS and name not in TOP:
            raise ValueError("Unreviewed source path: " + name)
        if set(path.parts) & {
            "node_modules",
            ".git",
            ".cache",
            "workspace",
            ".venv",
            "__pycache__",
            ".env",
        }:
            raise ValueError("Forbidden source path: " + name)
        data = checked(ROOT / path)
        if name == "Flora.cmd":
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        files[name] = data
    for path in sorted((FRONT / "dist").rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in (".js", ".css", ".svg", ".woff2", ".html", ".woff", ".ttf"):
            raise ValueError("Unreviewed static asset: " + str(path))
        files[path.relative_to(ROOT).as_posix()] = checked(path)
    if "frontend/dist/index.html" not in files:
        raise ValueError("Build the production frontend before packaging")
    files["THIRD_PARTY_NOTICES.txt"] = notices()
    files["REVISION.txt"] = (git("rev-parse", "HEAD") + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(
        f"{hashlib.sha256(files[key]).hexdigest()}  {key}\n" for key in sorted(files)
    ).encode()
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    out = p.parse_args().output.resolve()
    body = contents()
    stamp = time.gmtime(int(git("show", "-s", "--format=%ct", "HEAD")))[:6]
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for key, data in sorted(body.items()):
            info = zipfile.ZipInfo("dl-workstation/" + key, date_time=stamp)
            info.create_system = 3
            info.external_attr = (0o100755 if key == "Flora.sh" else 0o100644) << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(out) as z:
        if (bad := z.testzip()) is not None:
            raise ValueError("ZIP integrity check failed: " + bad)
    print(
        len(body), "entries", out.stat().st_size, "bytes", hashlib.sha256(out.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    main()
