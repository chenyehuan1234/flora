"""Strict ZIP verification and atomic side-by-side staging. Never writes a workspace."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

from .remote import Releases, fail, signed_info, version
from .trust import WORKSPACE_SCHEMA

LIMIT = 100 * 1024 * 1024
LIMIT_FILES = 4096
LIMIT_FILE = 20 * 1024 * 1024
TOP = {
    "README.md",
    "SPEC.md",
    "AGENTS.md",
    "pyproject.toml",
    "Flora.sh",
    "Flora.cmd",
    "install_flora.py",
    ".gitignore",
    "THIRD_PARTY_NOTICES.txt",
    "REVISION.txt",
    "SHA256SUMS.txt",
}
FOLDERS = {"tests", "engine", "backend", "frontend", "tools", "docs", "examples"}
REQUIRED = {"pyproject.toml", "backend/launch.py", "backend/app.py", "frontend/dist/index.html"}
ALLOWED_EXT = {
    ".css",
    ".html",
    ".js",
    ".json",
    ".md",
    ".mts",
    ".py",
    ".svg",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".ttf",
    ".woff",
    ".woff2",
    ".yaml",
}
DOT = {".prettierrc", ".prettierignore"}
FORBIDDEN = {"workspace", "runs", "node_modules", "__pycache__", ".cache", ".git"}
BAD_WIN = re.compile(r"(?i)^(con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)")
HEX = re.compile("[a-f0-9]{64}\\Z")
INSTALL_NAME = re.compile(r"v([0-9]+\.[0-9]+\.[0-9]+)-[a-f0-9]{16}\Z")


def safe_parts(name):
    parts = name.split("/")
    if not parts or not all(
        re.fullmatch(r"[A-Za-z0-9._-]{1,120}", p)
        and p not in (".", "..")
        and not p.endswith(".")
        and not BAD_WIN.match(p)
        for p in parts
    ):
        raise fail("The update archive is not a valid Flora package.")
    return parts


def member_path(name):
    parts = safe_parts(name)
    rel = parts[1:]
    if (
        parts[0] != "dl-workstation"
        or not rel
        or len(name) > 205
        or ((len(rel) == 1 and rel[0] not in TOP) or (len(rel) > 1 and rel[0] not in FOLDERS))
        or (len(rel) > 1 and PurePosixPath(name).suffix not in ALLOWED_EXT and rel[-1] not in DOT)
        or any(p.lower() in FORBIDDEN or p.startswith(".env") or p.startswith(".venv") for p in rel)
    ):
        raise fail("The update archive is not a valid Flora package.")
    return PurePosixPath(*rel)


def inventory(z):
    entries = z.infolist()
    if not 1 <= len(entries) <= LIMIT_FILES:
        raise fail("The update archive is not a valid Flora package.")
    total = 0
    paths = {}
    dirs = set()
    for item in entries:
        path = member_path(item.orig_filename)
        key = path.as_posix().lower()
        parents = {p.as_posix().lower() for p in path.parents if p.parts}
        kind = stat.S_IFMT(item.external_attr >> 16)
        total += item.file_size
        if (
            item.filename != item.orig_filename
            or item.is_dir()
            or kind not in (0, stat.S_IFREG)
            or item.flag_bits & 1
            or item.file_size > LIMIT_FILE
            or total > LIMIT
            or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or key in paths
            or key in dirs
            or set(paths) & parents
        ):
            raise fail("The update archive is not a valid Flora package.")
        paths[key] = (path, item)
        dirs.update(parents)
    if not REQUIRED.union({"SHA256SUMS.txt"}) <= {p.as_posix() for p, _ in paths.values()}:
        raise fail("The update archive is not a valid Flora package.")
    return list(paths.values())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive_manifest(z):
    rows = {}
    for line in z.read("dl-workstation/SHA256SUMS.txt").decode().splitlines():
        h, name = line.split("  ", 1)
        p = member_path("dl-workstation/" + name)
        if not HEX.fullmatch(h) or p in rows:
            raise fail("The update archive is not a valid Flora package.")
        rows[p] = h
    return rows


def check_archive(archive, dest, value, *, extract):
    try:
        with zipfile.ZipFile(archive) as z:
            paths = inventory(z)
            cert = archive_manifest(z)
            if set(cert) != {p for p, _ in paths if p.as_posix() != "SHA256SUMS.txt"}:
                raise ValueError("Incomplete manifest")
            meta = tomllib.loads(z.read("dl-workstation/pyproject.toml").decode())
            if (
                meta["project"]["version"] != value
                or meta["tool"]["flora"]["workspace_schema"] != WORKSPACE_SCHEMA
            ):
                raise ValueError("Mismatched version")
            for rel, info in paths:
                target = dest.joinpath(*rel.parts)
                sha = cert.get(rel)
                if sha is None:
                    sha = digest(z.read(info))
                if extract:
                    data = z.read(info)
                    if len(data) != info.file_size or digest(data) != sha:
                        raise ValueError("Bad entry hash")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as out:
                        out.write(data)
                elif (
                    target.resolve() != target.absolute()
                    or not target.is_file()
                    or target.stat().st_size != info.file_size
                    or file_hash(target) != sha
                ):
                    raise ValueError("Installed entry is different")
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile, NotImplementedError) as exc:
        raise fail("The update archive is not a valid Flora package.") from exc


def folder(root):
    path = root / ".flora-updates"
    if path.resolve() != path.absolute():
        raise fail("The update location is not safe.")
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def verify_installed(install, public_key=None):
    m = INSTALL_NAME.fullmatch(install.name)
    if m is None or install.resolve() != install.absolute():
        raise fail("The update location is not safe.")
    value = m[1]
    version(value)
    bundle, env = install / "release.zip", install / "Flora-update.json"
    if any(p.resolve() != p.absolute() or not p.is_file() for p in (bundle, env)):
        raise fail("The update archive is not a valid Flora package.")
    if env.stat().st_size > 8192:
        raise fail("The update signature could not be verified.")
    signed = signed_info(env.read_bytes(), value, public_key)
    if (
        install.name != f"v{value}-{signed.sha256[:16]}"
        or bundle.stat().st_size != signed.size
        or file_hash(bundle) != signed.sha256
    ):
        raise fail("The update ZIP did not match the signed checksum.")
    dest = install / "app"
    check_archive(bundle, dest, value, extract=False)
    return dest


def stage(root: Path, releases: Releases, approved, url, envelope):
    base = folder(root)
    target = base / f"v{approved.version}-{approved.sha256[:16]}"
    if target.exists():
        verify_installed(target, releases.public_key)
        return target
    work = Path(tempfile.mkdtemp(dir=base, prefix="staging-"))
    try:
        archive = work / "release.zip"
        releases.download(approved, url, archive)
        app = work / "app"
        app.mkdir()
        check_archive(archive, app, approved.version, extract=True)
        (work / "Flora-update.json").write_bytes(envelope)
        os.rename(work, target)
        return target
    finally:
        shutil.rmtree(work, ignore_errors=True)
