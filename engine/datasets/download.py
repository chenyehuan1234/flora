"""Checksummed, resumable HTTP for official torchvision assets; safe ZIP extraction."""

from __future__ import annotations

import hashlib
import re
import shutil
import stat
import time
import zipfile
from pathlib import Path, PurePosixPath

import httpx

from ..store import atomic


def md5(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def fetch(client, url, dest, checksum, progress=lambda *_: None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and md5(dest) == checksum:
        return
    temp = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        offset = temp.stat().st_size if temp.exists() else 0
        if offset and md5(temp) == checksum:
            temp.replace(dest)
            return
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with client.stream("GET", url, headers=headers) as r:
                if r.status_code == 416 and offset:
                    temp.unlink()
                    continue
                r.raise_for_status()
                if r.status_code == 206:
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("content-range", ""))
                    if not m or int(m[1]) != offset:
                        raise ValueError("Invalid range returned by server")
                    total = int(m[3])
                else:
                    offset = 0
                    total = int(r.headers.get("content-length", 0))
                with temp.open("ab" if offset else "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        progress(
                            f.tell() / total if total else 0.1,
                            f"{dest.name} · {f.tell() / 2**20:.1f} MiB",
                        )
            if md5(temp) != checksum:
                temp.unlink()
                raise ValueError(f"Download checksum did not match for {dest.name}")
            temp.replace(dest)
            return
        except httpx.TransportError:
            if attempt >= 2:
                raise
            time.sleep(0.35 * (attempt + 1))
    raise ValueError("Could not resume this asset; retry")


def unpack(path: Path, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        files = z.infolist()
        free = shutil.disk_usage(root).free
        if len(files) > 500000 or sum(f.file_size for f in files) > min(500 * 2**30, free * 0.92):
            raise ValueError("Insufficient disk space or too many files in archive")
        seen = set()
        for entry in files:
            name = PurePosixPath(entry.filename.replace("\\", "/"))
            if (
                name.is_absolute()
                or ".." in name.parts
                or ":" in str(name)
                or not name.parts
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise ValueError("Unsafe archive member refused")
            dest = root.joinpath(*name.parts)
            if not dest.resolve().is_relative_to(root.resolve()) or dest in seen:
                raise ValueError("Duplicate or unsafe archive path")
            seen.add(dest)
            if entry.is_dir():
                continue
            with z.open(entry) as src, atomic(dest) as tmp, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
