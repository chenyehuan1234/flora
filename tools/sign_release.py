"""Sign outside Git (PEM path or stdin) and independently verify ZIP + signed manifest."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import tomllib
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.updates.remote import (  # noqa: E402
    MAX_ARCHIVE,
    expected_archive,
    signed_info,
)
from backend.updates.staging import archive_manifest, inventory  # noqa: E402
from backend.updates.trust import PUBLIC_KEY_HEX, REPOSITORY, SCHEME, WORKSPACE_SCHEMA  # noqa: E402


def release_version(path: Path):
    with zipfile.ZipFile(path) as z:
        entries = inventory(z)
        data = tomllib.loads(z.read("dl-workstation/pyproject.toml").decode())
        manifest = archive_manifest(z)
        assert set(manifest) == {p for p, _ in entries if p.as_posix() != "SHA256SUMS.txt"}
        for rel, item in entries:
            if rel in manifest and hashlib.sha256(z.read(item)).hexdigest() != manifest[rel]:
                raise ValueError("ZIP manifest mismatch")
    if data["tool"]["flora"]["workspace_schema"] != WORKSPACE_SCHEMA:
        raise ValueError("Cross-schema release requires a new updater bootstrap")
    return data["project"]["version"]


def metadata(path, value):
    size = path.stat().st_size
    if not 0 < size <= MAX_ARCHIVE or path.name != expected_archive(value):
        raise ValueError("Invalid release ZIP name or size")
    with path.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "format": SCHEME,
        "repository": REPOSITORY,
        "version": value,
        "file": path.name,
        "size": size,
        "sha256": h,
        "workspace_schema": WORKSPACE_SCHEMA,
    }


def main():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("sign", "verify"))
    p.add_argument("zip", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--key", help="PEM file or '-' to read PEM from stdin (sign only)")
    a = p.parse_args()
    try:
        v = release_version(a.zip)
        d = metadata(a.zip, v)
        if a.action == "sign":
            if not a.key:
                p.error("sign requires --key")
            raw = sys.stdin.buffer.read(8192) if a.key == "-" else Path(a.key).read_bytes()
            key = serialization.load_pem_private_key(raw, password=None)
            if (
                not isinstance(key, Ed25519PrivateKey)
                or key.public_key().public_bytes_raw().hex() != PUBLIC_KEY_HEX
            ):
                raise ValueError("Signing key does not match the pinned Flora public key")
            payload = json.dumps(d, separators=(",", ":"), sort_keys=True).encode()
            doc = {
                "payload": base64.b64encode(payload).decode(),
                "signature": base64.b64encode(key.sign(payload)).decode(),
            }
            with a.manifest.open("x", encoding="utf-8") as f:
                f.write(json.dumps(doc, sort_keys=True) + "\n")
        elif a.key:
            p.error("verify does not accept a signing key")
        if a.manifest.stat().st_size > 8192:
            raise ValueError("Manifest too large")
        result = signed_info(a.manifest.read_bytes(), v)
        if result.size != d["size"] or result.sha256 != d["sha256"]:
            raise ValueError("Signed manifest does not match the ZIP")
        print(f"Verified Flora v{v} · SHA-256 {result.sha256}")
    except (OSError, TypeError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        # Never print parsing internals from the key file.
        raise SystemExit(
            f"Release {a.action} failed ({type(exc).__name__}). No key data was printed."
        ) from None


if __name__ == "__main__":
    main()
