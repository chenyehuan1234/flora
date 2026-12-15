"""Fetch public stable releases from GitHub, then verify an independent Ed25519 signature."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .trust import PUBLIC_KEY_HEX, REPOSITORY, SCHEME, WORKSPACE_SCHEMA

HOSTS = frozenset(
    {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
)
MAX_ARCHIVE = 32 * 1024 * 1024
INFO_LIMIT = 128 * 1024
SIGNATURE_NAME = "Flora-update.json"
VERSION = re.compile(r"(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\Z")


class UpdateError(ValueError):
    """Fixed public message, no remote headers, URL, exception text or credentials."""


def fail(reason):
    return UpdateError(reason)


def version(value):
    if not isinstance(value, str) or not VERSION.fullmatch(value):
        raise fail("The release version is invalid.")
    return tuple(map(int, value.split(".")))


def expected_archive(value):
    version(value)
    return f"Flora-dl-workstation-v{value}.zip"


def json_object(data):
    def strict(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("duplicate JSON key")
        return d

    try:
        obj = json.loads(data, object_pairs_hook=strict)
        if not isinstance(obj, dict):
            raise ValueError("expected object")
        return obj
    except (ValueError, RecursionError, UnicodeError) as exc:
        raise fail("The release metadata is invalid.") from exc


@dataclass(frozen=True)
class Signed:
    version: str
    size: int
    sha256: str


def signed_info(raw, target, public_key=None):
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise fail("Install the optional cryptography package to verify updates.") from exc
    try:
        env = json_object(raw)
        if set(env) != {"payload", "signature"}:
            raise ValueError("bad envelope")
        payload = base64.b64decode(env["payload"], validate=True)
        signature = base64.b64decode(env["signature"], validate=True)
        key = Ed25519PublicKey.from_public_bytes(
            bytes.fromhex(PUBLIC_KEY_HEX) if public_key is None else public_key
        )
        key.verify(signature, payload)
        d = json_object(payload)
        if set(d) != {"format", "repository", "version", "file", "size", "sha256", "workspace_schema"}:
            raise ValueError("bad payload")
        sig_hash, size = d["sha256"], d["size"]
        if (
            d["format"] != SCHEME
            or d["repository"] != REPOSITORY
            or type(d["workspace_schema"]) is not int
            or d["workspace_schema"] != WORKSPACE_SCHEMA
            or d["version"] != target
            or d["file"] != expected_archive(target)
            or type(size) is not int
            or not 0 < size <= MAX_ARCHIVE
            or not isinstance(sig_hash, str)
            or not re.fullmatch("[a-f0-9]{64}", sig_hash)
        ):
            raise ValueError("invalid fields")
        return Signed(target, size, sig_hash)
    except (TypeError, ValueError, InvalidSignature, KeyError) as exc:
        raise fail("The update signature could not be verified.") from exc


def accepted(url, allowed):
    try:
        v = urlsplit(url)
        return len(url) < 8192 and v.scheme == "https" and v.netloc in allowed and not v.fragment
    except ValueError:
        return False


def fetch(client, url, limit, write, *, releases=False):
    allowed = {"api.github.com"} if releases else HOSTS
    try:
        deadline = time.monotonic() + 90
        for _ in range(5):
            if not accepted(url, allowed):
                raise fail("The release download address was rejected.")
            with client.stream("GET", url) as r:
                if r.is_redirect and not releases:
                    url = r.headers.get("location", "")
                    continue
                if r.status_code != 200:
                    raise fail("GitHub Releases could not be reached.")
                size = 0
                for block in r.iter_bytes(64 * 1024):
                    if time.monotonic() > deadline:
                        raise fail("GitHub Releases could not be reached.")
                    size += len(block)
                    if size > limit:
                        raise fail("The update file exceeds its size limit.")
                    write(block)
                return size
    except (httpx.HTTPError, OSError) as exc:
        raise fail("GitHub Releases could not be reached.") from exc
    raise fail("The release download address was rejected.")


class Releases:
    def __init__(self, client, public_key=None):
        self.client = client
        self.public_key = public_key

    def resolve(self, current):
        data = bytearray()
        fetch(
            self.client,
            f"https://api.github.com/repos/{REPOSITORY}/releases/latest",
            INFO_LIMIT,
            data.extend,
            releases=True,
        )
        d = json_object(data)
        if d.get("draft") is not False or d.get("prerelease") is not False:
            raise fail("Only stable published releases can be installed.")
        tag = d.get("tag_name")
        if not isinstance(tag, str) or not tag.startswith("v"):
            raise fail("The release version is invalid.")
        target = tag[1:]
        if version(target) <= version(current):
            return None
        names = d.get("assets")
        if not isinstance(names, list):
            raise fail("The release metadata is invalid.")
        base = f"https://github.com/{REPOSITORY}/releases/download/{tag}/"
        asset = expected_archive(target)
        for name in (asset, SIGNATURE_NAME):
            rows = [x for x in names if isinstance(x, dict) and x.get("name") == name]
            if len(rows) != 1 or rows[0].get("browser_download_url") != base + name:
                raise fail("The release is missing its official update files.")
        envelope = bytearray()
        fetch(self.client, base + SIGNATURE_NAME, 8192, envelope.extend)
        return signed_info(envelope, target, self.public_key), base + asset, bytes(envelope)

    def download(self, approved, url, path: Path):
        sha = hashlib.sha256()
        with path.open("xb") as file:

            def write(data):
                sha.update(data)
                file.write(data)

            seen = fetch(self.client, url, approved.size, write)
        if (seen, sha.hexdigest()) != (approved.size, approved.sha256):
            raise fail("The update ZIP did not match the signed checksum.")


def connection():
    return httpx.Client(
        headers={
            "User-Agent": "Flora-Workstation",
            "Accept": "application/vnd.github+json",
            "Accept-Encoding": "identity",
        },
        timeout=httpx.Timeout(20, connect=8),
        trust_env=False,
        follow_redirects=False,
    )
