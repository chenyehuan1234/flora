from __future__ import annotations

import base64
import hashlib
import io
import json
import sqlite3
import stat
import zipfile

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from backend.updates import runtime
from backend.updates.remote import MAX_ARCHIVE, Releases, UpdateError, expected_archive
from backend.updates.staging import check_archive, stage, verify_installed
from backend.updates.trust import REPOSITORY, SCHEME

NEXT = "0.4.1"
RELEASE = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
ASSETS = f"https://github.com/{REPOSITORY}/releases/download/v{NEXT}/"
CDN = "https://release-assets.githubusercontent.com/download/fixture"


def zip_bytes(value=NEXT, extras=(), bad_sum=False):
    body = {
        "pyproject.toml": f'[project]\nversion="{value}"\n[tool.flora]\nworkspace_schema=1\n',
        "backend/app.py": "# test fixture",
        "backend/launch.py": "",
        "frontend/dist/index.html": "Flora fixture",
    }
    body["SHA256SUMS.txt"] = "".join(
        f"{'0' * 64 if bad_sum else hashlib.sha256(text.encode()).hexdigest()}  {name}\n"
        for name, text in body.items()
    )
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path, data in body.items():
            z.writestr("dl-workstation/" + path, data)
        for p, text in extras:
            z.writestr(p, text)
    return f.getvalue()


class Publisher:
    def __init__(self):
        self.key = Ed25519PrivateKey.generate()
        self.zip = zip_bytes()
        self.payload = self.zip
        self.bad_signature = False
        self.redirect = CDN
        self.state = dict(tag_name="v" + NEXT, draft=False, prerelease=False)
        self.requests = []

    def envelope(self, **pending):
        data = {
            "format": SCHEME,
            "repository": REPOSITORY,
            "version": NEXT,
            "file": expected_archive(NEXT),
            "size": len(self.zip),
            "sha256": hashlib.sha256(self.zip).hexdigest(),
            "workspace_schema": 1,
            **pending,
        }
        msg = json.dumps(data).encode()
        sig = self.key.sign(msg) if not self.bad_signature else bytes(64)
        return json.dumps(
            {"payload": base64.b64encode(msg).decode(), "signature": base64.b64encode(sig).decode()}
        ).encode()

    def send(self, request):
        url = str(request.url)
        self.requests.append(url)
        assert "authorization" not in request.headers
        if url == RELEASE:
            return httpx.Response(
                200,
                json=self.state
                | {
                    "assets": [
                        {"name": n, "browser_download_url": ASSETS + n}
                        for n in ("Flora-update.json", expected_archive(NEXT))
                    ]
                },
            )
        if url == ASSETS + "Flora-update.json":
            return httpx.Response(200, content=self.envelope())
        if url == ASSETS + expected_archive(NEXT):
            return httpx.Response(302, headers={"Location": self.redirect})
        if url == CDN:
            return httpx.Response(200, content=self.payload)
        raise AssertionError("Unexpected outbound request: " + url)

    def service(self):
        return Releases(
            httpx.Client(transport=httpx.MockTransport(self.send)),
            self.key.public_key().public_bytes_raw(),
        )


@pytest.mark.parametrize("flag", ("draft", "prerelease"))
def test_only_stable_public_release(flag):
    p = Publisher()
    p.state[flag] = True
    with pytest.raises(UpdateError, match="stable"):
        p.service().resolve("0.4.0")
    assert p.requests == [RELEASE]


def test_no_download_before_signed_manifest_and_install(tmp_path):
    p = Publisher()
    client = p.service()
    assert client.resolve(NEXT) is None
    approved = client.resolve("0.4.0")
    assert CDN not in p.requests
    source = tmp_path / "workspace"
    source.mkdir()
    (source / "keep.data").write_bytes(b"Original independent state")
    candidate = stage(tmp_path, client, *approved)
    assert verify_installed(candidate, client.public_key).name == "app"
    assert (source / "keep.data").read_bytes() == b"Original independent state"
    assert not (tmp_path / ".flora-updates/active.json").exists()
    assert not list((tmp_path / ".flora-updates").glob("staging-*"))


@pytest.mark.parametrize("mode", ("sig", "checksum", "host", "huge"))
def test_reject_bad_signatures_downloads_and_redirects(tmp_path, mode):
    p = Publisher()
    if mode == "sig":
        p.bad_signature = True
    elif mode == "checksum":
        p.payload = b"x" * len(p.zip)
    elif mode == "host":
        p.redirect = "https://release-assets.githubusercontent.com.evil.test/test"
    else:
        p.payload += b"x" * MAX_ARCHIVE
    with pytest.raises(UpdateError):
        c = p.service()
        stage(tmp_path, c, *c.resolve("0.4.0"))
    assert p.redirect not in p.requests or mode in ("checksum", "huge")
    assert not list((tmp_path / ".flora-updates").glob("v*"))
    assert not list((tmp_path / ".flora-updates").glob("staging-*"))


@pytest.mark.parametrize(
    "path",
    [
        "dl-workstation/../workspace/db.sqlite",
        "dl-workstation/frontend/CON.txt",
        "dl-workstation/frontend/A:payload.py",
        "dl-workstation/frontend/Trailing.py.",
        "dl-workstation/frontend/../backend/app.py",
        "dl-workstation/backend/App.py",
        "dl-workstation/backend/node_modules/a.js",
        "dl-workstation/backend/history.sqlite",
    ],
)
def test_signed_traversal_devices_and_extras_are_rejected(tmp_path, path):
    p = Publisher()
    p.zip = p.payload = zip_bytes(extras=[(path, "must not extract")])
    c = p.service()
    with pytest.raises(UpdateError, match="valid Flora package"):
        stage(tmp_path, c, *c.resolve("0.4.0"))


def test_symlink_member_rejected_even_when_signed(tmp_path):
    p = Publisher()
    symlink = zipfile.ZipInfo("dl-workstation/backend/link.py")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    p.zip = p.payload = zip_bytes(extras=[(symlink, "somewhere.py")])
    c = p.service()
    with pytest.raises(UpdateError, match="valid Flora package"):
        stage(tmp_path, c, *c.resolve("0.4.0"))


def test_cross_schema_bad_manifest_and_wrong_release_are_rejected(tmp_path):
    p = Publisher()
    p.zip = p.payload = zip_bytes(bad_sum=True)
    c = p.service()
    with pytest.raises(UpdateError, match="valid Flora package"):
        stage(tmp_path, c, *c.resolve("0.4.0"))
    f = tmp_path / "input.zip"
    f.write_bytes(zip_bytes("0.4.2"))
    with pytest.raises(UpdateError, match="valid Flora package"):
        check_archive(f, tmp_path / "other", NEXT, extract=True)
    d = sqlite3.connect(tmp_path / "db.sqlite")
    d.execute("PRAGMA user_version=9")
    d.close()
    with pytest.raises(UpdateError, match="workspace format"):
        runtime.check_workspace(tmp_path)


def test_boot_failure_does_not_change_existing_pointer_or_data(tmp_path):
    source = tmp_path / "workspace"
    source.mkdir()
    (source / "keep.txt").write_text("unchanged")
    p = Publisher()
    client = p.service()
    dest = stage(tmp_path, client, *client.resolve("0.4.0"))
    runtime.write_pointer(tmp_path, tmp_path / "old")
    pointer = tmp_path / ".flora-updates/active.json"
    prior = pointer.read_bytes()
    with pytest.raises(UpdateError, match="previous version"):
        runtime.apply(
            tmp_path,
            dest,
            18714,
            source,
            verifier=lambda x: verify_installed(x, client.public_key),
            preflight=lambda *args: None,
            seconds=1,
        )
    assert pointer.read_bytes() == prior and (source / "keep.txt").read_text() == "unchanged"


def test_only_exact_publisher_redirect_is_accepted(tmp_path, monkeypatch):
    p = Publisher()
    p.state["assets"] = []
    c = p.service()
    p.state["tag_name"] = "v" + NEXT + "-preview"
    with pytest.raises(UpdateError, match="version"):
        c.resolve("0.4.0")
