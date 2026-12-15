import hashlib
import sys
import types
import zipfile
from pathlib import Path

import httpx
import pytest

from engine.config import RunConfig, Source
from engine.datasets.acquire import acquire
from engine.datasets.pipeline import samples


def test_range_resume_and_restart(tmp_path):
    from engine.datasets.download import fetch

    payload = b"partial contents"
    md5 = hashlib.md5(payload).hexdigest()
    for resumed in [True, False]:
        dest = tmp_path / ("data" + str(resumed))
        dest.with_name(dest.name + ".part").write_bytes(payload[:4])

        def handle(request):
            assert request.headers["range"] == "bytes=4-"
            if resumed:
                return httpx.Response(
                    206, content=payload[4:], headers={"Content-Range": "bytes 4-15/16"}
                )
            return httpx.Response(200, content=payload)

        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            fetch(client, "https://example.test/file", dest, md5)
        assert dest.read_bytes() == payload


def test_digest_rejected(tmp_path):
    from engine.datasets.download import fetch

    with httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"wrong"))
    ) as client:
        with pytest.raises(ValueError, match="checksum"):
            fetch(client, "https://example.test/file", tmp_path / "x", "0000")
    assert not (tmp_path / "x").exists()


def test_kaggle_rejects_traversal(tmp_path):
    from engine.datasets.download import unpack

    path = tmp_path / "x.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("../oops.csv", "unsafe")
    with pytest.raises(ValueError, match="archive"):
        unpack(path, tmp_path / "safe")
    assert not (tmp_path / "oops.csv").exists()


def test_kaggle_transport(workspace, monkeypatch):
    class MockApi:
        def dataset_download_files(self, ident, path, **kw):
            assert ident == "test/flowers" and not kw["unzip"] and not kw["force"]
            with zipfile.ZipFile(Path(path) / "flowers.zip", "w") as z:
                z.writestr("table.csv", "text,label\n" + "tag,one\nleaf,two\n" * 10)

    monkeypatch.setitem(sys.modules, "kaggle", types.SimpleNamespace(api=MockApi()))
    entry = acquire(Source(provider="kaggle", location="test/flowers"))
    assert entry.count == 20 and entry.kind == "text"


def test_hf_transport(workspace, monkeypatch):
    ds = pytest.importorskip("datasets")
    fixture = ds.Dataset.from_dict({"text": ["A", "B"] * 10, "label": [1, 0] * 10})
    calls = []

    def fake(*args, **kw):
        calls.append((args, kw))
        return fixture

    monkeypatch.setattr(ds, "load_dataset", fake)
    entry = acquire(Source(provider="huggingface", location="test/flowers", revision="v1"))
    assert entry.kind == "text" and entry.count == 20
    assert calls[0][1]["revision"] == "v1"
    assert samples(RunConfig(dataset=entry.id), "all")[0][0][0] == 66


def test_torchvision_transport(workspace, monkeypatch):
    from PIL import Image

    from engine.datasets import hub

    class Fixture:
        classes = ["red", "blue"]

        def __len__(self):
            return 18

        def __getitem__(self, i):
            if i >= 18:
                raise IndexError
            return Image.new("RGB", (9, 9), (i, 30, 10)), i % 2

    monkeypatch.setattr(hub, "vision", lambda *a: Fixture())
    entry = acquire(Source(provider="torchvision", location="CIFAR10"))
    assert entry.count == 18 and entry.kind == "image" and entry.classes == ["blue", "red"]


def test_reject_bad_remote_refs(workspace):
    for provider in ("kaggle", "huggingface", "torchvision"):
        with pytest.raises(ValueError):
            acquire(Source(provider=provider, location="../secret/foo"))
