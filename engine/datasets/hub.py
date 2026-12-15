"""Optional, user-triggered Hub integrations. Never execute provider dataset scripts."""

from __future__ import annotations

import gzip
import hashlib
import io
import re
import shutil
import threading
from contextlib import contextmanager
from pathlib import Path

import httpx
from filelock import FileLock
from PIL import Image

from ..store import atomic, digest, home
from .download import fetch, unpack

VISION = ("CIFAR10", "CIFAR100", "MNIST", "FashionMNIST", "KMNIST")


@contextmanager
def transfer_meter(folder, progress, name):
    """SDK-managed resume can reuse verified shards; report live transferred bytes."""
    done = threading.Event()

    def meter():
        while not done.wait(1.25):
            try:
                size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
                progress(0.2, f"{name} · {size / 2**20:,.1f} MiB cached")
            except OSError:
                pass

    t = threading.Thread(target=meter, daemon=True)
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join(2)


def vision(src, cache, progress):
    import torchvision.datasets as tv

    if src.location not in VISION:
        raise ValueError("Unknown torchvision dataset")
    cls = getattr(tv, src.location)
    cache.mkdir(exist_ok=True, parents=True)
    with httpx.Client(timeout=80, follow_redirects=True) as client:
        if src.location.startswith("CIFAR"):
            f = cache / cls.filename
            fetch(client, cls.url, f, cls.tgz_md5, progress)
            # Only use torchvision's archive reader after verification against the package manifest.
            tv.utils.extract_archive(str(f), str(cache))
        else:
            folder = cache / src.location / "raw"
            for i, (name, checksum) in enumerate(cls.resources):
                raw = folder / name
                for mirror in cls.mirrors:
                    try:
                        fetch(
                            client,
                            mirror + name,
                            raw,
                            checksum,
                            lambda x, desc: progress((i + x) / len(cls.resources), desc),
                        )
                        break
                    except (httpx.HTTPError, ValueError) as exc:
                        if mirror == cls.mirrors[-1]:
                            raise ValueError(f"Cannot retrieve {name} from official mirror") from exc
                with (
                    gzip.open(raw, "rb") as inp,
                    atomic(raw.with_suffix("")) as tmp,
                    tmp.open("wb") as out,
                ):
                    shutil.copyfileobj(inp, out)
    if src.split not in {"train", "test"}:
        raise ValueError("Choose train or test for torchvision")
    return cls(str(cache), train=src.split == "train", download=False)


def parquet(rows, count, path, progress):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Incremental row groups avoid loading unrelated columns or keeping a second RAM copy.
    with atomic(path) as tmp:
        writer = None
        try:
            batch = []
            for i, row in enumerate(rows, 1):
                batch.append(row)
                if len(batch) == 512 or i == count:
                    group = pa.Table.from_pylist(batch)
                    if writer is None:
                        writer = pq.ParquetWriter(str(tmp), group.schema, compression="zstd")
                    writer.write_table(group)
                    batch.clear()
                    progress(0.5 + 0.5 * i / max(1, count), f"Writing row {i:,} of {count:,}")
            if writer is None:
                raise ValueError("This split has no examples")
        finally:
            if writer is not None:
                writer.close()
    return path


def image_bytes(img):
    if isinstance(img, Image.Image):
        buff = io.BytesIO()
        img.save(buff, "PNG")
        return buff.getvalue()
    return img


def huggingface(src, cache, path, progress):
    import datasets

    # Do not permit remote Python code, including with older datasets releases.
    options = {"trust_remote_code": False} if int(datasets.__version__.split(".")[0]) < 4 else {}
    if Path(src.location).exists():
        raise ValueError("Use a Hugging Face dataset ID, not a local path")
    with transfer_meter(cache, progress, "Hugging Face"):
        ds = datasets.load_dataset(
            src.location,
            src.subset,
            split=src.split,
            revision=src.revision,
            cache_dir=str(cache / "datasets"),
            **options,
        )
    available = set(ds.column_names)
    if src.label not in available:
        raise ValueError("Label field missing. Available: " + ", ".join(sorted(available)[:24]))
    keys = src.features or (
        [src.image]
        if src.image in available
        else [src.text]
        if src.text in available
        else [k for k in ds.column_names if k != src.label]
    )
    if not set(keys) <= available:
        raise ValueError("Select existing image, text or numeric columns")
    label = ds.features.get(src.label)

    def produce():
        for row in ds.select_columns(list(dict.fromkeys([src.label, *keys]))):
            if isinstance(label, datasets.ClassLabel) and row[src.label] is not None:
                row[src.label] = label.int2str(row[src.label])
            if src.image in row:
                row[src.image] = image_bytes(row[src.image])
            yield row

    return parquet(produce(), len(ds), path, progress)


def kaggle(src, cache, progress):
    if "/" not in src.location:
        raise ValueError("Use an owner/dataset Kaggle reference")
    try:
        from kaggle import api

        ident = src.location + (("/" + str(int(src.revision))) if src.revision else "")
        with transfer_meter(cache, progress, "Kaggle"):
            api.dataset_download_files(ident, path=str(cache), unzip=False, quiet=True, force=False)
    except (Exception, SystemExit) as exc:
        raise ValueError(
            "Kaggle download unavailable. Check the dataset ID, access and local Kaggle authentication."
        ) from exc
    archive = cache / (src.location.split("/")[1] + ".zip")
    if not archive.is_file():
        raise ValueError("Kaggle did not return a dataset archive")
    folder = cache / digest(archive)[:28]
    marker = folder / ".extracted"
    if not marker.is_file():
        progress(0.56, "Validating archive")
        unpack(archive, folder)
        marker.touch()
    visible = [p for p in folder.iterdir() if not p.name.startswith(".")]
    return visible[0] if len(visible) == 1 else folder


def materialize(source, progress):
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?", source.location):
        raise ValueError("Use a provider dataset ID (e.g. owner/name)")
    if source.provider == "torchvision" and source.location not in VISION:
        raise ValueError("Supported torchvision datasets: " + ", ".join(VISION))
    key = source.model_dump_json(exclude={"name", "ratios", "stratified", "seed", "task"})
    cache = home() / "cache" / source.provider / hashlib.sha256(key.encode()).hexdigest()[:22]
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / ".lock"), timeout=600):
        progress(0.03, "Checking cached files")
        if source.provider == "kaggle":
            return kaggle(source, cache, progress)
        path = cache / "data.parquet"
        if path.is_file() and (source.provider == "torchvision" or source.revision):
            return path
        if source.provider == "huggingface":
            return huggingface(source, cache, path, progress)
        ds = vision(source, cache, lambda v, s: progress(v * 0.5, s))

        def produce():
            for i in range(len(ds)):
                img, label = ds[i]
                yield {source.image: image_bytes(img), source.label: str(ds.classes[label])}

        return parquet(produce(), len(ds), path, progress)
