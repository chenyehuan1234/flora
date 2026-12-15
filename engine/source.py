"""Explicit source allowlist. A user's scratch scripts never enter a run or remote bundle."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

SOURCES = (
    "__init__.py",
    "__main__.py",
    "cli.py",
    "config.py",
    "core/__init__.py",
    "core/checkpoint.py",
    "core/dryrun.py",
    "core/quality.py",
    "core/runtime.py",
    "core/trainer.py",
    "datasets/__init__.py",
    "datasets/acquire.py",
    "datasets/annotations.py",
    "datasets/download.py",
    "datasets/hub.py",
    "datasets/inspector.py",
    "datasets/local.py",
    "datasets/pipeline.py",
    "datasets/projection.py",
    "datasets/records.py",
    "datasets/registry.py",
    "datasets/splits.py",
    "export/__init__.py",
    "export/assets.py",
    "export/deploy.py",
    "export/evaluation.py",
    "export/evaluation_cache.py",
    "export/playground.py",
    "jobs.py",
    "models/__init__.py",
    "models/adapt.py",
    "models/factory.py",
    "models/providers.py",
    "models/scaffold.py",
    "results.py",
    "runners/__init__.py",
    "runners/base.py",
    "runners/bundle.py",
    "runners/local.py",
    "runners/modal_runner.py",
    "runners/peer.py",
    "runners/remote.py",
    "runners/ssh_runner.py",
    "source.py",
    "store.py",
)


def paths():
    package = Path(__file__).resolve().parent
    for name in SOURCES:
        path = package / name
        if path.resolve() != path or not path.is_file():
            raise ValueError("Engine module missing or linked: " + name)
        yield path, "engine/" + name


def capture(run):
    from .store import atomic, digest

    out = run / "engine-source.zip"
    with atomic(out) as tmp, ZipFile(tmp, "w") as z:
        for path, name in paths():
            z.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    return digest(out)
