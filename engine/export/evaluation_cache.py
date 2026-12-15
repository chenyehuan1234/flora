"""Durable evaluation reports, tied to exact weight bytes and run provenance."""

from ..store import digest, read_json, write_json
from .assets import asset


def identity(run, name):
    return {"weights": digest(asset(run, name)), "snapshot": digest(run / "snapshot.json")}


def report_path(run, name):
    folder = run / "evaluations"
    path = folder / (name + ".evaluation.json")
    if folder.is_symlink() or path.is_symlink():
        raise ValueError("Evaluation folder must not be a symbolic link")
    return path


def save(run, name, token, report):
    if identity(run, name) != token:
        return False
    path = report_path(run, name)
    path.parent.mkdir(exist_ok=True)
    write_json(path, {"identity": token, "report": report})
    return True


def find(run, name):
    try:
        asset(run, name)
        cached = read_json(report_path(run, name), {})
        if cached and cached.get("identity") == identity(run, name):
            return cached.get("report")
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None
