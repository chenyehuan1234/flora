"""Artifact storage shared by API and CLI. This module has no torch imports."""

from __future__ import annotations

from pydantic import TypeAdapter

from ..config import WeightName
from ..store import read_json

weight_id = TypeAdapter(WeightName)


def asset(run, name):
    weight_id.validate_python(name)
    folder = run / ("exports" if name.startswith("export-") else "ckpts")
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Weight not available")
    return path


def stamp(run, name):
    if name.startswith("export-"):
        meta = read_json(run / "exports" / (name + ".json"), {})
        return meta.get("origin", {})
    index = read_json(run / "ckpts/index.json", {})
    if name == "last.pt":
        last = index.get("last", {})
        ep = last.get("epoch", 0)
        qual = read_json(run / "qualitative" / f"{ep:04d}.json", {})
        scores = qual.get("scores", {})
        if (
            last.get("step") == read_json(run / "latest.json", {}).get("step")
            and read_json(run / "latest.json", {}).get("event") != "val"
        ):
            scores = {}
        return {**last, **scores}
    return next((v for v in index.get("best", []) if v["file"] == name), {})
