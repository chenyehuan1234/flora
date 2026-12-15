from typing import Annotated

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import Field

from engine.config import WeightName
from engine.export.assets import asset, stamp
from engine.export.evaluation_cache import find
from engine.results import Evaluation
from engine.store import home, read_config, read_json

from ..contracts import Annotation, Weight
from ..services.records import exists

ExportName = Annotated[str, Field(pattern=r"^export-(last|best-[0-9]+)\.(onnx|ts|safetensors)$")]

router = APIRouter(prefix="/api/weights")


@router.get("")
def weights(request: Request) -> list[Weight]:
    annotations = request.app.state.control.db.all("weights")
    assets = []
    for snap in (home() / "runs").glob("*/snapshot.json"):
        run = snap.parent
        if run.is_symlink() or snap.is_symlink():
            continue
        cfg = read_config(run / "config.yaml")
        dataset = read_json(run / "dataset.json")
        index = read_json(run / "ckpts/index.json", {})
        names = [v["file"] for v in index.get("best", [])]
        if index.get("last"):
            names.append("last.pt")
        names.extend(p.name for p in (run / "exports").glob("export-*.safetensors"))
        for name in names:
            try:
                f = asset(run, name)
                m = stamp(run, name)
                info = f.stat()
                assets.append(
                    Weight(
                        run=run.name,
                        file=name,
                        name=cfg.name,
                        model=cfg.model.name,
                        dataset=cfg.dataset,
                        kind=dataset["kind"],
                        version=dataset["version"],
                        epoch=m.get("epoch", 0),
                        step=m.get("step", 0),
                        loss=m.get("loss"),
                        accuracy=m.get("accuracy"),
                        bytes=info.st_size,
                        updated=info.st_mtime,
                        trusted_code=cfg.model.provider == "custom" or bool(cfg.augment.hook),
                        annotation=annotations.get(run.name + "/" + name, {}),
                    )
                )
            except (OSError, ValueError):
                continue
    return sorted(assets, key=lambda a: (a.annotation.star, a.updated), reverse=True)


@router.get("/{rid}/{name}")
def download(rid: str, name: WeightName):
    path = asset(exists(rid), name)
    return FileResponse(path, filename=f"{rid}-{name}", media_type="application/octet-stream")


@router.post("/{rid}/{name}")
def annotate(request: Request, rid: str, name: WeightName, body: Annotation) -> Annotation:
    asset(exists(rid), name)
    request.app.state.control.db.put("weights", rid + "/" + name, body.model_dump())
    return body


@router.get("/{rid}/export/{name}")
def exported(rid: str, name: ExportName):
    folder = exists(rid) / "exports"
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Export is not available")
    return FileResponse(path, filename=f"{rid}-{name}", media_type="application/octet-stream")


@router.get("/{rid}/{name}/evaluation")
def saved_evaluation(rid: str, name: WeightName) -> Evaluation | None:
    return find(exists(rid), name)
