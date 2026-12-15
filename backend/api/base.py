from hashlib import sha256

from fastapi import APIRouter, Request

from engine.config import Entry, RunConfig
from engine.datasets.registry import list_entries
from engine.jobs import job_dir
from engine.models.scaffold import SCAFFOLD
from engine.store import home, read_json

from ..contracts import (
    Host,
    ImportState,
    JobState,
    LaunchJob,
    Preset,
    ProcessIdentity,
    QueueEntry,
    RunSummary,
    Session,
)
from ..services.hardware import stop_owned
from ..services.records import exists, record

router = APIRouter(prefix="/api")


@router.get("/session")
def session(request: Request) -> Session:
    s = request.app.state
    return Session(
        token=s.token,
        scaffold=SCAFFOLD,
        defaults=RunConfig(),
        boot_job=s.control.boot_job,
        workspace_key=sha256(str(home()).encode()).hexdigest()[:24],
    )


@router.get("/datasets")
def datasets() -> list[Entry]:
    return list_entries()


@router.get("/system")
def system(request: Request) -> Host:
    return request.app.state.monitor.read()


@router.post("/jobs")
def submit_job(request: Request, body: LaunchJob) -> JobState:
    return request.app.state.control.submit_job(body.task, body.trust_code)


@router.get("/jobs/{jid}")
def job(request: Request, jid: str) -> JobState:
    return request.app.state.control.job(jid)


@router.post("/presets")
def preset(request: Request, body: Preset) -> Preset:
    request.app.state.control.db.put("presets", body.name, body.model_dump(mode="json"))
    return body


@router.get("/presets")
def presets(request: Request) -> list[Preset]:
    return [Preset.model_validate(v) for v in request.app.state.control.db.all("presets").values()]


@router.post("/validate")
def validate(body: RunConfig) -> RunConfig:
    return body


@router.get("/imports")
def imports(request: Request) -> list[ImportState]:
    control = request.app.state.control
    result = []
    for jid, meta in sorted(control.db.all("jobs").items(), key=lambda x: -x[1]["queued"]):
        if meta["kind"] == "import":
            data = read_json(job_dir(jid) / "request.json", {})
            if data.get("source"):
                result.append(ImportState(job=control.job(jid), source=data["source"]))
            if len(result) >= 20:
                break
    return result


@router.post("/jobs/{jid}/cancel")
def cancel(request: Request, jid: str) -> JobState:
    return request.app.state.control.cancel_job(jid)


@router.post("/system/workers/{rid}/stop")
def stop(request: Request, rid: str, body: ProcessIdentity) -> RunSummary:
    stop_owned(request.app.state.control, rid, body)
    return record(exists(rid))


@router.get("/training-queue")
def training_queue(request: Request) -> list[QueueEntry]:
    return request.app.state.control.queue_view()


@router.post("/training-queue/{rid}/remove")
def remove_waiting_run(request: Request, rid: str) -> list[QueueEntry]:
    control = request.app.state.control
    control.remove_waiting(rid)
    return control.queue_view()
