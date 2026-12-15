from fastapi import APIRouter, Request

from ..sweep_types import Sweep, SweepRequest

router = APIRouter(prefix="/api/sweeps")


@router.post("")
def submit(request: Request, body: SweepRequest) -> Sweep:
    return request.app.state.control.search.start(body)


@router.get("")
def list_sweeps(request: Request) -> list[Sweep]:
    return request.app.state.control.search.list()


@router.post("/{sid}/stop")
def stop(request: Request, sid: str) -> Sweep:
    return request.app.state.control.search.stop(sid)
