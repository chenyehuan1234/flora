"""Adaptive search coordinated by the same single-capacity lane as manual launches."""

from __future__ import annotations

import math
import random
import time

from engine.config import RunConfig
from engine.store import new_id, read_json, run_dir

from ..contracts import Start
from ..sweep_types import Sweep, SweepRequest, Trial


def fixed(req: SweepRequest, i: int):
    axes = req.axes
    size = math.prod(len(v) for v in axes.values())
    index = random.Random(req.seed).sample(range(size), req.count())[i] if req.method == "random" else i
    result = {}
    for k, values in reversed(list(axes.items())):
        index, digit = divmod(index, len(values))
        result[k] = values[digit]
    return result


def suggest(req, history):
    if req.method != "optuna":
        return fixed(req, len(history))
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # SQLite's trial list is authoritative. Rebuild the TPE model after controller restart.
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=(req.seed + len(history)) % (2**32), n_startup_trials=1),
    )
    domains = {k: optuna.distributions.CategoricalDistribution(v) for k, v in req.axes.items()}
    for row in history:
        if row.loss is not None:
            study.add_trial(
                optuna.trial.create_trial(params=row.values, distributions=domains, value=row.loss)
            )
    trial = study.ask()
    return {k: trial.suggest_categorical(k, v) for k, v in req.axes.items()}


class Search:
    def __init__(self, controller):
        self.controller = controller
        self.db = controller.db
        self.tracking = {
            k for k, row in self.db.all("sweeps").items() if row["status"] in ("running", "paused")
        }
        self.last = 0

    def save(self, group):
        self.db.put("sweeps", group.id, group.model_dump(mode="json"))
        if group.status not in ("running", "paused"):
            self.tracking.discard(group.id)

    def start(self, request: SweepRequest):
        from .queue import authorize

        authorize(request.config, request.trust_code)
        if request.config.backend.kind != "local" and not request.confirm_remote:
            raise ValueError("Confirm remote data transfer and all trial costs before launching")
        with self.controller.lock:
            group = Sweep(
                id=new_id("s"),
                name=request.config.name,
                method=request.method,
                count=request.count(),
                created=time.time(),
            )
            self.db.put("sweep-input", group.id, request.model_dump(mode="json"))
            self.save(group)
            self.tracking.add(group.id)
            return group

    def list(self):
        return sorted(
            [Sweep.model_validate(s) for s in self.db.all("sweeps").values()], key=lambda s: -s.created
        )

    def stop(self, key):
        with self.controller.lock:
            data = self.db.get("sweeps", key)
            if not data:
                raise FileNotFoundError("Sweep not found")
            s = Sweep.model_validate(data)
            if s.status in ("running", "paused"):
                s.status = "stopped"
                s.message = "No further trials. Manage any submitted run separately."
                self.save(s)
            return s

    def advance(self, s: Sweep):
        if s.trials:
            trial = s.trials[-1]
            run = run_dir(trial.run)
            current = read_json(run / "state.json", {}).get("status")
            if not current:
                raise ValueError("Last trial directory unavailable; no automatic retry")
            if current != trial.status:
                trial.status = current
                s.status = "paused" if current == "paused" else "running"
                self.save(s)
            if current in {"paused", "running", "queued", "pausing"}:
                return
            if current != "completed":
                raise ValueError(
                    f"Trial {trial.number} {current}. Resolve it before starting another sweep."
                )
            latest = read_json(run / "latest.json")
            if not latest or latest["event"] != "val":
                raise ValueError("Missing validation objective")
            trial.loss = latest["loss"]
            if len(s.trials) == s.count:
                s.status = "completed"
                self.save(s)
                return
        request = SweepRequest.model_validate(self.db.get("sweep-input", s.id))
        values = suggest(request, s.trials)
        number = len(s.trials) + 1
        config = RunConfig.model_validate(
            {**request.config.model_dump(), **values, "name": f"{s.name[:86]} · {number:02}"}
        )
        rid = s.id + f"-t{number:02}"
        # Persist the intent before launch, so a controller crash never silently re-submits.
        s.trials.append(Trial(number=number, run=rid, values=values))
        self.save(s)
        self.controller.submit(
            Start(config=config, trust_code=request.trust_code, confirm_remote=request.confirm_remote),
            meta={"sweep": s.id},
            run_id=rid,
        )

    def tick(self):
        if not self.tracking or time.monotonic() - self.last < 0.4:
            return
        self.last = time.monotonic()
        for key in sorted(self.tracking):
            s = Sweep.model_validate(self.db.get("sweeps", key))
            try:
                self.advance(s)
            except Exception as exc:
                s.status = "failed"
                s.message = str(exc)[:500]
                self.save(s)
