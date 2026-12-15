"""A bounded search space: numeric and named training knobs, never Python expressions."""

from __future__ import annotations

from math import prod
from typing import Literal

from pydantic import Field, model_validator

from engine.config import Contract, Identifier, RunConfig

from .contracts import Start

Parameter = Literal[
    "lr",
    "batch_size",
    "seed",
    "optimizer",
    "scheduler",
    "epochs",
    "amp",
    "weight_decay",
    "ema",
    "clip",
    "accumulate",
    "workers",
    "patience",
]
Value = int | float | str


class SweepRequest(Start):
    method: Literal["grid", "random", "optuna"] = "grid"
    axes: dict[Parameter, list[Value]] = Field(min_length=1, max_length=8)
    trials: int = Field(8, ge=1, le=64)
    seed: int = Field(42, ge=0, lt=2**32)

    @model_validator(mode="after")
    def check_axes(self):
        cfg = self.config.model_dump()
        if prod(len(values) for values in self.axes.values()) > 2**32:
            raise ValueError("Search space exceeds 2^32 combinations")
        for key, values in self.axes.items():
            if not 1 <= len(values) <= 64:
                raise ValueError("Each axis needs 1 to 64 choices")
            typed = [getattr(RunConfig.model_validate({**cfg, key: v}), key) for v in values]
            if len(set(typed)) != len(values):
                raise ValueError(f"Duplicate values on {key}")
            self.axes[key] = typed
        return self

    def count(self):
        return (
            self.trials
            if self.method == "optuna"
            else min(self.trials, prod(len(v) for v in self.axes.values()))
        )


class Trial(Contract):
    run: Identifier
    values: dict[Parameter, Value]
    number: int
    loss: float | None = None
    status: str = "queued"


class Sweep(Contract):
    id: Identifier
    name: str
    method: str
    created: float
    count: int
    trials: list[Trial] = Field(default_factory=list)
    status: Literal["running", "paused", "completed", "stopped", "failed"] = "running"
    message: str = ""
