from __future__ import annotations

from typing import Literal

from pydantic import Field

from engine.config import (
    Contract,
    Entry,
    Identifier,
    Metric,
    Name,
    ProcessState,
    RunConfig,
    Source,
    WeightName,
)
from engine.jobs import Task
from engine.results import (
    Benchmark,
    Catalog,
    Embedding,
    Evaluation,
    ExportResult,
    Prediction,
    Preview,
    RemotePlan,
    Report,
)


class Session(Contract):
    token: str
    defaults: RunConfig
    scaffold: str
    boot_job: str | None = None
    workspace_key: str | None = None


class Start(Contract):
    config: RunConfig
    trust_code: bool = False
    confirm_remote: bool = False


class LaunchJob(Contract):
    task: Task
    trust_code: bool = False


class Preset(Contract):
    name: Name
    config: RunConfig


class RunSummary(Contract):
    id: Identifier
    name: str
    created: float
    dataset: str
    model: str
    backend: str
    state: ProcessState
    latest: Metric | None = None
    resumable: bool = False
    history: list[float] = Field(default_factory=list)


RunArtifact = Literal[
    "config.yaml",
    "model.py",
    "dataset_hook.py",
    "engine-source.zip",
    "metrics.jsonl",
    "train.log",
    "split.json",
    "dataset.json",
    "environment.json",
    "resume-environment.json",
    "provider.json",
    "snapshot.json",
]


class RunDetail(RunSummary):
    config: RunConfig
    snapshot: dict
    code: str
    artifacts: list[str]
    files: list[RunArtifact]


class Progress(Contract):
    fraction: float | None = Field(None, ge=0, le=1)
    detail: str = ""


class Failure(Contract):
    type: str
    message: str
    traceback: str


class JobState(Contract):
    id: Identifier
    state: ProcessState
    kind: str
    progress: Progress
    result: (
        Entry
        | Preview
        | Report
        | Catalog
        | Embedding
        | Prediction
        | Evaluation
        | RemotePlan
        | ExportResult
        | Benchmark
        | None
    ) = None
    error: Failure | None = None


class ImportState(Contract):
    job: JobState
    source: Source


class LogPage(Contract):
    cursor: int
    lines: list[str]
    more: bool = False


class LogEvent(Contract):
    metrics: list[Metric]
    metric_cursor: int
    log: LogPage
    state: ProcessState
    reset: bool = False


class QueueEntry(Contract):
    id: str
    name: str
    active: bool
    position: int | None = None


class ProcessIdentity(Contract):
    pid: int = Field(gt=0)
    created: float


class Worker(ProcessIdentity):
    run: Identifier
    command: str
    recovered: bool
    status: str


class GpuProcess(Contract):
    pid: int
    command: str
    memory: int | None = None


class Disk(Contract):
    name: str
    free: int
    total: int
    warning: bool


class GPU(Contract):
    index: int
    name: str
    memory: int | None = None
    capacity: int | None = None
    load: int | None = None
    temperature: int | None = None
    watts: float | None = None
    limit: float | None = None
    fan: int | None = None
    rx: int | None = None
    tx: int | None = None
    processes: list[GpuProcess] = Field(default_factory=list)


class Host(Contract):
    timestamp: float
    cpu: list[float]
    memory: float
    memory_used: int
    memory_total: int
    swap: float
    swap_used: int
    swap_total: int
    down: float
    up: float
    iops: float
    disk: list[Disk]
    workers: list[Worker]
    gpus: list[GPU]
    running: int
    queued: int
    diagnosis: str


class Annotation(Contract):
    star: bool = False
    archived: bool = False
    note: str = Field("", max_length=4000)


class Weight(Contract):
    run: Identifier
    file: WeightName
    name: str
    model: str
    dataset: str
    kind: str
    version: str
    epoch: int
    step: int
    loss: float | None = None
    accuracy: float | None = None
    bytes: int
    updated: float
    trusted_code: bool
    annotation: Annotation
