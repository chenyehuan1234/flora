"""Typed result payloads shared by engine jobs, API, and generated clients."""

from .config import Contract


class PreviewItem(Contract):
    index: int
    label: str
    shape: list[int]
    original: str
    transformed: str
    mask: str | None = None
    minimum: float
    maximum: float


class Preview(Contract):
    items: list[PreviewItem]
    total: int
    offset: int


class Layer(Contract):
    name: str
    type: str
    shape: list[int]
    params: int


class Report(Contract):
    input: list[int]
    output: list[int]
    params: int
    trainable: int
    layers: list[Layer]
    macs: int
    flops: int
    estimated_bytes: int
    note: str


class Catalog(Contract):
    models: list[str]
    total: int
    provider: str


class Embedding(Contract):
    method: str
    note: str
    points: list[tuple[float, float, int, int]]
    total: int


class Prediction(Contract):
    label: str
    confidence: float
    scores: list[tuple[str, float]]
    elapsed_ms: float
    sample: int | None = None
    expected: str | None = None
    image: str | None = None
    text: str | None = None
    heatmap: str | None = None
    overlay: str | None = None
    note: str = ""


class BadCase(Contract):
    sample: int
    loss: float
    confidence: float
    expected: str
    prediction: str


class Evaluation(Contract):
    count: int
    accuracy: float
    loss: float
    f1: float
    miou: float
    confusion: list[list[int]]
    labels: list[str]
    roc: list[tuple[float, float]]
    pr: list[tuple[float, float]]
    auroc: float | None
    average_precision: float | None
    highest_loss: list[BadCase]
    confident_errors: list[BadCase]
    note: str
    matrix_file: str | None = None


class Example(Contract):
    image: str | None = None
    text: str | None = None
    truth: str | None = None
    prediction: str | None = None
    truth_mask: str | None = None
    prediction_mask: str | None = None
    generated: str | None = None


class Qualitative(Contract):
    epoch: int
    examples: list[Example]
    confusion: list[list[int]]
    labels: list[str]
    scores: dict[str, float]


class RemotePlan(Contract):
    backend: str
    destination: str
    memory_gpu: str
    duration_s: int
    hourly_usd: float | None
    estimate_usd: float | None
    files: int
    bytes: int
    scope: str
    notice: str
    pricing_source: str | None = None


class ExportResult(Contract):
    filename: str
    sha256: str
    bytes: int
    source: str
    format: str
    max_diff: float
    verified: bool
    checked_batches: list[int]
    note: str


class BenchRow(Contract):
    batch: int
    median_ms: float
    p95_ms: float
    samples_s: float
    peak_bytes: int | None = None


class Benchmark(Contract):
    device: str
    warmup: int
    iterations: int
    rows: list[BenchRow]
    note: str
