"""Validated contracts shared by the standalone engine and the HTTP layer.
Importing this module must not import torch, datasets, FastAPI or platform SDKs.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")]
WeightName = Annotated[
    str, Field(pattern=r"^(last\.pt|best-[0-9]+\.safetensors|export-(last|best-[0-9]+)\.safetensors)$")
]
Name = Annotated[str, Field(min_length=1, max_length=100)]
Code = Annotated[str, Field(max_length=200_000)]
Dimension = Annotated[int, Field(ge=1, le=65536)]
Shape = Annotated[list[Dimension], Field(min_length=1, max_length=5)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)


class Source(Contract):
    name: Name = "Digits"
    provider: Literal["builtin", "local", "huggingface", "torchvision", "kaggle"] = "builtin"
    location: str = "digits"
    label: str = "label"
    text: str = "text"
    image: str = "image"
    features: list[str] = Field(default_factory=list)
    subset: str | None = None
    revision: str | None = None
    split: str = "train"
    seed: int = Field(42, ge=0, lt=2**32)
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    stratified: bool = True
    split_column: Annotated[str, Field(min_length=1, max_length=100)] | None = None
    split_id_column: Annotated[str, Field(min_length=1, max_length=100)] | None = None
    holdout_validation: Annotated[float, Field(gt=0, lt=1)] | None = None
    task: Literal["classification", "segmentation"] = "classification"

    @model_validator(mode="after")
    def consistent(self):
        if not self.location.strip() or min(self.ratios) <= 0 or abs(sum(self.ratios) - 1) > 1e-6:
            raise ValueError("Provide a location and three positive ratios summing to 1")
        if self.split_column:
            if self.provider != "local" or self.task != "classification":
                raise ValueError(
                    "Fixed splits require a local CSV, JSONL or Parquet classification table"
                )
            reserved = {self.label, self.text, self.image, *self.features}
            if (
                not self.split_column.strip()
                or self.split_column in reserved
                or self.split_id_column == self.split_column
                or self.split_id_column is not None
                and (not self.split_id_column.strip() or self.split_id_column in reserved)
            ):
                raise ValueError(
                    "Split and row ID columns must differ from the model input and label columns"
                )
        elif self.holdout_validation is not None or self.split_id_column is not None:
            raise ValueError("A split column is required for fixed-split options")
        return self


class Augment(Contract):
    size: int = Field(28, ge=4, le=2048)
    channels: Literal[1, 3] = 1
    normalize: bool = True
    mean: list[float] = Field(default_factory=lambda: [0.5], min_length=1, max_length=3)
    std: list[float] = Field(default_factory=lambda: [0.5], min_length=1, max_length=3)
    rand_augment: bool = False
    flip: bool = False
    tokenizer: str = "byte"
    length: int = Field(64, ge=2, le=4096)
    hook: Code = ""

    @model_validator(mode="after")
    def consistent(self):
        if any(len(s) not in (1, self.channels) for s in (self.mean, self.std)) or min(self.std) <= 0:
            raise ValueError("Use positive std and one value per channel, or a shared value")
        return self


class Recipe(Contract):
    provider: Literal["native", "custom", "timm", "torchvision", "transformers"] = "native"
    name: Name = "PetalNet"
    code: Code = ""
    pretrained: bool = False
    freeze_backbone: bool = False
    lora_rank: int = Field(0, ge=0, le=128)
    classes: int | None = Field(None, ge=2, le=65536)

    @model_validator(mode="after")
    def consistent(self):
        if self.provider == "custom" and not self.code.strip():
            raise ValueError("Custom models must define class Model(nn.Module)")
        return self


class Compute(Contract):
    kind: Literal["local", "modal", "ssh"] = "local"
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    gpu: Literal["T4", "L4", "A10G", "A100", "H100"] = "T4"
    timeout: int = Field(3600, ge=60, le=86400)
    hourly_rate: float | None = Field(None, gt=0)
    ssh_host: str = Field("", max_length=253, pattern=r"^[a-zA-Z0-9.:-]*$")
    ssh_port: int = Field(22, ge=1, le=65535)
    ssh_user: str = Field("", max_length=80, pattern=r"^[a-zA-Z0-9._-]*$")
    ssh_python: str = Field("python3", max_length=512, pattern=r"^[/a-zA-Z0-9_][a-zA-Z0-9_./+-]*$")

    @model_validator(mode="after")
    def consistent(self):
        if self.kind == "ssh" and not self.ssh_host.strip():
            raise ValueError("SSH host required")
        return self


class RunConfig(Contract):
    name: Name = "Iris 01"
    dataset: Identifier = "digits"
    model: Recipe = Field(default_factory=Recipe)
    augment: Augment = Field(default_factory=Augment)
    input_shape: Shape | None = None
    loss: Literal["cross_entropy", "nll", "mse", "custom"] = "cross_entropy"
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    scheduler: Literal["cosine", "step", "none"] = "cosine"
    lr: float = Field(0.003, gt=0, le=100)
    weight_decay: float = Field(0.001, ge=0)
    epochs: int = Field(4, ge=1, le=100000)
    batch_size: int = Field(64, ge=1, le=65536)
    workers: int = Field(0, ge=0, le=64)
    seed: int = Field(42, ge=0, lt=2**32)
    deterministic: bool = True
    amp: Literal["off", "bf16", "fp16"] = "off"
    accumulate: int = Field(1, ge=1, le=1024)
    clip: float = Field(1.0, ge=0)
    compile: bool = False
    ema: float = Field(0.0, ge=0, lt=1)
    best_k: int = Field(1, ge=1, le=20)
    checkpoint_steps: int = Field(100, ge=1)
    patience: int = Field(0, ge=0)
    backend: Compute = Field(default_factory=Compute)

    @model_validator(mode="after")
    def consistent(self):
        if self.loss == "custom" and self.model.provider != "custom":
            raise ValueError("Custom loss requires Model.compute_loss(logits, targets)")
        return self


class Entry(Contract):
    id: Identifier
    name: str
    version: str
    count: int
    classes: list[str]
    kind: Literal["image", "text", "tabular", "segmentation"]
    splits: dict[str, int]
    source: Source
    features: list[str] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)


class Metric(Contract):
    event: Literal["train", "val"]
    epoch: int
    step: int
    total_steps: int
    timestamp: float
    loss: float
    accuracy: float
    lr: float
    grad_norm: float | None = None
    throughput: float | None = None
    f1: float | None = None
    miou: float | None = None


class ProcessState(Contract):
    status: Literal[
        "queued", "running", "pausing", "paused", "stopped", "completed", "failed", "interrupted"
    ]
    message: str = ""
    started: float | None = None
    updated: float
    pid: int | None = None
    step: int = 0
    epoch: int = 0
