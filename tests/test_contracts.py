import pytest
from pydantic import ValidationError

from engine.config import Augment, Recipe, RunConfig, Source
from engine.runners.base import BaseRunner


@pytest.mark.parametrize(
    "changes",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"dataset": "../workspace"},
        {"unknown": True},
        {"lr": float("nan")},
        {"amp": "fp32"},
        {"input_shape": [3, 0, 1]},
        {"workers": -1},
        {"clip": -0.2},
    ],
)
def test_invalid_run(changes):
    with pytest.raises(ValidationError):
        RunConfig(**changes)


def test_cross_fields():
    with pytest.raises(ValidationError):
        Source(ratios=(0.6, 0.2, 0.1))
    with pytest.raises(ValidationError):
        Recipe(provider="custom")
    with pytest.raises(ValidationError):
        Augment(size=-2)
    with pytest.raises(TypeError):
        BaseRunner()


def test_strict_config_roundtrip():
    config = RunConfig()
    assert RunConfig.model_validate_json(config.model_dump_json()) == config
    assert config.backend.kind == "local" and config.dataset == "digits"
