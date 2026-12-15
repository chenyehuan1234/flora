import pytest

from engine.config import Recipe, RunConfig
from engine.core.dryrun import inspect_model
from engine.models.scaffold import SCAFFOLD


def test_dry_run(workspace):
    result = inspect_model(RunConfig(model=Recipe(provider="custom", code=SCAFFOLD)))
    assert result["params"] == result["trainable"] > 0
    assert result["macs"] > 0 and result["output"] == [2, 10] and result["layers"]
    assert result["estimated_bytes"] > 0


def test_local_error(workspace):
    code = SCAFFOLD.replace("nn.Linear(32 *", "nn.Linear(31 *")
    with pytest.raises(RuntimeError, match="mat1 and mat2"):
        inspect_model(RunConfig(model=Recipe(provider="custom", code=code)))


def test_bad_shape_before_allocation(workspace):
    with pytest.raises(ValueError, match="budget"):
        inspect_model(RunConfig(input_shape=[3, 10000, 10000]))


def test_lora_dry_run_keeps_spatial_layers(workspace):
    base = inspect_model(RunConfig())
    adapted = inspect_model(RunConfig(model=Recipe(lora_rank=2)))
    assert adapted["macs"] == base["macs"]
    assert [v["name"] for v in adapted["layers"]] == [v["name"] for v in base["layers"]]
    assert adapted["params"] > base["params"] > adapted["trainable"] > 0
