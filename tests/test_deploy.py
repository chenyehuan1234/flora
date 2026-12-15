import pytest

from engine.config import Augment, Recipe, RunConfig
from engine.core.trainer import train
from engine.jobs import Task, execute
from engine.results import Benchmark, ExportResult
from engine.store import digest, read_json, snapshot


@pytest.fixture
def trained(workspace):
    run = snapshot(
        RunConfig(model=Recipe(lora_rank=2), epochs=1, batch_size=128, augment=Augment(size=8))
    )
    train(run)
    return run


@pytest.mark.parametrize("format", ["onnx", "torchscript", "safetensors"])
def test_reload_batch_parity(trained, format):
    result = ExportResult.model_validate(execute(Task(kind="export", run=trained.name, format=format)))
    assert result.checked_batches == [1, 2] and result.verified and result.max_diff < 1e-4
    file = trained / "exports" / result.filename
    assert result.bytes == file.stat().st_size and result.sha256 == digest(file)
    assert read_json(file.with_name(file.name + ".json"))["origin"]["epoch"] == 1
    if format == "safetensors":
        original = execute(Task(kind="predict", run=trained.name, sample=0))
        portable = execute(Task(kind="predict", run=trained.name, sample=0, weight=result.filename))
        assert original["scores"] == portable["scores"]


def test_benchmark_warm(trained):
    result = Benchmark.model_validate(
        execute(Task(kind="benchmark", run=trained.name, batches=[1, 4, 8], iterations=5))
    )
    assert [r.batch for r in result.rows] == [1, 4, 8] and result.iterations == 5 and result.warmup > 0
    assert all(r.samples_s > 0 and r.p95_ms >= r.median_ms > 0 for r in result.rows)
    with pytest.raises(ValueError):
        execute(Task(kind="benchmark", run=trained.name, batches=[65536]))


def test_export_route(trained):
    from fastapi.testclient import TestClient

    from backend.app import create_app

    name = next((trained / "ckpts").glob("best-*.safetensors")).name
    result = execute(Task(kind="export", run=trained.name, weight=name, format="onnx"))
    with TestClient(create_app(), base_url="http://127.0.0.1") as c:
        prefix = f"/api/weights/{trained.name}/export/"
        assert (
            c.get(prefix + result["filename"]).content
            == (trained / "exports" / result["filename"]).read_bytes()
        )
        assert not c.get(prefix + "config.yaml").is_success
        assert not c.get(prefix + "export-last.py").is_success
