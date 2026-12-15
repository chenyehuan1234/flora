from engine.config import Augment, RunConfig
from engine.datasets.inspector import preview
from engine.datasets.registry import ensure_digits
from engine.store import data_dir, read_json


def test_preview_partition_uses_global_ids_and_no_eval_augmentation(workspace):
    entry = ensure_digits()
    split = read_json(data_dir(entry.id) / "split.json")
    cfg = RunConfig(augment=Augment(flip=True))
    for part in ("train", "val", "test"):
        result = preview(cfg, 1, 5, part)
        assert [row["index"] for row in result["items"]] == split[part][1:6]
        assert result["total"] == len(split[part])
    val = preview(cfg, 1, 5, "val")
    assert val == preview(cfg.model_copy(update={"seed": cfg.seed + 42}), 1, 5, "val")
