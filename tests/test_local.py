import json

import pytest
from PIL import Image

from engine.config import Augment, RunConfig, Source
from engine.jobs import Task, execute
from engine.results import Preview
from engine.store import checked_config, data_dir, read_json, snapshot


def source(path, **kw):
    return Source(provider="local", location=str(path), name=path.stem, **kw)


def import_data(src):
    from engine.datasets.acquire import acquire

    return acquire(src)


def make_images(root, n=12):
    for i in range(n):
        f = root / f"iris{i % 2}" / f"{i}.png"
        f.parent.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (12 + i, 14), (160, 10, i)).save(f)


def test_imagefolder(workspace, tmp_path):
    path = tmp_path / "photos"
    make_images(path)
    (path / "iris1/invalid.png").write_bytes(b"not an image")
    entry = import_data(source(path))
    assert entry.count == 12 and entry.stats["corrupt"] == 1
    assert entry.classes == ["iris0", "iris1"]
    assert entry.id == import_data(source(path)).id
    assert not list(data_dir(entry.id).rglob("*.png"))
    cfg = RunConfig(dataset=entry.id, augment=Augment(size=12, channels=3, flip=True, rand_augment=True))
    p = Preview.model_validate(execute(Task(kind="preview", config=cfg, limit=2)))
    assert p.total == 12 and len(p.items) == 2 and p.items[0].shape == [3, 12, 12]
    assert p.items[0].original.startswith("data:image/png;")
    run = snapshot(cfg)
    checked_config(run)
    Image.new("RGB", (12, 14), (17, 3, 1)).save(path / "iris0/0.png")
    with pytest.raises(ValueError, match="changed"):
        checked_config(run)
    assert entry.version != import_data(source(path)).version


@pytest.mark.parametrize("fmt", ["csv", "jsonl", "parquet"])
def test_tables(workspace, tmp_path, fmt):
    from engine.datasets.pipeline import samples

    path = tmp_path / ("points." + fmt)
    rows = [{"a": float(i), "b": float(i % 3), "label": i % 2} for i in range(16)]
    if fmt == "csv":
        path.write_text("a,b,label\n" + "".join(f"{i},{i % 3},{i % 2}\n" for i in range(16)) + "2,,1\n")
    elif fmt == "jsonl":
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    else:
        pa = pytest.importorskip("pyarrow")
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)
    entry = import_data(source(path))
    assert entry.kind == "tabular" and entry.features == ["a", "b"] and entry.count == 16
    if fmt == "csv":
        assert entry.stats["missing"] == 1
    x, y = samples(RunConfig(dataset=entry.id), "all")[7]
    assert x.tolist() == [7.0, 1.0] and int(y) == 1


def test_jsonl_text_and_hook(workspace, tmp_path):
    from engine.datasets.pipeline import samples

    path = tmp_path / "letters.jsonl"
    path.write_text(
        "".join(json.dumps({"text": "花" + str(i), "label": i % 3}) + "\n" for i in range(30)) + "???\n",
        encoding="utf-8",
    )
    entry = import_data(source(path))
    assert entry.kind == "text" and entry.stats["corrupt"] == 1 and entry.classes == ["0", "1", "2"]
    hook = "def transform(x,y,index,training):\n    return x+int(training), y"
    cfg = RunConfig(dataset=entry.id, augment=Augment(length=6, hook=hook))
    assert (
        samples(cfg, "all", training=True)[0][0] == samples(cfg, "all", training=False)[0][0] + 1
    ).all()
    p = Preview.model_validate(execute(Task(kind="preview", config=cfg)))
    assert p.items[0].original == "花0"


@pytest.mark.parametrize("coco", [True, False])
def test_annotations(workspace, tmp_path, coco):
    from engine.datasets.pipeline import samples

    root = tmp_path / "labels-test"
    (root / "images").mkdir(parents=True)
    images = []
    anns = []
    for i in range(12):
        Image.new("RGB", (32, 32), (40, 40, 50)).save(root / f"images/{i}.png")
        images.append({"id": i, "file_name": f"{i}.png"})
        anns.append({"id": i, "image_id": i, "category_id": 2, "bbox": [8, 8, 16, 16]})
    if coco:
        (root / "annotations.json").write_text(
            json.dumps({"categories": [{"id": 2, "name": "bud"}], "images": images, "annotations": anns})
        )
    else:
        (root / "labels").mkdir()
        for i in range(12):
            (root / f"labels/{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    entry = import_data(source(root, task="segmentation"))
    assert entry.kind == "segmentation" and len(entry.classes) == 2
    cfg = RunConfig(dataset=entry.id, augment=Augment(size=32))
    x, y = samples(cfg, "train")[0]
    assert list(y.shape) == [32, 32] and y[16, 16] == 1 and y[0, 0] == 0
    assert int(y.sum()) == 256


def test_refuse_outside_paths(workspace, tmp_path):
    root = tmp_path / "public"
    root.mkdir()
    Image.new("RGB", (16, 16)).save(tmp_path / "private.png")
    (root / "rows.csv").write_text("image,label\n" + "../private.png,0\n" * 8)
    with pytest.raises(ValueError):
        import_data(source(root / "rows.csv"))


def test_locked_split(workspace, tmp_path):
    path = tmp_path / "photos"
    make_images(path, 60)
    a = import_data(source(path))
    b = import_data(source(path, seed=75))
    assert a.id != b.id
    assert read_json(data_dir(a.id) / "split.json") != read_json(data_dir(b.id) / "split.json")


def test_parquet_sparse_reads_reuse_group(workspace, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from engine.datasets.records import read_row

    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"n": list(range(4096))}), path, row_group_size=4096)
    loads = []
    original = pq.ParquetFile

    def opened(p):
        loads.append(p)
        return original(p)

    monkeypatch.setattr(pq, "ParquetFile", opened)
    for i in (1051, 12, 4095, 3375, 420, 915, 2755):
        assert read_row(path, {"group": 0, "index": i}, ["n"], "v1") == {"n": i}
    assert len(loads) == 1
    read_row(path, {"group": 0, "index": 0}, ["n"], "v2")
    assert len(loads) == 2
