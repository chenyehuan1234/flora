"""ImageFolder and semantic segmentation from YOLO/COCO polygons or box masks."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from .records import safe_file

IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif", ".gif"}


def file_list(root):
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGES
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


def coco(root, src, track):
    track(src)
    info = json.loads(src.read_text(encoding="utf-8"))
    names = {x["id"]: str(x["name"]) for x in info["categories"]}
    by_image = defaultdict(list)
    for obj in info["annotations"]:
        polygons = obj.get("segmentation")
        if isinstance(polygons, list) and polygons:
            shapes = [{"poly": p, "class": names[obj["category_id"]]} for p in polygons]
        elif "bbox" in obj:
            shapes = [{"box": obj["bbox"], "class": names[obj["category_id"]]}]
        else:
            raise ValueError("COCO import requires polygon or bounding-box annotations")
        by_image[obj["image_id"]].extend(shapes)
    for image in info["images"]:
        name = image["file_name"]
        candidates = [
            root / name,
            root / "images" / name,
            root / "train" / name,
            root / "train2017" / name,
            root / "val2017" / name,
        ]
        found = next((p for p in candidates if p.is_file()), candidates[0])
        yield found, by_image[image["id"]]


def yolo(path, root, size, track):
    parts = path.relative_to(root).parts
    i = parts.index("images")
    label = root.joinpath(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
    if not label.is_file():
        return []
    track(label)
    w, h = size
    annotations = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, *nums = line.split()
        cls = str(int(name))
        args = list(map(float, nums))
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in args):
            raise ValueError("Expected normalized coordinates")
        if len(args) == 4:
            x, y, a, b = args
            annotations.append({"class": cls, "box": [(x - a / 2) * w, (y - b / 2) * h, a * w, b * h]})
        elif len(args) >= 6 and len(args) % 2 == 0:
            annotations.append(
                {"class": cls, "poly": [n * (w if i % 2 == 0 else h) for i, n in enumerate(args)]}
            )
        else:
            raise ValueError("Expected box or polygon")
    return annotations


def mask_for(size, ann, classes):
    mask = Image.new("I", size)
    draw = ImageDraw.Draw(mask)
    for obj in ann:
        color = classes.index(obj["class"])
        if "poly" in obj:
            poly = obj["poly"]
            if len(poly) < 6 or len(poly) % 2:
                raise ValueError("Invalid polygon")
            draw.polygon(poly, fill=color)
        else:
            x, y, w, h = obj["box"]
            if not (w > 0 and h > 0):
                raise ValueError("Invalid bounding box")
            draw.rectangle(
                (math.floor(x), math.floor(y), math.ceil(x + w) - 1, math.ceil(y + h) - 1), fill=color
            )
    return mask


def image_rows(root, source, track, stats):
    coco_paths = [
        root / "annotations.json",
        root / "_annotations.coco.json",
        *sorted(root.glob("annotations/*.json")),
    ]
    specific = Path(source.location).expanduser().resolve()
    if specific.is_file() and specific.suffix.lower() == ".json":
        coco_paths.insert(0, specific)
    path = next((p for p in coco_paths if p.is_file()), None)
    is_yolo = (root / "labels").is_dir() or any(root.glob("*/labels"))
    is_seg = source.task == "segmentation"
    if is_seg and not (path or is_yolo):
        raise ValueError("Segmentation requires COCO annotations or YOLO images/labels directories")
    stats["format"] = "COCO" if path else "YOLO" if is_yolo else "ImageFolder"
    if path or is_yolo:
        stats["annotation_policy"] = (
            "Polygons; bounding boxes are filled rectangles, not ground-truth pixel contours."
            if is_seg
            else "First annotated class per image; unlabelled images are background."
        )
    pairs = coco(root, path, track) if path else ((f, []) for f in file_list(root))
    for f, ann in pairs:
        try:
            if not f.is_file():
                stats["missing"] += 1
                continue
            f = safe_file(root, f)
            with Image.open(f) as img:
                img.load()
                size = img.size
            if is_yolo and not path:
                ann = yolo(f, root, size, track)
            if is_seg:
                mask_for(size, ann, ["(background)"] + list({x["class"] for x in ann}))
            if path or is_yolo:
                label = ann[0]["class"] if ann else "(background)"
            else:
                label = f.parent.name
            track(f)
            yield {"file": f.relative_to(root).as_posix(), "objects": ann}, label, size
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            stats["corrupt"] += 1
