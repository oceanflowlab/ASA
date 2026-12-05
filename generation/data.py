"""Small COCO reader, geometry utilities, and atomic JSON persistence."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def keyed_seed(seed, *keys):
    """Stable across processes, Python versions, skipped samples, and resume."""
    value = json.dumps([int(seed), *keys], separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % (2**63 - 1)


def adapt_selected(seed, image_id, variant):
    return random.Random(keyed_seed(seed, "adapt", str(image_id), variant)).random() < 0.2


def image_directory(data_root, dataset, split):
    root = Path(data_root) / dataset
    for suffix in ("JPEGImages", f"leftImg8bit/{split}", f"images/100k/{split}"):
        path = root / suffix
        if path.is_dir():
            return path
    raise FileNotFoundError(f"No image directory in {root}; set --source-images/--target-images")


def annotation_path(data_root, dataset, split):
    return Path(data_root) / dataset / "annotations" / f"{dataset}_{split}_cocostyle.json"


def resolve_image(root, file_name):
    root = Path(root).resolve()
    relative = Path(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Image file_name must be relative to its image directory: {file_name}")
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def clip_box(box, width, height):
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError(f"Invalid box: {box}")
    x1, y1, x2, y2 = map(float, box)
    x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
    y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Degenerate box: {box}")
    return [x1, y1, x2, y2]


class CocoDataset:
    def __init__(self, annotations, images, classes=None):
        self.path, self.root = Path(annotations), Path(images)
        self.coco = read_json(self.path)
        self.categories = self.coco["categories"]
        self.names = {int(c["id"]): c["name"] for c in self.categories}
        if len(self.names) != len(self.categories) or len(set(self.names.values())) != len(self.names):
            raise ValueError("Category IDs and names must be unique")
        self.images = [{**image, "width": int(image["width"]), "height": int(image["height"])}
                       for image in self.coco["images"]]
        if len({str(im["id"]) for im in self.images}) != len(self.images):
            raise ValueError("Duplicate image IDs")
        if len({im["file_name"] for im in self.images}) != len(self.images):
            raise ValueError("Duplicate image filenames")
        allowed = set(classes) if classes else set(self.names.values())
        self.objects = defaultdict(list)
        ids = {str(im["id"]) for im in self.images}
        for annotation in self.coco["annotations"]:
            if str(annotation["image_id"]) not in ids:
                raise ValueError("Annotation refers to missing image")
            category = int(annotation["category_id"])
            if category not in self.names:
                raise ValueError(f"Unknown category ID {category}")
            if self.names[category] not in allowed or annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
                continue
            self.objects[str(annotation["image_id"])].append(annotation)

    def boxes(self, image):
        width, height = int(image["width"]), int(image["height"])
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive")
        boxes, category_ids = [], []
        for annotation in self.objects[str(image["id"])]:
            x, y, w, h = map(float, annotation["bbox"])
            try:
                box = clip_box([x, y, x+w, y+h], width, height)
            except ValueError:
                continue
            boxes.append(box)
            category_ids.append(int(annotation["category_id"]))
        return np.asarray(boxes, dtype=np.float64).reshape(-1, 4), category_ids

    def load(self, image):
        with Image.open(resolve_image(self.root, image["file_name"])) as handle:
            result = handle.convert("RGB")
        if result.size != (image["width"], image["height"]):
            raise ValueError(f"Image dimensions differ from annotations: {image['file_name']}")
        return result


def raster_box(box, size):
    width, height = size
    return (max(0, min(width-1, math.floor(box[0]))),
            max(0, min(height-1, math.floor(box[1]))),
            max(1, min(width, math.ceil(box[2]))),
            max(1, min(height, math.ceil(box[3]))))


def foreground_mask(boxes, size):
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        x1, y1, x2, y2 = raster_box(box, size)
        draw.rectangle((x1, y1, x2-1, y2-1), fill=255)
    return mask


def paste_object(image, box, patch):
    result = image.copy()
    x1, y1, x2, y2 = raster_box(box, image.size)
    result.paste(patch.resize((x2-x1, y2-y1), Image.Resampling.LANCZOS), (x1, y1))
    return result


def select_boxes(boxes, size, min_size, max_objects, rng, max_overlap=0.2):
    """Original dimension/occlusion filter; annotations retain floating geometry."""
    width, height = size
    occupied = np.zeros((height, width), dtype=np.uint8)
    accepted = []
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = raster_box(box, size)
        if box[2]-box[0] < min_size*width or box[3]-box[1] < min_size*height:
            continue
        if occupied[y1:y2, x1:x2].mean() > max_overlap:
            continue
        occupied[y1:y2, x1:x2] += 1
        accepted.append(index)
    accepted.sort(key=lambda i: -float(np.prod(boxes[i, 2:]-boxes[i, :2])))
    if len(accepted) > max_objects:
        accepted = rng.sample(accepted, max_objects)
    return accepted
