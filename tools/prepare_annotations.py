#!/usr/bin/env python3
"""Convert raw benchmark annotations to the COCO convention used by MRT.

Only writes the explicitly selected output JSON. Images are read for validation;
raw annotations and images are never changed. Requires Pillow and NumPy.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw


VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
WATER_CLASSES = ["bicycle", "bird", "car", "cat", "dog", "person"]
CITY_CLASSES = ["person", "car", "train", "rider", "truck", "motorcycle", "bicycle", "bus"]
CITY_LABEL_IDS = {24: "person", 25: "rider", 26: "car", 27: "truck", 28: "bus",
                  31: "train", 32: "motorcycle", 33: "bicycle"}
VOC_DATASETS = {"VOC0712", "VOC0712_6", "clipart", "watercolor", "sim10k"}
CITY_DATASETS = {"cityscapes", "cityscapes_car_only", "foggy_cityscapes"}


def categories_for(dataset):
    if dataset in {"VOC0712", "clipart"}:
        names = ["background"] + VOC_CLASSES
    elif dataset in {"VOC0712_6", "watercolor"}:
        names = ["background"] + WATER_CLASSES
    elif dataset in {"sim10k", "cityscapes_car_only"}:
        names = ["car"]
    else:
        names = CITY_CLASSES
    return [{"id": i + 1, "name": name} for i, name in enumerate(names)]


def read_image_sets(paths):
    if not paths:
        return None
    values = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                values.append(line.split()[0].replace("\\", "/"))
    if not values:
        raise ValueError("The image-set files contain no image identifiers")
    return set(values)


def select_files(annotation_root, image_sets, suffix):
    if image_sets is None:
        return sorted(annotation_root.rglob("*" + suffix))
    selected = set()
    for entry in image_sets:
        base = entry
        if suffix == ".xml":
            if Path(base).suffix.lower() in {".xml", ".jpg", ".jpeg", ".png"}:
                base = str(Path(base).with_suffix(""))
        else:
            if base.endswith(suffix):
                base = base[:-len(suffix)]
            elif "_leftImg8bit" in base:
                base = base.split("_leftImg8bit", 1)[0]
            elif Path(base).suffix.lower() == ".png":
                base = str(Path(base).with_suffix(""))
            if "/" not in base:
                base = base.split("_", 1)[0] + "/" + base
        path = annotation_root / (base + suffix)
        if not path.is_file():
            raise ValueError("Image-set entry has no annotation: " + entry + " (" + str(path) + ")")
        selected.add(path)
    return sorted(selected)


def require_image(root, relative_name, width, height, verify_dimensions):
    path = root / relative_name
    if not path.is_file():
        raise FileNotFoundError("Missing image: " + str(path))
    if verify_dimensions:
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError("Image/annotation dimensions differ: " + str(path))


def convert_voc(args, categories):
    annotation_root, images_root = Path(args.annotation_root), Path(args.images)
    selected = read_image_sets(args.image_set)
    if selected is None and not args.all_annotations:
        raise ValueError("VOC conversion requires --image-set or explicit --all-annotations")
    files = select_files(annotation_root, selected, ".xml")
    if args.max_images:
        files = files[:args.max_images]
    ids = {category["name"]: category["id"] for category in categories if category["name"] != "background"}
    images, annotations = [], []
    used_names = set()
    for path in files:
        root = ET.parse(path).getroot()
        width, height = int(root.findtext("size/width")), int(root.findtext("size/height"))
        # Sim10k XML stores an obsolete UUID/TIFF source path; the released
        # JPEG image is named after the XML file instead.
        filename = (path.stem + ".jpg" if args.dataset == "sim10k" else
                    (root.findtext("filename") or path.stem + ".jpg").replace("\\", "/"))
        if not Path(filename).suffix:
            filename += ".jpg"
        if filename in used_names:
            raise ValueError("Duplicate image filename in XML input: " + filename)
        used_names.add(filename)
        require_image(images_root, filename, width, height, args.verify_dimensions)
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": filename, "width": width, "height": height})
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if name not in ids:
                continue
            box = obj.find("bndbox")
            if box is None:
                raise ValueError("Object has no bounding box: " + str(path))
            xmin, ymin, xmax, ymax = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            # Benchmark files were prepared by two historical converters.
            # Preserve their actual conventions; difficult objects are retained.
            inclusive = (args.voc_box_convention == "inclusive" or
                         (args.voc_box_convention == "benchmark" and args.dataset in {"VOC0712", "sim10k"}))
            if inclusive:
                if not (1 <= xmin <= xmax <= width and 1 <= ymin <= ymax <= height):
                    raise ValueError("Invalid or out-of-image one-based inclusive VOC box in " + str(path))
                x, y, box_width, box_height = xmin-1, ymin-1, xmax-xmin+1, ymax-ymin+1
            else:
                if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                    raise ValueError("Invalid or out-of-image VOC box in " + str(path))
                x, y, box_width, box_height = xmin, ymin, xmax-xmin, ymax-ymin
            annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                "category_id": ids[name], "bbox": [x, y, box_width, box_height],
                                "area": box_width*box_height, "iscrowd": 0, "ignore": 0})
    return images, annotations


def polygon_instances(data, category_ids):
    """Rasterize visible foreground instances in the raw polygon drawing order.

    Non-instance polygons still erase covered pixels. Group regions are excluded,
    matching the reference MRT COCO annotations' no-crowd detection protocol.
    Prefer the native instanceIds PNG mode for exact Cityscapes rasterization.
    """
    canvas = Image.new("I", (int(data["imgWidth"]), int(data["imgHeight"])), 0)
    draw = ImageDraw.Draw(canvas)
    categories = {}
    for obj in data["objects"]:
        if obj.get("deleted", False):
            continue
        polygon = obj.get("polygon", [])
        if len(polygon) < 3:
            continue
        name = obj.get("label", "")
        token = 0
        if name in category_ids:
            token = len(categories) + 1
            categories[token] = category_ids[name]
        draw.polygon([tuple(point) for point in polygon], fill=token)
    return np.asarray(canvas), categories


def convert_cityscapes(args, categories):
    annotation_root, images_root = Path(args.annotation_root), Path(args.images)
    selected = read_image_sets(args.image_set)
    suffix = "_gtFine_polygons.json"
    files = select_files(annotation_root, selected, suffix)
    if args.max_images:
        files = files[:args.max_images]
    category_ids = {category["name"]: category["id"] for category in categories}
    images, annotations = [], []
    for path in files:
        data = json.loads(path.read_text())
        width, height = int(data["imgWidth"]), int(data["imgHeight"])
        prefix = path.relative_to(annotation_root).as_posix()[:-len(suffix)]
        image_suffix = ("_leftImg8bit_foggy_beta_" + args.fog_density + ".png"
                        if args.dataset == "foggy_cityscapes" else "_leftImg8bit.png")
        filename = prefix + image_suffix
        require_image(images_root, filename, width, height, args.verify_dimensions)
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": filename, "width": width, "height": height})
        if args.cityscapes_box_source == "instance-ids":
            mask_path = path.with_name(path.name.replace(suffix, "_gtFine_instanceIds.png"))
            if not mask_path.is_file():
                raise FileNotFoundError("Missing native instance mask: " + str(mask_path) +
                                        "; use --cityscapes-box-source polygons for polygon rasterization")
            with Image.open(mask_path) as image:
                mask = np.asarray(image)
            if mask.shape != (height, width):
                raise ValueError("Instance mask dimensions differ: " + str(mask_path))
            tokens = {}
            for value in np.unique(mask):
                if value >= 1000 and CITY_LABEL_IDS.get(int(value)//1000) in category_ids:
                    tokens[int(value)] = category_ids[CITY_LABEL_IDS[int(value)//1000]]
        else:
            mask, tokens = polygon_instances(data, category_ids)
        for token, category_id in tokens.items():
            ys, xs = np.nonzero(mask == token)
            if not len(xs):
                continue
            x, y = int(xs.min()), int(ys.min())
            # Pixel masks use inclusive extrema, matching native MRT Cityscapes
            # COCO boxes and areas (VOC XML uses its original convention above).
            box_width, box_height = int(xs.max())-x+1, int(ys.max())-y+1
            annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                "category_id": category_id, "bbox": [x, y, box_width, box_height],
                                "area": int(len(xs)), "iscrowd": 0, "ignore": 0})
    return images, annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", required=True, choices=["voc", "cityscapes"])
    parser.add_argument("--dataset", required=True, choices=sorted(VOC_DATASETS | CITY_DATASETS))
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--annotation-root", required=True, help="VOC Annotations/ or Cityscapes gtFine/<split>/")
    parser.add_argument("--images", required=True, help="JPEGImages/ or leftImg8bit[_foggy]/<split>/")
    parser.add_argument("--image-set", action="append", help="Explicit image-ID list; may be repeated to combine lists")
    parser.add_argument("--all-annotations", action="store_true", help="Explicitly include every VOC XML file")
    parser.add_argument("--voc-box-convention", choices=["benchmark", "legacy", "inclusive"], default="benchmark",
                        help="benchmark matches supplied per-dataset COCO files; legacy preserves raw XML coordinates; inclusive converts 1-based inclusive boxes")
    parser.add_argument("--cityscapes-box-source", choices=["instance-ids", "polygons"], default="instance-ids",
                        help="Native instance masks match MRT boxes; polygons provides a mask-free fallback")
    parser.add_argument("--fog-density", default="0.02", help="Foggy Cityscapes beta suffix (default: 0.02)")
    parser.add_argument("--verify-dimensions", action="store_true", help="Read every image and check its size")
    parser.add_argument("--max-images", type=int, help="Explicit partial conversion for a smoke test")
    parser.add_argument("--output", required=True, help="Destination COCO JSON; refuses existing output by default")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.format == "voc") != (args.dataset in VOC_DATASETS):
        parser.error("Dataset and annotation format do not match")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        parser.error("Output exists; choose another path or explicitly use --overwrite")
    if not Path(args.annotation_root).is_dir() or not Path(args.images).is_dir():
        parser.error("Annotation root and image root must be existing directories")
    categories = categories_for(args.dataset)
    try:
        images, annotations = (convert_voc if args.format == "voc" else convert_cityscapes)(args, categories)
        if not images:
            raise ValueError("No images were selected; check the annotation root and image sets")
    except (ValueError, OSError, ET.ParseError, KeyError, TypeError) as error:
        parser.error(str(error))
    result = {"images": images, "annotations": annotations, "categories": categories,
              "info": {"description": "MRT-compatible " + args.dataset + " " + args.split,
                       "partial": args.max_images is not None,
                       "converter": "tools/prepare_annotations.py",
                       "box_source": args.cityscapes_box_source if args.format == "cityscapes" else "voc-xml",
                       "voc_box_convention": args.voc_box_convention if args.format == "voc" else None}}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=output.parent, prefix="." + output.name, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(result, handle)
            handle.write("\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print(json.dumps({"output": str(output), "images": len(images), "annotations": len(annotations),
                      "partial": args.max_images is not None, "categories": categories}))


if __name__ == "__main__":
    main()
