#!/usr/bin/env python3
"""Crop a COCO object bank, explicitly identifying GT or predicted annotations."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
from pathlib import Path

if __package__:
    from .data import CocoDataset, clip_box, raster_box, sha256, write_json
else:
    from data import CocoDataset, clip_box, raster_box, sha256, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="COCO object with images, categories and annotations")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-source", choices=("ground-truth", "predictions"), required=True)
    parser.add_argument("--score-threshold", type=float, default=0.3, help="Applied only to predicted annotations")
    parser.add_argument("--min-pixels", type=int, default=2)
    args = parser.parse_args(argv)
    if not 0 <= args.score_threshold <= 1 or args.min_pixels < 1:
        raise ValueError("Invalid score threshold/minimum crop size")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty --output for the crop bank")
    dataset = CocoDataset(args.annotations, args.images)
    # Validate prediction scores before creating output artifacts.
    if args.label_source == "predictions":
        for annotations in dataset.objects.values():
            for annotation in annotations:
                score = annotation.get("score")
                if not isinstance(score, (int, float)) or not 0 <= score <= 1:
                    raise ValueError("Every predicted annotation requires a finite score in [0,1]")
    categories = {}
    count = 0
    for image in dataset.images:
        annotations = dataset.objects[str(image["id"])]
        pixels = None
        for index, annotation in enumerate(annotations):
            if args.label_source == "predictions" and annotation["score"] < args.score_threshold:
                continue
            try:
                x, y, w, h = map(float, annotation["bbox"])
                x1, y1, x2, y2 = clip_box([x, y, x+w, y+h], image["width"], image["height"])
            except (TypeError, ValueError):
                continue
            if pixels is None:
                pixels = dataset.load(image)
            if x2-x1 < args.min_pixels or y2-y1 < args.min_pixels:
                continue
            box = raster_box([x1, y1, x2, y2], pixels.size)
            category = int(annotation["category_id"])
            label = dataset.names[category]
            # IDs avoid category-name path injection and unusual filename collisions.
            file_name = f"crops/{category}/{count:08d}.png"
            path = args.output/file_name
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels.crop(box).save(path)
            categories.setdefault(label, []).append({"file_name": file_name,
                "image_id": image["id"], "annotation_id": annotation.get("id", index),
                "category_id": category, "bbox_xyxy": [x1, y1, x2, y2],
                **({"score": annotation["score"]} if "score" in annotation else {})})
            count += 1
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output/"index.json", {"format_version": 1, "label_source": args.label_source,
        "annotation_sha256": sha256(args.annotations), "num_crops": count,
        "score_threshold": args.score_threshold if args.label_source == "predictions" else None,
        "categories": categories})
    print(f"Saved {count} {args.label_source} crops to {args.output}")


if __name__ == "__main__":
    main()
