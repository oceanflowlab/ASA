#!/usr/bin/env python3
"""Prepare disjoint layout splits from source GT and scored target pseudo labels.

Target membership is an explicit JSONL manifest of training images; target GT
annotations are not accepted. A canonical pseudo JSONL has one record per
manifest image (including no-detection records), with objects containing
category_name, bbox_xyxy in pixels, and score. A scored COCO object may be used
instead. Category names map both domains to the benchmark canonical taxonomy.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

from ..config import BENCHMARKS
from ..data import CocoDataset, clip_box, read_json, sha256, write_json


def jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare(args):
    benchmark = BENCHMARKS[args.benchmark]
    taxonomy = list(benchmark.classes)
    canonical = {name: index for index, name in enumerate(taxonomy)}
    coco = read_json(args.source_annotations)
    names = {int(category["id"]): category["name"] for category in coco["categories"]}
    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
            continue
        name = names[int(annotation["category_id"])]
        if name not in canonical:
            continue
        x, y, width, height = map(float, annotation["bbox"])
        by_image[str(annotation["image_id"])].append({"category_name": name,
                                                    "bbox_xyxy": [x, y, x+width, y+height]})
    manifest = jsonl(args.target_manifest)
    manifest_ids = [str(image["image_id"]) for image in manifest]
    if not manifest or len(set(manifest_ids)) != len(manifest):
        raise ValueError("Target training manifest is empty or has duplicate IDs")
    if any(image.get("split", "train") != "train" for image in manifest):
        raise ValueError("Target manifest must contain training membership only")
    if args.target_pseudo.suffix == ".jsonl":
        predictions = jsonl(args.target_pseudo)
    else:
        pseudo = read_json(args.target_pseudo)
        if not isinstance(pseudo, dict) or not {"images", "categories", "annotations"} <= pseudo.keys():
            raise ValueError("Expected a scored COCO object, or canonical JSONL")
        pseudo_names = {int(category["id"]): category["name"] for category in pseudo["categories"]}
        objects = defaultdict(list)
        for item in pseudo["annotations"]:
            x, y, w, h = map(float, item["bbox"])
            objects[str(item["image_id"])].append({"category_name": pseudo_names[int(item["category_id"])],
                "bbox_xyxy": [x, y, x+w, y+h], "score": item.get("score")})
        predictions = [{"image_id": image["id"], "width": image["width"], "height": image["height"],
                        "objects": objects[str(image["id"])], "split": "train"} for image in pseudo["images"]]
    predictions_by_id = {str(image["image_id"]): image for image in predictions}
    if len(predictions_by_id) != len(predictions) or set(predictions_by_id) != set(manifest_ids):
        raise ValueError("Pseudo predictions must match every target manifest ID exactly; empty images need records")
    records = []

    def record(image, objects, domain):
        width, height = int(image["width"]), int(image["height"])
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive")
        kept = []
        for obj in objects:
            name = obj.get("category_name")
            if name not in canonical:
                raise ValueError(f"Object needs a benchmark category_name: {name!r}")
            if domain == "target":
                score = obj.get("score")
                if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Every target pseudo object requires a finite score in [0,1]")
                if score < args.score_threshold:
                    continue
            try:
                box = clip_box(obj["bbox_xyxy"], width, height)
            except ValueError:
                continue
            kept.append({"category_id": canonical[name], "category_name": name, "bbox_xyxy": box,
                         **({"score": obj["score"]} if domain == "target" else {})})
        kept.sort(key=lambda obj: (-((obj["bbox_xyxy"][2]-obj["bbox_xyxy"][0])*(obj["bbox_xyxy"][3]-obj["bbox_xyxy"][1])), obj["category_id"]))
        return {"image_id": str(image.get("image_id", image.get("id"))), "width": width, "height": height,
                "file_name": image.get("file_name", ""), "domain": domain,
                "domain_label": int(domain == "target"),
                "label_source": "target_pseudo" if domain == "target" else "source_gt", "objects": kept}

    seen_source = set()
    for image in coco["images"]:
        identity = str(image["id"])
        if identity in seen_source:
            raise ValueError("Duplicate source image ID")
        seen_source.add(identity)
        records.append(record(image, by_image[identity], "source"))
    for member in manifest:
        prediction = predictions_by_id[str(member["image_id"])]
        if prediction.get("split", "train") != "train":
            raise ValueError("Target pseudo labels must be from training membership")
        if (prediction["width"], prediction["height"]) != (member["width"], member["height"]):
            raise ValueError("Target pseudo dimensions differ from training manifest")
        records.append(record(member, prediction["objects"], "target"))
    result = {"train": [], "heldout": []}
    for domain in ("source", "target"):
        subset = sorted((r for r in records if r["domain"] == domain), key=lambda r: r["image_id"])
        if len(subset) < 2:
            raise ValueError(f"At least two {domain} images are needed")
        random.Random(f"{args.seed}:{domain}").shuffle(subset)
        count = max(1, min(len(subset)-1, round(len(subset)*args.heldout_fraction)))
        result["heldout"].extend(subset[:count])
        result["train"].extend(subset[count:])
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty layout data output")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in result.items():
        with (args.output/f"{split}.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False)+"\n")
    metadata = {"format_version": 1, "taxonomy": taxonomy, "benchmark": args.benchmark,
        "seed": args.seed, "heldout_fraction": args.heldout_fraction, "score_threshold": args.score_threshold,
        "target_labels": "pseudo", "target_gt_used": False, "split_unit": "image",
        "inputs_sha256": {name: sha256(getattr(args, name)) for name in ("source_annotations", "target_pseudo", "target_manifest")},
        "counts": {split: {domain: sum(row["domain"] == domain for row in rows) for domain in ("source", "target")} for split, rows in result.items()}}
    write_json(args.output/"metadata.json", metadata)
    print(json.dumps(metadata, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--source-annotations", type=Path, required=True, help="Source training COCO only")
    parser.add_argument("--target-pseudo", type=Path, required=True, help="Scored pseudo COCO object or canonical JSONL")
    parser.add_argument("--target-manifest", type=Path, required=True, help="JSONL: image_id,width,height,file_name,split=train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--heldout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 0 <= args.score_threshold <= 1 or not 0 < args.heldout_fraction < 1:
        raise ValueError("Invalid score threshold/heldout fraction")
    prepare(args)


if __name__ == "__main__":
    main()
