#!/usr/bin/env python3
"""Generate ASA data with source layouts or a per-image 20% adaptation mixture."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

if not __package__:
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
    __package__ = "generation"

import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

if __package__:
    from .config import BENCHMARKS
    from .datasets.coco_style_dataset import CocoStyleDataset
    from .data import (CocoDataset, adapt_selected, annotation_path, image_directory,
                       keyed_seed, read_json, select_boxes, sha256, write_json)
else:
    from config import BENCHMARKS
    from data import (CocoDataset, adapt_selected, annotation_path, image_directory,
                      keyed_seed, read_json, select_boxes, sha256, write_json)


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    result.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    result.add_argument("--data-root", type=Path, default=Path("data"))
    result.add_argument("--source-annotations", type=Path)
    result.add_argument("--source-images", type=Path)
    result.add_argument("--target-images", type=Path, help="Road target training reference images; no target annotations read")
    result.add_argument("--target-list", type=Path, help="Optional target train image paths relative to --target-images, one per line")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--split", default="train")
    result.add_argument("--model-path", type=Path, help="Local stable-diffusion-3.5-medium directory")
    result.add_argument("--layout-mode", choices=("source", "adapt"), default="source")
    result.add_argument("--layout-checkpoint", type=Path)
    result.add_argument("--layout-device", default="cpu")
    result.add_argument("--crop-bank", type=Path)
    result.add_argument("--target-paste-rate", type=float, default=0.5)
    result.add_argument("--target-prompt")
    result.add_argument("--negative-prompt")
    result.add_argument("--max-images", type=int, default=3000)
    result.add_argument("--images-per-source", type=int, default=1)
    result.add_argument("--max-objects", type=int, default=20)
    result.add_argument("--min-object-size", type=float, help="Minimum width and height as image fractions; benchmark default")
    result.add_argument("--foreground-strength", type=float)
    result.add_argument("--background-strength", type=float)
    result.add_argument("--seed", type=int, default=53)
    result.add_argument("--progress", action="store_true")
    result.add_argument("--dry-run", action="store_true", help="Validate source records and count per-image decisions without diffusion/model loading or writes")
    return result


def export_annotations(output, split, categories, records):
    coco = {"images": [], "annotations": [], "categories": categories}
    for image_id, record in enumerate(records, 1):
        coco["images"].append({"id": image_id, "file_name": record["file_name"],
                               "width": record["width"], "height": record["height"]})
        for box, category in zip(record["boxes"], record["category_ids"]):
            x1, y1, x2, y2 = map(float, box)
            coco["annotations"].append({"id": len(coco["annotations"]), "image_id": image_id,
                "category_id": category, "iscrowd": 0, "area": (x2-x1)*(y2-y1),
                "bbox": [x1, y1, x2-x1, y2-y1]})
    path = Path(output)/"annotations"/f"{Path(output).name}_{split}_cocostyle.json"
    write_json(path, coco)
    return path


def validate_args(args):
    if args.max_images < 1 or args.images_per_source < 1 or args.max_objects < 1:
        raise ValueError("Image/object counts must be positive")
    for name in ("target_paste_rate", "min_object_size", "foreground_strength", "background_strength"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0,1]")
    if args.layout_mode == "adapt" and args.layout_checkpoint is None:
        raise ValueError("--layout-mode adapt requires --layout-checkpoint")
    if args.layout_mode == "source" and args.layout_checkpoint is not None:
        raise ValueError("--layout-checkpoint applies only to --layout-mode adapt")
    if not args.dry_run and args.model_path is None:
        raise ValueError("--model-path is required for generation")


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    benchmark = BENCHMARKS[args.benchmark]
    source_annotations = args.source_annotations or annotation_path(args.data_root, benchmark.source, args.split)
    source_images = args.source_images or image_directory(args.data_root, benchmark.source, args.split)
    source = CocoStyleDataset(source_annotations, source_images, benchmark.classes)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in {"dry_run", "max_images", "progress"}}
    config.update(source_annotations_sha256=sha256(source_annotations),
                  source_images=str(source_images.resolve()), adaptation_probability=0.2)
    if args.layout_checkpoint:
        config["layout_checkpoint_sha256"] = sha256(args.layout_checkpoint)
    if args.crop_bank:
        config["crop_bank_index_sha256"] = sha256(args.crop_bank/"index.json")
    state_path = args.output/"generation.json"
    state = read_json(state_path) if state_path.exists() else {"config": config, "records": []}
    if state["config"] != config:
        raise ValueError("Output has a different generation configuration; choose another --output")
    done = {record["key"] for record in state["records"]}
    if len(done) != len(state["records"]):
        raise ValueError("Duplicate keys in resume state")
    for record in state["records"]:
        if not (args.output/"JPEGImages"/record["file_name"]).is_file():
            raise FileNotFoundError(f"A committed image is missing: {record['file_name']}")
    references = []
    if benchmark.road:
        root = args.target_images or image_directory(args.data_root, benchmark.target, args.split)
        if args.target_list:
            names = [line.strip() for line in args.target_list.read_text().splitlines() if line.strip()]
            references = [root/name for name in names]
            if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
                raise ValueError("Target list names must be relative")
        else:
            references = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not references or any(not path.is_file() for path in references):
            raise ValueError("No valid target reference images")
    candidates, shifted_count = 0, 0
    pipelines = adapter = crop_bank = None
    if not args.dry_run:
        (args.output/"JPEGImages").mkdir(parents=True, exist_ok=True)
        # Repair annotation snapshot if interrupted after the authoritative state commit.
        export_annotations(args.output, args.split, source.categories, state["records"])
    for source_image in source.images:
        boxes, category_ids = source.boxes(source_image)
        if not len(boxes):
            continue
        if args.dry_run:
            source.load(source_image)  # Validate referenced pixels and dimensions without model loading.
        size = (source_image["width"], source_image["height"])
        labels = [source.names[category] for category in category_ids]
        for variant in range(args.images_per_source):
            if len(done)+candidates >= args.max_images:
                break
            key = f"{source_image['id']}:{variant}"
            if key in done:
                continue
            use_adapter = args.layout_mode == "adapt" and adapt_selected(args.seed, source_image["id"], variant)
            # Check filtering on source layout in dry run; adapted geometry is unavailable without loading the checkpoint.
            rng = random.Random(keyed_seed(args.seed, "sample", str(source_image["id"]), variant))
            desired = boxes
            if use_adapter and not args.dry_run:
                if adapter is None:
                    if __package__:
                        from .layout.inference import LayoutAdapter
                    else:
                        from layout.inference import LayoutAdapter
                    adapter = LayoutAdapter(args.layout_checkpoint, args.layout_device)
                desired = adapter(boxes, labels, size)
            selected = select_boxes(desired, size, args.min_object_size if args.min_object_size is not None else benchmark.min_size,
                                    args.max_objects, rng)
            if not selected:
                continue
            if args.dry_run:
                candidates += 1
                shifted_count += int(use_adapter)
                continue
            if pipelines is None:
                import torch
                if __package__:
                    from .utils.crop_matching import CropBank
                    from .modules.transfer_image import inpaint_da, inpaint_da_road
                    from .build_pipelines import build_sd3_pipeline
                else:
                    from generation.utils.crop_matching import CropBank
                    from generation.modules.transfer_image import inpaint_da, inpaint_da_road
                    from generation.build_pipelines import build_sd3_pipeline
                pipelines = build_sd3_pipeline(args.model_path, args.progress)
                crop_bank = CropBank(args.crop_bank)
            import torch
            seed = keyed_seed(args.seed, "diffusion", str(source_image["id"]), variant)
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            image = source.load(source_image)
            inpaint, img2img = pipelines
            source_boxes, desired_boxes = boxes[selected], desired[selected]
            selected_labels = [labels[index] for index in selected]
            style = args.target_prompt if args.target_prompt is not None else benchmark.prompt
            negative = args.negative_prompt if args.negative_prompt is not None else benchmark.negative
            bg_strength = args.background_strength if args.background_strength is not None else benchmark.background_strength
            with torch.inference_mode():
                if benchmark.road:
                    reference_path = references[rng.randrange(len(references))]
                    with Image.open(reference_path) as handle:
                        reference = handle.convert("RGB")
                    result, prompts = inpaint_da_road(image, reference, inpaint, img2img, desired_boxes, selected_labels,
                        style, negative, bg_strength)
                    prompts["reference"] = str(reference_path)
                else:
                    fg_strength = args.foreground_strength if args.foreground_strength is not None else benchmark.foreground_strength
                    result, prompts = inpaint_da(image, inpaint, img2img, desired_boxes, selected_labels,
                        style, negative, crop_bank, rng, fg_strength, bg_strength, args.target_paste_rate)
            stem = Path(source_image["file_name"]).stem
            file_name = f"{stem}_{keyed_seed(0, str(source_image['id'])):016x}_{variant}.jpg"
            path = args.output/"JPEGImages"/file_name
            temporary = path.with_suffix(".tmp")
            result.save(temporary, format="JPEG", quality=95)
            temporary.replace(path)
            record = {"key": key, "source_image_id": source_image["id"], "variant": variant,
                "file_name": file_name, "width": size[0], "height": size[1],
                "boxes": desired_boxes.tolist(), "category_ids": [category_ids[i] for i in selected],
                "layout_adapted": use_adapter, "seed": seed, "prompts": prompts}
            state["records"].append(record)
            done.add(key)
            write_json(state_path, state)
            export_annotations(args.output, args.split, source.categories, state["records"])
            print(json.dumps({"generated": len(done), "file_name": file_name, "layout_adapted": use_adapter}), flush=True)
        if len(done)+candidates >= args.max_images:
            break
    if args.dry_run:
        print(json.dumps({"dry_run": True, "completed": len(done), "candidate_images": candidates,
                          "adapt_selected": shifted_count, "filter_uses_source_geometry": True}, indent=2))
    else:
        print(json.dumps({"completed": len(done), "annotations": str(export_annotations(args.output, args.split, source.categories, state["records"]))}))


if __name__ == "__main__":
    main()
