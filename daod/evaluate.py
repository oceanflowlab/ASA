"""Evaluate an MRT checkpoint with the original validation transform and COCO metric.

No dataset, pretrained backbone, checkpoint, or output path is implicit. The model
is initialized on CPU and its complete state dict is loaded strictly before CUDA
allocation. No checkpoint keys or category IDs are renamed or filtered.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import torch

from benchmarks import BENCHMARKS, ORIGINAL_EVAL_BATCH_SIZES
from build_modules import build_dataloader, build_model, get_trans
from datasets.coco_eval import CocoEvaluator
from main import get_args_parser, set_random_seed
from models.criterion import post_process


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--print-freq", type=int, default=20)
    parser.add_argument("--preflight-only", action="store_true",
                        help="Audit all validation paths and strictly load on CPU; no inference.")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Smoke test only: evaluate the first N validation images.")
    cli = parser.parse_args()
    for name in ["batch_size", "print_freq"]:
        if getattr(cli, name) < 1:
            parser.error(name.replace("_", "-") + " must be positive")
    if cli.num_workers < 0 or (cli.max_images is not None and cli.max_images < 1):
        parser.error("num-workers must be nonnegative and max-images must be positive")
    return cli


def make_model_args(cli):
    parser = argparse.ArgumentParser(add_help=False)
    get_args_parser(parser)
    args = parser.parse_args([])
    vars(args).update(BENCHMARKS[cli.benchmark])
    args.data_root = str(cli.data_root.resolve())
    args.eval_batch_size = cli.batch_size
    args.num_workers = cli.num_workers
    args.distributed = False
    args.world_size = 1
    args.init_weights_dir = None
    args.resume = None  # Explicit strict CPU load below, with a recorded audit.
    return args


def audit_dataset(dataset, num_classes):
    coco = dataset.coco
    missing = [str(Path(dataset.root) / coco.imgs[i]["file_name"])
               for i in dataset.ids
               if not (Path(dataset.root) / coco.imgs[i]["file_name"]).is_file()]
    if missing:
        raise FileNotFoundError("Missing %d validation images; first: %s" %
                                (len(missing), missing[0]))
    categories = []
    for category_id in sorted(coco.cats):
        if category_id < 0 or category_id >= num_classes:
            raise ValueError("Category ID %d cannot index %d model classes" %
                             (category_id, num_classes))
        annotations = coco.getAnnIds(catIds=[category_id])
        categories.append(dict(id=category_id, name=coco.cats[category_id]["name"],
                               annotations=len(annotations)))
    # Check image decoding and the unchanged validation transform on CPU.
    image, target = dataset[0]
    return dict(annotation_file=str(Path(dataset.anno_file).resolve()),
                annotation_sha256=sha256(dataset.anno_file),
                image_root=str(Path(dataset.root).resolve()),
                images=len(dataset), annotations=len(coco.anns),
                categories=categories, missing_images=0,
                first_image_id=int(target["image_id"].item()),
                first_transformed_shape=list(image.shape),
                validation_transform="ResizeImgAnno(size=800, max_size=1332), ToTensorImgAnno(), NormalizeImgAnno()")


def mean_valid(values):
    values = np.asarray(values)
    valid = values[values > -1]
    return float(valid.mean()) if valid.size else None


def percent(value):
    return value * 100 if value is not None and value >= 0 else None


def precision_metrics(coco_eval):
    precision = coco_eval.eval["precision"]  # IoU, recall, class, area, max detections
    params = coco_eval.params
    area_index = params.areaRngLbl.index("all")
    max_index = params.maxDets.index(100)
    iou50_index = int(np.flatnonzero(np.isclose(params.iouThrs, 0.5))[0])
    iou75_index = int(np.flatnonzero(np.isclose(params.iouThrs, 0.75))[0])
    original_per_class = coco_eval.summarize_ap(if_print=False)
    # This is exactly the original MRT checkpoint selection / reported AP50 mean.
    original_mean = float(np.mean([ap for ap in original_per_class if ap > -0.001]))
    per_class = []
    for k, category_id in enumerate(params.catIds):
        per_class.append(dict(category_id=int(category_id),
                              name=coco_eval.cocoGt.cats[category_id]["name"],
                              AP50=percent(float(original_per_class[k])),
                              AP=percent(mean_valid(precision[:, :, k, area_index, max_index]))))
    return dict(AP50=original_mean * 100,
                AP=mean_valid(precision[:, :, :, area_index, max_index]) * 100,
                AP75=mean_valid(precision[iou75_index, :, :, area_index, max_index]) * 100,
                standard_COCO_AP50=mean_valid(precision[iou50_index, :, :, area_index, max_index]) * 100,
                per_class=per_class, units="percent",
                metric="Original MRT COCO bbox AP50, area=all, maxDets=100; AP uses IoU 0.50:0.05:0.95")


def main():
    cli = parse_args()
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    args = make_model_args(cli)
    set_random_seed(args.random_seed)
    loader = build_dataloader(args, args.target_dataset, "val", get_trans("val"))
    dataset_audit = audit_dataset(loader.dataset, args.num_classes)
    model = build_model(args, torch.device("cpu"))
    state = torch.load(str(cli.checkpoint), map_location="cpu")
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise TypeError("Expected the original MRT plain state_dict checkpoint")
    incompatible = model.load_state_dict(state, strict=True)
    audit = dict(benchmark=cli.benchmark, model_arguments=vars(args),
                 original_eval_script="configs/def-detr-base/%s/eval.sh" % cli.benchmark,
                 original_eval_batch_size=ORIGINAL_EVAL_BATCH_SIZES[cli.benchmark],
                 checkpoint=str(cli.checkpoint.resolve()), checkpoint_sha256=sha256(cli.checkpoint),
                 checkpoint_bytes=cli.checkpoint.stat().st_size,
                 checkpoint_loading=dict(strict=True, key_mapping="identity", filtered_keys=[],
                                         missing_keys=list(incompatible.missing_keys),
                                         unexpected_keys=list(incompatible.unexpected_keys),
                                         tensor_keys=len(state)),
                 parameters=sum(p.numel() for p in model.parameters()), dataset=dataset_audit,
                 versions={name: importlib.metadata.version(name) for name in
                           ["torch", "torchvision", "numpy", "Pillow", "pycocotools", "scipy"]})
    write_json(cli.output_dir / "preflight.json", audit)
    print("Preflight passed: %s; strict identity load of %d tensors; %d validation images" %
          (cli.benchmark, len(state), len(loader.dataset)), flush=True)
    del state
    if cli.preflight_only:
        return
    if cli.max_images is not None:
        loader.dataset.ids = loader.dataset.ids[:cli.max_images]
    model = model.to(torch.device(cli.device)).eval()
    evaluator = CocoEvaluator(loader.dataset.coco)
    start = time.monotonic()
    with torch.inference_mode():
        for i, (images, masks, targets) in enumerate(loader):
            outputs = model(images.to(cli.device), masks.to(cli.device))
            sizes = torch.stack([target["orig_size"] for target in targets]).to(cli.device)
            results = post_process(outputs["logits_all"][-1], outputs["boxes_all"][-1], sizes, 100)
            predictions = {int(target["image_id"].item()):
                           {key: value.cpu() for key, value in result.items()}
                           for target, result in zip(targets, results)}
            evaluator.update(predictions)
            if (i + 1) % cli.print_freq == 0 or i + 1 == len(loader):
                print("Evaluation [%d/%d], elapsed %.1fs" %
                      (i + 1, len(loader), time.monotonic() - start), flush=True)
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    metrics = precision_metrics(evaluator.coco_eval)
    result = dict(audit, evaluated_images=len(loader.dataset),
                  full_validation=len(loader.dataset) == dataset_audit["images"],
                  batch_size=cli.batch_size, device=cli.device,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  seconds=time.monotonic() - start, metrics=metrics)
    write_json(cli.output_dir / "metrics.json", result)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
