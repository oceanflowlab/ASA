#!/usr/bin/env python3
"""Train a layout domain classifier, freeze it, and train a bounded shifter."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from ..data import read_json, sha256, write_json
from .models import (FEATURE_SPEC, BoundedSpatialShifter, TinyDomainTransformer,
                     displacement_penalties, load_classifier)
from .prepare import jsonl


class LayoutDataset(Dataset):
    def __init__(self, records, taxonomy, max_objects):
        self.records = records
        self.labels = torch.tensor([row["domain_label"] for row in records], dtype=torch.float32)
        self.features = torch.zeros((len(records), max_objects, 6))
        self.mask = torch.zeros((len(records), max_objects), dtype=torch.bool)
        self.truncated = 0
        for index, row in enumerate(records):
            expected = (0, "source_gt") if row["domain"] == "source" else (1, "target_pseudo")
            if (row["domain_label"], row["label_source"]) != expected:
                raise ValueError("Layout record label provenance is invalid")
            self.truncated += max(0, len(row["objects"])-max_objects)
            width, height = row["width"], row["height"]
            if width <= 0 or height <= 0:
                raise ValueError("Invalid layout dimensions")
            for obj_index, obj in enumerate(row["objects"]):
                category = obj["category_id"]
                if not isinstance(category, int) or not 0 <= category < len(taxonomy) or obj["category_name"] != taxonomy[category]:
                    raise ValueError("Layout canonical category mapping is invalid")
                box = torch.tensor(obj["bbox_xyxy"])/torch.tensor([width, height, width, height])
                if not torch.isfinite(box).all() or not ((box[:2] >= 0).all() and (box[2:] <= 1).all() and (box[2:] > box[:2]).all()):
                    raise ValueError("Invalid layout box")
                if row["domain_label"] and ("score" not in obj or not 0 <= obj["score"] <= 1):
                    raise ValueError("Target pseudo object requires a score")
                if obj_index < max_objects:
                    self.features[index, obj_index] = torch.cat((box, (box[2:]-box[:2]).prod().reshape(1), torch.tensor([float(category)])))
                    self.mask[index, obj_index] = True

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.features[index], self.mask[index], self.labels[index]


def collate(rows):
    features, mask, labels = [torch.stack(values) for values in zip(*rows)]
    length = int(mask.sum(-1).max())
    return features[:, :length], mask[:, :length], labels


def loader(dataset, args, indices=None, shuffle=False, seed=0):
    if indices is not None:
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed))


def balanced_indices(dataset, seed):
    rng = random.Random(seed)
    source = torch.where(dataset.labels == 0)[0].tolist()
    target = torch.where(dataset.labels == 1)[0].tolist()
    rng.shuffle(source)
    rng.shuffle(target)
    return [index for pair in zip(source, target) for index in pair]


@torch.inference_mode()
def evaluate_classifier(model, dataset, args):
    model.eval()
    sums, counts, correct = [0., 0.], [0, 0], [0, 0]
    for features, mask, labels in loader(dataset, args):
        features, mask, labels = features.to(args.device), mask.to(args.device), labels.to(args.device)
        logits = model(features, mask)
        losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        for domain in (0, 1):
            selected = labels == domain
            sums[domain] += float(losses[selected].sum())
            counts[domain] += int(selected.sum())
            correct[domain] += int(((logits >= 0) == labels.bool())[selected].sum())
    return {"balanced_bce": sum(sums[d]/counts[d] for d in (0, 1))/2,
            "balanced_accuracy": sum(correct[d]/counts[d] for d in (0, 1))/2}


def save(path, value):
    temporary = path.with_name(path.name+".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def log(path, value):
    text = json.dumps(value, allow_nan=False)
    with path.open("a") as handle:
        handle.write(text+"\n")
    print(text, flush=True)


def metadata(args, provenance, kind):
    return {"format_version": 1, "model_kind": kind, "feature_spec": FEATURE_SPEC,
        "num_categories": len(provenance["taxonomy"]), "max_objects": args.max_objects,
        "hidden_dim": args.hidden_dim, "num_layers": args.layers, "num_heads": args.heads,
        "ffn_dim": args.ffn_dim, "dropout": args.dropout, "provenance": provenance, "seed": args.seed}


def objective_terms(shifter, classifier, features, mask, args):
    shifted = shifter.apply(features, mask)
    logits = classifier(shifted, mask)
    adversarial = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
    penalties = displacement_penalties(features, shifted, mask, args.center_image_cap,
                                       args.center_box_fraction, args.size_fraction_cap)
    objective = adversarial + args.displacement_weight*(penalties["cap_normalized_mse"]+penalties["size_cap_normalized_mse"])
    objective = objective + args.iou_weight*penalties["squared_one_minus_iou"]
    return objective, {"target_bce": adversarial, **penalties}


@torch.inference_mode()
def evaluate_shifter(shifter, classifier, dataset, indices, args):
    shifter.eval()
    totals, examples, objects = {}, 0, 0
    for features, mask, _ in loader(dataset, args, indices):
        features, mask = features.to(args.device), mask.to(args.device)
        _, terms = objective_terms(shifter, classifier, features, mask, args)
        count, object_count = len(features), int(mask.sum())
        for name, term in terms.items():
            totals[name] = totals.get(name, 0.)+float(term)*(count if name == "target_bce" else object_count)
        examples += count
        objects += object_count
    result = {name: value/(examples if name == "target_bce" else objects) for name, value in totals.items()}
    result["objective"] = result["target_bce"] + args.displacement_weight*(result["cap_normalized_mse"]+result["size_cap_normalized_mse"])+args.iou_weight*result["squared_one_minus_iou"]
    return result


def train(args):
    torch.set_num_threads(args.torch_threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    meta = read_json(args.data/"metadata.json")
    if meta.get("target_gt_used") is not False or meta.get("target_labels") != "pseudo":
        raise ValueError("Expected source GT / target pseudo metadata from layout.prepare")
    taxonomy = meta["taxonomy"]
    if not taxonomy or len(set(taxonomy)) != len(taxonomy):
        raise ValueError("Invalid taxonomy")
    datasets = {split: LayoutDataset(jsonl(args.data/f"{split}.jsonl"), taxonomy, args.max_objects) for split in ("train", "heldout")}
    for split, dataset in datasets.items():
        identities = [(row["domain"], row["image_id"]) for row in dataset.records]
        if len(set(identities)) != len(identities) or set(dataset.labels.tolist()) != {0., 1.}:
            raise ValueError(f"Invalid {split} membership: both domains and unique image IDs required")
    identities = [{(row["domain"], row["image_id"]) for row in datasets[split].records} for split in ("train", "heldout")]
    if identities[0] & identities[1]:
        raise ValueError("Train and heldout image membership overlaps")
    provenance = {"taxonomy": taxonomy, "benchmark": meta["benchmark"], "target_gt_used": False,
        "sha256": {name: sha256(args.data/name) for name in ("metadata.json", "train.jsonl", "heldout.jsonl")},
        "max_objects": args.max_objects}
    args.output.mkdir(parents=True, exist_ok=True)
    for stage in (("classifier", "shifter") if args.stage == "both" else (args.stage,)):
        for suffix in ("_best.pt", "_history.jsonl"):
            if (args.output/(stage+suffix)).exists():
                raise ValueError(f"Stage output already exists: {stage}; use a new output directory")
    write_json(args.output/"training.json", {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "provenance": provenance, "truncated_objects": {split: data.truncated for split, data in datasets.items()}})
    kwargs = dict(num_categories=len(taxonomy), max_objects=args.max_objects, d_model=args.hidden_dim,
        num_layers=args.layers, num_heads=args.heads, dim_feedforward=args.ffn_dim, dropout=args.dropout)
    if args.stage in {"classifier", "both"}:
        classifier = TinyDomainTransformer(**kwargs).to(args.device)
        optimizer = torch.optim.AdamW(classifier.parameters(), lr=args.classifier_lr, weight_decay=1e-4)
        best, stale = float("inf"), 0
        for epoch in range(1, args.classifier_epochs+1):
            classifier.train()
            indices = balanced_indices(datasets["train"], args.seed+epoch)
            for features, mask, labels in loader(datasets["train"], args, indices):
                features, mask, labels = features.to(args.device), mask.to(args.device), labels.to(args.device)
                loss = F.binary_cross_entropy_with_logits(classifier(features, mask), labels)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite classifier loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.)
                optimizer.step()
            metrics = evaluate_classifier(classifier, datasets["heldout"], args)
            improved = metrics["balanced_bce"] < best-1e-5
            stale = 0 if improved else stale+1
            if improved:
                best = metrics["balanced_bce"]
                save(args.output/"classifier_best.pt", {**metadata(args, provenance, "layout_domain_classifier"),
                    "model_state_dict": classifier.state_dict(), "best_epoch": epoch, "best_validation": metrics})
            log(args.output/"classifier_history.jsonl", {"epoch": epoch, "heldout": metrics, "saved_best": improved})
            if stale >= args.patience:
                break
    if args.stage in {"shifter", "both"}:
        classifier_path = args.classifier_checkpoint or args.output/"classifier_best.pt"
        classifier, checkpoint = load_classifier(classifier_path, args.device, freeze=True)
        if checkpoint["provenance"] != provenance:
            raise ValueError("Classifier taxonomy, max_objects, or layout split fingerprints differ")
        shifter = BoundedSpatialShifter(**kwargs, center_image_cap=args.center_image_cap,
            center_box_fraction=args.center_box_fraction, size_fraction_cap=args.size_fraction_cap).to(args.device)
        indices = {split: [i for i, row in enumerate(data.records) if row["domain"] == "source" and row["objects"]]
                   for split, data in datasets.items()}
        if any(not value for value in indices.values()):
            raise ValueError("Nonempty source layouts required in train and heldout")
        template = {**metadata(args, provenance, "bounded_spatial_shifter"),
            "center_image_cap": args.center_image_cap, "center_box_fraction": args.center_box_fraction,
            "size_fraction_cap": args.size_fraction_cap}
        optimizer = torch.optim.AdamW(shifter.parameters(), lr=args.shifter_lr, weight_decay=1e-4)
        best_metrics = evaluate_shifter(shifter, classifier, datasets["heldout"], indices["heldout"], args)
        best, stale = best_metrics["objective"], 0
        save(args.output/"shifter_best.pt", {**template, "predictor_state_dict": shifter.state_dict(), "best_epoch": 0, "best_validation": best_metrics})
        log(args.output/"shifter_history.jsonl", {"epoch": 0, "identity_baseline": True, "heldout": best_metrics, "saved_best": True})
        for epoch in range(1, args.shifter_epochs+1):
            shifter.train()
            for features, mask, _ in loader(datasets["train"], args, indices["train"], True, args.seed+epoch):
                features, mask = features.to(args.device), mask.to(args.device)
                objective, _ = objective_terms(shifter, classifier, features, mask, args)
                if not torch.isfinite(objective):
                    raise RuntimeError("Non-finite shifter objective")
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(shifter.parameters(), 1.)
                optimizer.step()
            metrics = evaluate_shifter(shifter, classifier, datasets["heldout"], indices["heldout"], args)
            improved = metrics["objective"] < best-1e-7
            stale = 0 if improved else stale+1
            if improved:
                best = metrics["objective"]
                save(args.output/"shifter_best.pt", {**template, "predictor_state_dict": shifter.state_dict(), "best_epoch": epoch, "best_validation": metrics})
            log(args.output/"shifter_history.jsonl", {"epoch": epoch, "heldout": metrics, "saved_best": improved})
            if stale >= args.patience:
                break
        if any(parameter.grad is not None for parameter in classifier.parameters()):
            raise RuntimeError("Frozen classifier accumulated gradients")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("classifier", "shifter", "both"), default="both")
    parser.add_argument("--classifier-checkpoint", type=Path)
    parser.add_argument("--max-objects", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--classifier-epochs", type=int, default=40)
    parser.add_argument("--shifter-epochs", type=int, default=30)
    parser.add_argument("--classifier-lr", type=float, default=1e-4)
    parser.add_argument("--shifter-lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--center-image-cap", type=float, default=0.02)
    parser.add_argument("--center-box-fraction", type=float, default=0.10)
    parser.add_argument("--size-fraction-cap", type=float, default=0.05)
    parser.add_argument("--displacement-weight", type=float, default=10.0)
    parser.add_argument("--iou-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.max_objects, args.classifier_epochs, args.shifter_epochs, args.patience, args.torch_threads) < 1 or args.batch_size % 2:
        raise ValueError("Counts must be positive and batch size even")
    if args.hidden_dim % args.heads or args.displacement_weight < 0 or args.iou_weight < 0:
        raise ValueError("Invalid attention dimensions or negative regularization weights")
    train(args)


if __name__ == "__main__":
    main()
