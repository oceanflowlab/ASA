"""Checkpoint-compatible shifter adapter with explicit semantic category mapping."""
from __future__ import annotations

import numpy as np
import torch

from .models import FEATURE_SPEC, load_shifter


class LayoutAdapter:
    def __init__(self, checkpoint, device="cpu"):
        self.model, metadata = load_shifter(checkpoint, device)
        self.device = torch.device(device)
        self.taxonomy = metadata.get("provenance", {}).get("taxonomy", metadata.get("taxonomy"))
        if not self.taxonomy or len(self.taxonomy) != len(set(self.taxonomy)) or len(self.taxonomy) != metadata["num_categories"]:
            raise ValueError("Checkpoint needs its ordered canonical taxonomy")
        if metadata.get("feature_spec") != FEATURE_SPEC:
            raise ValueError("Checkpoint feature specification is incompatible")
        self.category_ids = {name: index for index, name in enumerate(self.taxonomy)}

    @torch.inference_mode()
    def __call__(self, boxes, labels, size):
        """Use the complete source layout before generation-size/overlap filtering.

        The largest max_objects boxes form the trained context. Overflow boxes
        retain source coordinates, matching the validated generation runtime.
        """
        if len(boxes) == 0:
            return boxes.copy()
        unknown = set(labels)-set(self.category_ids)
        if unknown:
            raise ValueError(f"Source labels absent from shifter taxonomy: {sorted(unknown)}")
        width, height = size
        order = sorted(range(len(boxes)), key=lambda i: (-float(np.prod(boxes[i, 2:]-boxes[i, :2])), self.category_ids[labels[i]], list(boxes[i])))
        selected = order[:self.model.max_objects]
        normalized = np.asarray(boxes, dtype=np.float64)[selected]/np.array([width, height, width, height])
        features = torch.zeros((1, len(selected), 6), dtype=torch.float32, device=self.device)
        features[0, :, :4] = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        features[0, :, 4] = (features[0, :, 2]-features[0, :, 0])*(features[0, :, 3]-features[0, :, 1])
        features[0, :, 5] = torch.tensor([self.category_ids[labels[index]] for index in selected], device=self.device)
        mask = torch.ones((1, len(selected)), dtype=torch.bool, device=self.device)
        shifted = self.model.apply(features, mask)[0, :, :4].double().cpu().numpy()
        result = np.asarray(boxes, dtype=np.float64).copy()
        result[selected] = shifted*np.array([width, height, width, height], dtype=np.float64)
        return result
