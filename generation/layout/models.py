"""Layout classifier and conservative spatial layout adaptation.

Features are [x1, y1, x2, y2, area, canonical_category_id] in [0, 1]
image coordinates. ``mask`` is true only for real objects. The classifier
retains the parameter names of train_domain_classifier_allin.py; new shifter
checkpoints intentionally have a distinct model kind from the old corner and
independent-area predictor.
"""

from __future__ import annotations

import sys
sys.dont_write_bytecode = True

from pathlib import Path
from typing import Any

import torch
from torch import nn

FEATURE_SPEC = "xyxy_normalized_area_category_v1"


def _masked_features(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Mask before embedding: even arbitrary/NaN padding must have no effect.
    return torch.where(mask.unsqueeze(-1), features, torch.zeros_like(features))


def _encoder(d_model: int, heads: int, feedforward: int, dropout: float, layers: int) -> nn.Module:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=heads, dim_feedforward=feedforward,
        dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)


def _tokens_and_padding(embeddings: torch.Tensor, cls_token: torch.Tensor,
                        mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch = embeddings.shape[0]
    tokens = torch.cat([cls_token.expand(batch, 1, -1), embeddings], dim=1)
    padding = torch.cat([
        torch.zeros(batch, 1, dtype=torch.bool, device=mask.device), ~mask,
    ], dim=1)
    return tokens, padding


class TinyDomainTransformer(nn.Module):
    """Permutation-invariant classifier; source=0, MRT pseudo target=1."""

    def __init__(self, num_categories: int, max_objects: int, d_model: int = 128,
                 num_layers: int = 2, num_heads: int = 4,
                 dim_feedforward: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.max_objects = max_objects
        self.box_mlp = nn.Sequential(nn.Linear(5, d_model), nn.ReLU(inplace=True),
                                     nn.Linear(d_model, d_model))
        self.category_embedding = nn.Embedding(num_categories, d_model)
        self.box_norm = nn.LayerNorm(d_model)
        self.category_norm = nn.LayerNorm(d_model)
        self.fusion_logit = nn.Parameter(torch.tensor(0.0))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.encoder = _encoder(d_model, num_heads, dim_feedforward, dropout, num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model // 2, 1),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        features = _masked_features(features, mask)
        categories = features[..., 5].long()
        box_feat = self.box_norm(self.box_mlp(features[..., :5]))
        category_feat = self.category_norm(self.category_embedding(categories))
        box_weight = torch.sigmoid(self.fusion_logit)
        embeddings = box_weight * box_feat + (1.0 - box_weight) * category_feat
        tokens, padding = _tokens_and_padding(embeddings, self.cls_token, mask)
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        return self.head(encoded[:, 0]).squeeze(-1)


def center_shift_cap(features: torch.Tensor, mask: torch.Tensor,
                     image_cap: float = 0.02, box_fraction: float = 0.10) -> torch.Tensor:
    """Per-axis hard cap min(image fraction, box width/height fraction)."""
    sizes = (features[..., 2:4] - features[..., :2]).clamp_min(0)
    cap = torch.minimum(sizes * box_fraction, torch.full_like(sizes, image_cap))
    return torch.where(mask.unsqueeze(-1), cap, torch.zeros_like(cap))


def apply_spatial_delta(features: torch.Tensor, delta: torch.Tensor,
                        mask: torch.Tensor, image_cap: float = 0.02,
                        box_fraction: float = 0.10,
                        size_fraction_cap: float = 0.05) -> torch.Tensor:
    """Project [dx, dy, relative_width_change, relative_height_change].

    Size first projects to the interval feasible within the center-motion
    bounds, then the center projects to the interval feasible for that size.
    This jointly enforces both caps at image borders. Area is derived from
    resulting corners; no area or category is predicted independently.
    """
    clean = _masked_features(features, mask)
    cap = center_shift_cap(clean, mask, image_cap, box_fraction)
    original_size = clean[..., 2:4] - clean[..., :2]
    relative_size = delta[..., 2:4].clamp(-size_fraction_cap, size_fraction_cap)
    requested_size = original_size * (1.0 + relative_size)
    minimum_size = original_size * (1.0 - size_fraction_cap)
    maximum_size = torch.minimum(original_size * (1.0 + size_fraction_cap), torch.ones_like(original_size))
    maximum_size = torch.minimum(maximum_size, original_size + 2 * (clean[..., :2] + cap))
    maximum_size = torch.minimum(maximum_size, original_size + 2 * (1.0 - clean[..., 2:4] + cap))
    new_size = torch.maximum(minimum_size, torch.minimum(maximum_size, requested_size))
    half_size_change = 0.5 * (new_size - original_size)
    lower_offset = torch.maximum(-cap, -clean[..., :2] + half_size_change)
    upper_offset = torch.minimum(cap, 1.0 - clean[..., 2:4] - half_size_change)
    offset = torch.maximum(lower_offset, torch.minimum(upper_offset, delta[..., :2]))
    # Applying changes to original corners retains exact identity at zero delta.
    # Clamps remove only floating-point residuals at the boundary.
    new_min = (clean[..., :2] + offset - half_size_change).clamp_min(0)
    new_max = (clean[..., 2:4] + offset + half_size_change).clamp_max(1)
    moved = torch.cat([new_min, new_max], dim=-1)
    actual_size = moved[..., 2:4] - moved[..., :2]
    area = actual_size.prod(-1)
    shifted = torch.cat([moved, area.unsqueeze(-1), clean[..., 5:6]], dim=-1)
    return torch.where(mask.unsqueeze(-1), shifted, torch.zeros_like(shifted))


class BoundedSpatialShifter(nn.Module):
    """Set transformer initialized to identity, with bounded center and size."""

    def __init__(self, num_categories: int, max_objects: int, d_model: int = 128,
                 num_layers: int = 2, num_heads: int = 4,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 center_image_cap: float = 0.02, center_box_fraction: float = 0.10,
                 size_fraction_cap: float = 0.05) -> None:
        super().__init__()
        if not 0 < center_image_cap <= 0.5 or not 0 < center_box_fraction <= 0.5:
            raise ValueError("Center caps must be > 0 and <= 0.5")
        if not 0 <= size_fraction_cap <= 0.5:
            raise ValueError("Size fraction cap must be >= 0 and <= 0.5")
        self.max_objects = max_objects
        self.center_image_cap = center_image_cap
        self.center_box_fraction = center_box_fraction
        self.size_fraction_cap = size_fraction_cap
        self.input_proj = nn.Linear(5, d_model)
        self.category_embedding = nn.Embedding(num_categories, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.encoder = _encoder(d_model, num_heads, dim_feedforward, dropout, num_layers)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, 4),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        clean = _masked_features(features, mask)
        embeddings = self.input_proj(clean[..., :5]) + self.category_embedding(clean[..., 5].long())
        tokens, padding = _tokens_and_padding(embeddings, self.cls_token, mask)
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        cap = center_shift_cap(clean, mask, self.center_image_cap, self.center_box_fraction)
        raw = torch.tanh(self.delta_head(encoded[:, 1:]))
        delta = torch.cat([raw[..., :2] * cap, raw[..., 2:4] * self.size_fraction_cap], dim=-1)
        return torch.where(mask.unsqueeze(-1), delta, torch.zeros_like(delta))

    def apply(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return apply_spatial_delta(features, self(features, mask), mask,
                                   self.center_image_cap, self.center_box_fraction, self.size_fraction_cap)


def box_iou_aligned(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    intersection = (torch.minimum(before[..., 2:4], after[..., 2:4]) -
                    torch.maximum(before[..., :2], after[..., :2])).clamp_min(0).prod(-1)
    area_before = (before[..., 2:4] - before[..., :2]).clamp_min(0).prod(-1)
    area_after = (after[..., 2:4] - after[..., :2]).clamp_min(0).prod(-1)
    return intersection / (area_before + area_after - intersection).clamp_min(torch.finfo(before.dtype).tiny)


def displacement_penalties(before: torch.Tensor, after: torch.Tensor, mask: torch.Tensor,
                           image_cap: float, box_fraction: float,
                           size_fraction_cap: float = 0.05) -> dict[str, torch.Tensor]:
    """Object-weighted penalties on the actual applied motion, ignoring padding."""
    cap = center_shift_cap(before, mask, image_cap, box_fraction)
    displacement = 0.5 * (after[..., :2] + after[..., 2:4]) - 0.5 * (before[..., :2] + before[..., 2:4])
    relative_to_cap = displacement / cap.clamp_min(1e-12)
    count = mask.sum().clamp_min(1)
    movement = (relative_to_cap.square().mean(-1) * mask).sum() / count
    original_size = before[..., 2:4] - before[..., :2]
    actual_size = after[..., 2:4] - after[..., :2]
    relative_size_change = (actual_size - original_size) / original_size.clamp_min(1e-12)
    normalized_size = relative_size_change / size_fraction_cap if size_fraction_cap else relative_size_change * 0
    size_penalty = (normalized_size.square().mean(-1) * mask).sum() / count
    iou_difference = 1.0 - box_iou_aligned(before[..., :4], after[..., :4])
    overlap = (iou_difference * mask).sum() / count
    # Squaring removes the linear |motion| cusp of 1-IoU at identity. Keep the
    # raw value for reporting, while optimization uses this smooth-at-zero term.
    squared_overlap = (iou_difference.square() * mask).sum() / count
    return {"cap_normalized_mse": movement, "size_cap_normalized_mse": size_penalty,
            "one_minus_iou": overlap, "squared_one_minus_iou": squared_overlap}


def _model_kwargs(checkpoint: dict[str, Any]) -> dict[str, Any]:
    return dict(num_categories=checkpoint["num_categories"], max_objects=checkpoint["max_objects"],
                d_model=checkpoint["hidden_dim"], num_layers=checkpoint["num_layers"],
                num_heads=checkpoint["num_heads"], dim_feedforward=checkpoint["ffn_dim"],
                dropout=checkpoint["dropout"])


def load_classifier(path: Path | str, device: torch.device | str = "cpu",
                    freeze: bool = True) -> tuple[TinyDomainTransformer, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = TinyDomainTransformer(**_model_kwargs(checkpoint)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.requires_grad_(not freeze)
    return model, checkpoint


def load_shifter(path: Path | str, device: torch.device | str = "cpu") -> tuple[BoundedSpatialShifter, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("model_kind") != "bounded_spatial_shifter":
        raise ValueError("Expected a bounded_spatial_shifter checkpoint; old corner deltas are incompatible")
    model = BoundedSpatialShifter(**_model_kwargs(checkpoint),
                                 center_image_cap=checkpoint["center_image_cap"],
                                 center_box_fraction=checkpoint["center_box_fraction"],
                                 size_fraction_cap=checkpoint["size_fraction_cap"]).to(device)
    model.load_state_dict(checkpoint["predictor_state_dict"])
    model.eval()
    return model, checkpoint
