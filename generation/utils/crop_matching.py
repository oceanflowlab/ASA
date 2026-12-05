"""VAE feature matching for an explicitly labeled portable target crop bank."""
from pathlib import Path
import torch
from PIL import Image

from ..data import read_json, resolve_image


class CropBank:
    def __init__(self, root=None):
        self.root = Path(root) if root else None
        self.index = read_json(self.root/"index.json") if self.root else {"categories": {}, "label_source": None}
        self.entries = self.index["categories"]
        self.features = {}
        if self.root and self.index.get("label_source") not in {"ground-truth", "predictions"}:
            raise ValueError("Crop bank must identify ground-truth or predictions as its label source")
        if self.root and self.index.get("feature_file"):
            stored = torch.load(resolve_image(self.root, self.index["feature_file"]),
                                map_location="cpu", weights_only=True)
            for label, entries in self.entries.items():
                values = stored.get(label)
                if values is None and not entries:
                    continue
                if not isinstance(values, torch.Tensor) or len(values) != len(entries):
                    raise ValueError(f"Crop feature/name count mismatch: {label}")
                if entries:
                    self.features[label] = torch.nn.functional.normalize(
                        values.float().reshape(len(entries), -1), dim=-1)

    @staticmethod
    @torch.inference_mode()
    def feature(image, pipe):
        tensor = pipe.image_processor.preprocess(image.resize((256, 256)))
        # Same raw VAE encoder moments and flattening as the original runtime.
        encoded = pipe.vae._encode(tensor.to(device=pipe.vae.device, dtype=pipe.vae.dtype))
        return torch.nn.functional.normalize(encoded.flatten().float(), dim=0).cpu()

    def select(self, label, source_crop, pipe, count, rng):
        entries = self.entries.get(label, [])
        if not entries:
            return [], {"requested": True, "used": False, "reason": "empty_crop_category", "label": label}
        if label not in self.features:
            vectors = []
            for item in entries:
                with Image.open(resolve_image(self.root, item["file_name"])) as image:
                    vectors.append(self.feature(image.convert("RGB"), pipe))
            self.features[label] = torch.stack(vectors)
        query = self.feature(source_crop, pipe)
        features = self.features[label]
        if features.shape[1] != len(query):
            raise ValueError("Crop feature dimension differs from source VAE feature")
        scores = features @ query
        top = torch.argsort(scores, descending=True)[:max(1, int(len(entries)*.1), count)].tolist()
        indices = rng.sample(top, count) if len(top) >= count else rng.choices(top, k=count)
        selected, crops = [entries[index]["file_name"] for index in indices], []
        for name in selected:
            with Image.open(resolve_image(self.root, name)) as image:
                crops.append(image.convert("RGB"))
        return crops, {"requested": True, "used": True, "label": label, "selected_crop_paths": selected,
            "label_source": self.index["label_source"], "target_gt_used": self.index["label_source"] == "ground-truth"}
