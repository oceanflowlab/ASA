# ASA generation

This folder keeps the original `main.py`, `build_pipelines.py`,
`modules/transfer_image.py`, `datasets/`, and `utils/` organization. Run commands
from the repository root. Keep model weights and datasets outside the code.
Use **Python 3.10 or newer** in a dedicated generation environment.
Generation reads local SD3.5 weights and fixed prompts; no VLM, Qwen, or API
credentials are needed.

```bash
pip install -r generation/requirements.txt
python -B generation/main.py --benchmark voc-clipart \
  --data-root /data --model-path /models/stable-diffusion-3.5-medium \
  --output /data/generated/voc_clipart --layout-mode source
```

`--layout-mode source` is the default. Adaptation adds `--layout-mode adapt
--layout-checkpoint /models/voc_clipart/shifter_best.pt`. Each generated image
independently uses the shifter with probability **0.2**. Other images retain
source layouts and skip the shifter forward pass. A stable key comprising the
seed, source image ID, and image variant preserves decisions on resume. Layout
inference precedes object size/overlap filtering. The checkpoint's largest
`max_objects` objects form its context; overflow objects retain source geometry.
Exported COCO categories and source category IDs remain unchanged. Saved boxes
and recomputed area retain floating precision; raster masks/crops use integers.

| `--benchmark` | Source folder | Target folder | Pipeline |
|---|---|---|---|
| `voc-clipart` | `VOC0712` | `clipart` | Artistic foreground/background |
| `voc-watercolor` | `VOC0712_6` | `watercolor` | Artistic foreground/background |
| `sim10k-cityscapes` | `sim10k` | `cityscapes_car_only` | Road reference, car only |
| `cityscapes-foggy` | `cityscapes` | `foggy_cityscapes` | Road reference |

The default split is `train`. Source COCO annotations default to
`<data-root>/<source>/annotations/<source>_train_cocostyle.json`. Source image
folders are `JPEGImages` or `leftImg8bit/train`. Override them with
`--source-annotations` and `--source-images`. Road target references come from
target training image directories, overridden by `--target-images` and optional
`--target-list` (relative filenames). Road references never read target GT.
Artistic generation needs target images only through an optional crop bank.

`--dry-run` checks source records/paths and counts deterministic image decisions
without diffusion loading or writes. Its eligibility count uses source geometry.
Repeat the command to resume; `--max-images` may increase while generation
settings must match. Use one writer per output folder. Outputs are:

- `JPEGImages/*.jpg`
- `annotations/<output-folder-name>_train_cocostyle.json`
- `generation.json`: committed keys, prompts, seeds, layout choices, crop
  provenance, and configuration. Keep it for resume.

The SD3.5 loader retains original fp16 CLIP/transformer/VAE and int8 T5 loading.
A CUDA environment and complete local SD3.5 component directory are required.
Requirements pin versions read from the original environment; install the torch
CUDA wheel appropriate for your machine (original build: `2.4.0+cu118`). No
checkpoint is bundled.

## Target crop bank

Use the preprocessed Clipart and Watercolor target instance banks from [ASA_data](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data). Place them under `<data-root>/crops/clipart/` and `<data-root>/crops/watercolor/`, as shown in the [main README](../README.md#target-instance-crops). Each bank contains the existing target GT crops, an index, and precomputed VAE features for target instance pasting.

For additional benchmarks such as Cityscapes → Foggy Cityscapes and Sim10k → Cityscapes, obtain target-domain predictions with a baseline DAOD model and use [`crop_foreground.py`](crop_foreground.py) to crop instances from its scored COCO predictions.

Generation reads the selected directory through `--crop-bank`. Last-object replacement probability defaults to 0.5 (`--target-paste-rate`); matching uses the original raw VAE encoder features and top-10% cosine candidates. The supplied feature tensors are reused directly. Without a bank, all objects use foreground inpainting.

## Train layout adaptation

Optional for source mode. Layout training uses **source GT and scored target
pseudo labels**, never the crop bank or target GT annotations.

Download and extract the supplied pseudo-label ZIP for your benchmark; it includes the matching training manifest.

The manifest contains `image_id`, relative `file_name`, `width`, `height`, and
`split: "train"`. Provide predictions for exactly those image IDs, including
empty detection records. Canonical pseudo JSONL is:

```json
{"image_id":"example","width":640,"height":480,"split":"train","objects":[{"category_name":"car","bbox_xyxy":[10.2,20.1,80.9,90.3],"score":0.9}]}
```

Scored COCO objects are also accepted, using category names and a score on each
annotation. Original canonical pseudo JSONL with extra metadata is supported.
Category IDs in source/target may differ: training maps them by name.

```bash
python -B -m generation.layout.prepare --benchmark voc-clipart \
  --source-annotations /data/VOC0712/annotations/VOC0712_train_cocostyle.json \
  --target-pseudo outputs/layout_pseudo/voc_clipart/target_pseudo.jsonl \
  --target-manifest outputs/layout_pseudo/voc_clipart/target_train.jsonl \
  --score-threshold 0 --output /data/layout/voc_clipart
python -B -m generation.layout.train --data /data/layout/voc_clipart \
  --output /models/voc_clipart --device cuda
```

Preparation holds out 20% of each domain by image, records input hashes, and
keeps empty target layouts. Training learns a domain classifier, freezes it,
and trains a shifter against it with bounded center/size motion and
movement/IoU regularization. Model state dictionaries follow existing layout
training code. Identity remains a candidate if training does not improve its
heldout objective. Outputs: `classifier_best.pt`, `shifter_best.pt`, training
metadata, and JSONL histories. Existing bounded shifter checkpoints with an
ordered taxonomy are supported; old corner-delta predictors are incompatible.
Training diagnostics do not establish detector accuracy.

The artistic diffusion function bodies come from the already running offline
runtime. The road pipeline retains original resize calls and reference latent
normalization; layout text is generated locally. CPU checks cover original
runtime-call equivalence, road calls, resume, category/float annotation
preservation, existing checkpoint loading, and real tiny layout optimization.
Full CUDA generation requires sufficient free memory and local model weights.

### Released layout training assets

Preprocessed target pseudo labels, matching training manifests, pretrained shifters, and their download/placement instructions are listed in [Optional layout training](../README.md#optional-layout-training). The released labels are already filtered; use `--score-threshold 0` when preparing them. The released filtering thresholds were selected using target-GT diagnostics before packaging; training from these ZIPs does not repeat that selection.
