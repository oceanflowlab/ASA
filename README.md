<div align="center">

<h1>Appearance and Structure-aligned<br>Image Generation For Domain Adaptive Object Detection</h1>

<h3>AAAI2027</h3>

<p><strong>Zhu Xu, Zijing Zhao, Qingchao Chen, Yang Liu</strong></p>

<p>
  <a href="https://xzpku.github.io/ASA.github.io/"><img src="https://img.shields.io/badge/Project-Page-4C8BF5?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data"><img src="https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Datasets"></a>
  <a href="https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model"><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Models"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Implementation-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Implementation"></a>
</p>

<p>
  <a href="#introduction">Introduction</a> ·
  <a href="#method-overview">Method Overview</a> ·
  <a href="#image-generation">Image Generation</a> ·
  <a href="#mrt-training">Model Training</a>
</p>

</div>

<a id="introduction"></a>

## 🧭 Introduction

Domain Adaptive Object Detection (DAOD) transfers a detector from a labeled source domain to a target domain with different visual characteristics. Most approaches address this gap through detector learning, such as feature alignment and self-training. **ASA explores a complementary direction: generating labeled, target-domain-like images that can be used by existing DAOD methods.**

Effective generation requires more than a change in visual style. The images must match target-domain appearance while preserving object categories and bounding-box locations. Style transfer can alter objects or their layouts, while layout-conditioned synthesis may not capture the appearance of target instances. A second gap lies in **scene structure**: source and target domains can have different object scales and spatial distributions. Images that look like the target domain may therefore still carry source-specific layout statistics.

We propose **Appearance and Structure-Aligned Image Generation (ASA)** to address these requirements through two complementary modules. Its main contributions are:

- **Data generation for DAOD.** ASA produces images paired with detection annotations and complements existing adaptation methods without requiring a new detector architecture.
- **Appearance alignment with layout control.** Progressive foreground inpainting and feature-matched target instance pasting transfer instance appearance within the desired boxes. Background inpainting and latent refinement then improve the coherence of the full image.
- **Structure alignment with flexible generation.** A lightweight layout encoder, domain classifier, and shifter learn target-like layout statistics from target pseudo layouts. Adapting diverse source layouts avoids restricting generation to a small set of copied target layouts. ASA supports both a source-layout mode with no additional model training and an adapted-layout mode with lightweight layout learning.

<details>
<summary><strong>📐 Motivation: source and target domains also differ in scene structure</strong></summary>

The object-area and center-position distributions below illustrate the layout gap between VOC and Clipart that motivates structure alignment.

<table>
  <tr>
    <td align="center" width="50%"><img src="assets/area.png" alt="Object area ratio distributions for source and target domains" width="100%"><br><em>Object area ratios</em></td>
    <td align="center" width="50%"><img src="assets/center_compare.png" alt="Object center position distributions for source and target domains" width="100%"><br><em>Object center positions</em></td>
  </tr>
</table>

</details>

<a id="method-overview"></a>

## 🧩 Method Overview

<p align="center">
  <img src="assets/method.png" alt="ASA: structure alignment followed by foreground and background appearance alignment" width="100%">
</p>
<p align="center"><em>ASA combines appearance alignment with optional structure alignment to generate target-domain-like images paired with object detection annotations.</em></p>

1. **Choose the layout.** Use the labeled source layout directly, or adjust it with the layout adapter. A domain classifier distinguishes source layouts from target pseudo layouts; the shifter learns regularized spatial adjustments that confuse the classifier while retaining object categories.
2. **Align foreground appearance.** The appearance module progressively places instances in the desired layout, using text-conditioned inpainting or visually matched target instance pasting.
3. **Complete and refine the image.** Background inpainting completes the scene, and latent normalization/refinement reduces inconsistencies between foreground and background. The resulting image and its layout form a labeled training pair for DAOD.

| Generation mode | Layout | Additional training |
|---|---|---|
| **Source layout** · default | Original source boxes and categories | None for the generation or layout models |
| **Adapted layout** · optional | Small spatial adjustments learned from target pseudo layouts | Lightweight layout classifier and shifter |

This release provides the image-generation pipeline and **MRT** training/evaluation for VOC → Clipart, VOC → Watercolor, Sim10k → Cityscapes, and Cityscapes → Foggy Cityscapes benchmarks. 

## Table of Contents

- 🧭 [Introduction](#introduction)
- 🧩 [Method Overview](#method-overview)
- 🧰 [Installation](#installation)
- 🗂️ [Data Preparation](#data-preparation)
- 🎨 [Image Generation](#image-generation)
- 🔄 [Optional Layout Training](#optional-layout-training)
- 🚀 [MRT Training](#mrt-training)
- 🏆 [Model Zoo](#model-zoo)
- 📊 [Evaluation](#evaluation)
- 🙏 [Acknowledgements](#acknowledgements)

---

<a id="installation"></a>

## 🧰 Installation

We use separate environments for image generation and DAOD training. The following environments have been tested on NVIDIA RTX 4090 GPUs.


```bash
# Image generation: Python 3.10, PyTorch 2.4.0, CUDA 11.8.
conda create -n asa-generation python=3.10 -y
conda activate asa-generation
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r generation/requirements.txt

# Detection training and evaluation: Python 3.8, PyTorch 2.0.1, CUDA 11.8.
conda create -n asa-mrt python=3.8 -y
conda activate asa-mrt
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r daod/requirements.txt
```

Compile the Deformable DETR operator in the MRT environment on a CUDA machine:

```bash
cd daod/models/ops
bash make.sh
python test.py
cd ../../..
```

The extension build requires a working CUDA toolkit (`nvcc` and `CUDA_HOME`), a compatible C++ compiler, and a visible CUDA GPU. Rebuild the operator after changing the PyTorch or CUDA environment.

<a id="data-preparation"></a>

## 🗂️ Data preparation

Download the original benchmark datasets and organize their images and COCO annotations under one data root. Use the exact directory names below. The detector reads **COCO JSON**, so raw VOC XML and Cityscapes polygon annotations must be converted first. Category IDs and category names must agree across each source, target, and generated dataset.
See optional [annotation preparation helper](docs/annotations.md)  for explicit split selection and the category IDs details. The data should be organized as follows:

```text
data/
├── VOC0712/
│   ├── JPEGImages/
│   └── annotations/
│       ├── VOC0712_train_cocostyle.json
│       └── VOC0712_val_cocostyle.json
├── VOC0712_6/
│   ├── JPEGImages/                        
│   └── annotations/
│       ├── VOC0712_6_train_cocostyle.json
│       └── VOC0712_6_val_cocostyle.json
├── clipart/
│   ├── JPEGImages/
│   └── annotations/
│       ├── clipart_train_cocostyle.json
│       └── clipart_val_cocostyle.json
├── watercolor/
│   ├── JPEGImages/
│   └── annotations/
│       ├── watercolor_train_cocostyle.json
│       └── watercolor_val_cocostyle.json
├── cityscapes/
│   ├── leftImg8bit/{train,val}/
│   └── annotations/
│       ├── cityscapes_train_cocostyle.json
│       └── cityscapes_val_cocostyle.json
├── cityscapes_car_only/
│   ├── leftImg8bit/                       
│   └── annotations/
│       ├── cityscapes_car_only_train_cocostyle.json
│       └── cityscapes_car_only_val_cocostyle.json
├── foggy_cityscapes/
│   ├── leftImg8bit_foggy/{train,val}/
│   ├── leftImg8bit -> leftImg8bit_foggy
│   └── annotations/
│       ├── foggy_cityscapes_train_cocostyle.json
│       └── foggy_cityscapes_val_cocostyle.json
├── sim10k/
│   ├── JPEGImages/
│   └── annotations/
│       └── sim10k_train_cocostyle.json
├── crops/
│   ├── clipart/                          # Preprocessed target instances and features.
│   └── watercolor/                       # Preprocessed target instances and features.
├── inpaintda_voc2clip/
│   ├── JPEGImages/
│   └── annotations/
│       ├── inpaintda_voc2clip_train_cocostyle.json
│       └── inpaintda_voc2clip_val_cocostyle.json
├── inpaintda_voc2water/
│   ├── JPEGImages/
│   └── annotations/
│       ├── inpaintda_voc2water_train_cocostyle.json
│       └── inpaintda_voc2water_val_cocostyle.json
├── inpaintda_city2foggy/
│   ├── JPEGImages/
│   └── annotations/
│       ├── inpaintda_city2foggy_train_cocostyle.json
│       └── inpaintda_city2foggy_val_cocostyle.json
└── inpaintda_sim2city/
    ├── JPEGImages/
    └── annotations/
        ├── inpaintda_sim2city_train_cocostyle.json
        └── inpaintda_sim2city_val_cocostyle.json
```

The six-class VOC subset is used for VOC → Watercolor; Sim10k → Cityscapes uses the car-only Cityscapes annotations. 

### Generated datasets

Download the archives from [ASA_data](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data) and extract them under `$DATA_ROOT`, keeping each top-level dataset directory.

| Benchmark | Generated dataset | Train / val records | Download |
|---|---|---:|---|
| VOC → Clipart | `inpaintda_voc2clip` | 5,001 / 500 | [ZIP](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/inpaintda_voc2clip.zip) |
| VOC → Watercolor | `inpaintda_voc2water` | 5,000 / 4,826 | [ZIP](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/inpaintda_voc2water.zip) |
| Sim10k → Cityscapes | `inpaintda_sim2city` | 2,000 / 500 | [ZIP](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/inpaintda_sim2city.zip) |
| Cityscapes → Foggy Cityscapes | `inpaintda_city2foggy` | 1,500 / 500 | [ZIP](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/inpaintda_city2foggy.zip) |

For quick start for DAOD training, you can use our sample data above.

<a id="image-generation"></a>

## 🎨 Image generation

Download [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) into a complete local Diffusers model directory and activate `asa-generation`. 

```bash
export DATA_ROOT=/path/to/data
export SD35_MODEL=/path/to/stable-diffusion-3.5-medium
```

### Target instance crops

We pre-process target training instances using MRT as DAOD model and provide the crops and features for **target instance pasting**. Download the archives below and extract them under `$DATA_ROOT`:

| Target domain | Preprocessed instances | Placement |
|---|---|---|
| Clipart | [clipart_target_instances.zip](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/clipart_target_instances.zip) | `$DATA_ROOT/crops/clipart/` |
| Watercolor | [watercolor_target_instances.zip](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/watercolor_target_instances.zip) | `$DATA_ROOT/crops/watercolor/` |

Each directory contains the instance images, `index.json`, and precomputed `features.pt`.
For additional benchmarks such as Cityscapes → Foggy Cityscapes and Sim10k → Cityscapes, obtain target-domain predictions with a baseline DAOD model and use [`generation/crop_foreground.py`](generation/crop_foreground.py) to crop instances from its scored COCO predictions.

### Generate with source layouts

The following examples generate up to 8,000 images per job. Source layout is the default.

```bash
python -B generation/main.py \
  --benchmark voc-clipart \
  --data-root "$DATA_ROOT" \
  --model-path "$SD35_MODEL" \
  --output "$DATA_ROOT/inpaintda_voc2clip_yours" \
  --crop-bank "$DATA_ROOT/crops/clipart" \
  --layout-mode source --max-images 8000

python -B generation/main.py \
  --benchmark voc-watercolor \
  --data-root "$DATA_ROOT" \
  --model-path "$SD35_MODEL" \
  --output "$DATA_ROOT/inpaintda_voc2water_yours" \
  --crop-bank "$DATA_ROOT/crops/watercolor" \
  --layout-mode source --max-images 8000

```

To use a trained layout adapter, replace the source-layout option with:

```bash
--layout-mode adapt --layout-checkpoint /path/to/shifter_best.pt
```

Adapted mode selects the shifter for generation. The output contains `JPEGImages/`, COCO annotations, and `generation.json` for resumable generation. Keep that state file and rerun the same command to resume. See [generation details](generation/README.md) for path overrides and generation controls.

<a id="optional-layout-training"></a>

### layout training (Optional)

For adapted model generation, you can train a predictor and shifter for each benchmark. We provide pre-processed target-domain pesudo layout data and trained shifter checkpoint below.


| Benchmark | Target pseudo labels | Trained layout shifter |
|---|---|---|
| VOC → Clipart | [Download ZIP](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/layout/voc_clipart_target_pseudo.zip) | [shifter_best.pt](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model/resolve/main/layout/voc_clipart/shifter_best.pt) |
| VOC → Watercolor | [Download ZIP](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/layout/voc_watercolor_target_pseudo.zip) | [shifter_best.pt](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model/resolve/main/layout/voc_watercolor/shifter_best.pt) |
| SIM10k → Cityscapes | [Download ZIP](https://huggingface.co/datasets/xzzzzzzzzzzzzzz/ASA_data/resolve/main/layout/sim10k_cityscapes_target_pseudo.zip) | [shifter_best.pt](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model/resolve/main/layout/sim10k_cityscapes/shifter_best.pt) |

Extract the ZIPs into `outputs/layout_pseudo/` and place each shifter at `outputs/layout_models/<pair>/shifter_best.pt`. 

To train from the supplied labels and matching manifest, for VOC → Clipart run:

```bash
conda activate asa-generation
python -B -m generation.layout.prepare \
  --benchmark voc-clipart \
  --source-annotations "$DATA_ROOT/VOC0712/annotations/VOC0712_train_cocostyle.json" \
  --target-pseudo outputs/layout_pseudo/voc_clipart/target_pseudo.jsonl \
  --target-manifest outputs/layout_pseudo/voc_clipart/target_train.jsonl \
  --score-threshold 0 \
  --output outputs/layout/voc_clipart

python -B -m generation.layout.train \
  --data outputs/layout/voc_clipart \
  --output outputs/layout_models/voc_clipart \
  --device cuda
```

To skip layout training, download our trained corresponding shifter and add `--layout-mode adapt --layout-checkpoint outputs/layout_models/voc_clipart/shifter_best.pt` to the generation command. 

<a id="mrt-training"></a>

## 🚀 MRT training

We provide the script of DAOD training using generated data by ASA, based on DAOD model MRT:

Activate `asa-mrt`. 
For complete model training from scratch, you can run following commands,

```bash
cd ./daod 
./configs/def-detr-base/voc2clip/all.sh
## for VOC2water
./configs/def-detr-base/voc2water/all.sh
## for sim2city
./configs/def-detr-base/sim2city/all.sh
## for city2foggy
./configs/def-detr-base/city2foggy/all.sh
```
For pretrained initialization, place [resnet50-11ad3fa6.pth](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) and [pytorch_model.bin](https://huggingface.co/SenseTime/deformable-detr/resolve/main/pytorch_model.bin) in the initialization directory. 


For VOC2CLIP and VOC2water benchmark, we also provide a quicker version with following commands, which fine-tunes from the official checkpoint of MRT:

```bash
cd daod
## for VOC2CLIP
./configs/def-detr-base/voc2clip/ASA.sh
## for VOC2water
./configs/def-detr-base/voc2water/ASA.sh
```




<a id="evaluation"></a>

## 📊 Evaluation

Evaluate script is 
```
## for VOC2CLIP
./configs/def-detr-base/voc2clip/eval.sh
## for VOC2water
./configs/def-detr-base/voc2water/eval.sh
## for sim2city
./configs/def-detr-base/sim2city/eval.sh
## for city2foggy
./configs/def-detr-base/city2foggy/eval.sh
```

, or you can also use:

```bash
CUDA_VISIBLE_DEVICES=0 python daod/evaluate.py \
  --benchmark voc2clip \
  --checkpoint checkpoints/voc2clip/model_best.pth \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/eval/voc2clip \
  --batch-size 4 --num-workers 2
```
The reproduced performance should be like follows:

<a id="model-zoo"></a>

## 🏆 Model zoo
We provide trained model checkpoint for each benchmark below, download MRT + ASA checkpoints from [ASA_model](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model). Keep the benchmark subdirectories under a local `checkpoints/` directory. AP50 is evaluated on the original target validation split; Sim10k → Cityscapes reports the car category.

| Benchmark | Target validation dataset | Measured AP50 | Checkpoint |
|---|---|---:|---|
| VOC → Clipart | `clipart` | 40.71 | [voc2clip/model_best.pth](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model/resolve/main/voc2clip/model_best.pth) |
| VOC → Watercolor | `watercolor` | 42.84 | [voc2water/model_best.pth](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model/resolve/main/voc2water/model_best.pth) |
| Sim10k → Cityscapes | `cityscapes_car_only` | 63.50 | [sim2city/model_best.pth](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model/resolve/main/sim2city/model_best.pth) |
| Cityscapes → Foggy Cityscapes | `foggy_cityscapes` | 55.81 | [city2foggy/model_best.pth](https://huggingface.co/xzzzzzzzzzzzzzz/ASA_model/resolve/main/city2foggy/model_best.pth) |

<a id="acknowledgements"></a>

## Citation 
``
bibtex
``

## 🙏 Acknowledgements

This code builds on [MRT](https://github.com/JeremyZhao1998/MRT-release), [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR), and [Diffusers](https://github.com/huggingface/diffusers), and uses Stable Diffusion 3.5 Medium for image generation. We thank their authors and maintainers.
