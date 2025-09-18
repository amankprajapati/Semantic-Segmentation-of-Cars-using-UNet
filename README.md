# Car Segmentation with U-Net (Stanford Cars)

> **TL;DR**: This repo builds **image–mask pairs** from the **Stanford Cars** dataset (using the provided bounding boxes with optional GrabCut refinement) and trains a **U-Net** segmentation model via **transfer learning** with a **pretrained encoder**. Includes a Colab notebook and simple CLI-style scripts/configs.

---

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Repo Structure](#repo-structure)
- [Dataset](#dataset)
- [Environment & Installation](#environment--installation)
- [Quickstart](#quickstart)
- [Data Preparation (Image–Mask Pairs)](#data-preparation-image–mask-pairs)
- [Configuration](#configuration)
- [Training](#training)
- [Evaluation & Metrics](#evaluation--metrics)
- [Inference](#inference)
- [Results (Example)](#results-example)
- [Reproducibility](#reproducibility)
- [Known Limitations](#known-limitations)
- [FAQ](#faq)
- [Citations & Acknowledgments](#citations--acknowledgments)
- [License](#license)

---

## Overview

This project converts the **Stanford Cars** classification dataset (which includes **images** and **bounding boxes**) into **binary segmentation** data (foreground: car; background: non-car). It then trains a **U-Net** model that uses a **pretrained encoder** (e.g., ResNet/EfficientNet) for better convergence and accuracy with limited data.

**What you get:**
- A repeatable **data generation pipeline** for image–mask pairs.
- A **U-Net** training workflow (PyTorch + [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch)).
- Clear **configs**, **CLI examples**, and a **Google Colab notebook** (`Car_Segmentation_UNet_Colab.ipynb`).

---

## Features

- ✔️ **Mask generation from bounding boxes** (fast)  
- ✔️ **Optional GrabCut refinement** using OpenCV for tighter car masks  
- ✔️ **Transfer learning U-Net** with **pretrained encoders** (ImageNet)  
- ✔️ **Albumentations** for strong, reproducible augmentations  
- ✔️ **Mixed precision** training (optional)  
- ✔️ **TensorBoard** logging for losses/metrics  
- ✔️ Simple **config-driven** training (YAML)

---

## Repo Structure

```
.
├── Car_Segmentation_UNet_Colab.ipynb     # End-to-end Colab workflow
├── configs/
│   └── car_unet_resnet34.yaml            # Example training config
├── scripts/
│   ├── make_masks_from_bboxes.py         # Generate masks from bounding boxes (with optional GrabCut)
│   ├── train_unet.py                     # Train loop (SMP U-Net + pretrained encoder)
│   └── infer_unet.py                     # Inference script on images/folders
├── src/
│   ├── data.py                           # Dataset + transforms
│   ├── model.py                          # Model factory (U-Net + encoder)
│   └── utils.py                          # Helpers (metrics, I/O, seeding)
└── data/
    ├── raw/                              # Place original Stanford Cars images and annotations here
    ├── masks/                            # Generated binary masks (PNG 0/1)
    ├── splits/                           # train.txt / val.txt / test.txt (paths or IDs)
    └── processed/                        # (optional) any processed caches
```

> **Note:** File names are illustrative; tweak to match your actual repo if different.

---

## Dataset

- **Source**: *Stanford Cars dataset* (images + bounding boxes).  
- **Task**: Convert bounding boxes to **binary masks** (`1` for car, `0` for background). Optionally refine with **GrabCut** for tighter object boundaries.  
- **Output format**:  
  - Images: original JPEG/PNG.  
  - Masks: single-channel PNG, same H×W as image, pixel values in `{0, 1}`.  

> ⚠️ **Licensing**: Use the dataset under its original license/terms. Do **not** redistribute images here. Add instructions for users to download it themselves.

---

## Environment & Installation

- **Python**: 3.9–3.11
- **Recommended packages**:
  - `torch`, `torchvision` (CUDA optional)
  - `segmentation-models-pytorch` (SMP) + `timm`
  - `albumentations`, `opencv-python`, `numpy`, `pillow`
  - `scikit-learn`, `matplotlib`, `tqdm`, `pyyaml`, `tensorboard`

```bash
# create & activate venv (example)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# install deps
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # pick your CUDA/CPU wheels
pip install segmentation-models-pytorch timm albumentations opencv-python numpy pillow scikit-learn matplotlib tqdm pyyaml tensorboard
```

> On **Colab**, see `Car_Segmentation_UNet_Colab.ipynb` for a turnkey environment.

---

## Quickstart

1. **Download** Stanford Cars dataset (images + annotations). Put them under `data/raw/`.
2. **Generate masks**:
   ```bash
   python scripts/make_masks_from_bboxes.py      --images_dir data/raw/images      --ann_file data/raw/cars_ann.csv      --out_dir data/masks      --mode grabcut   # options: bbox | grabcut
   ```
3. **Create splits** (train/val/test) under `data/splits/` or rely on a script/notebook cell to auto-split.
4. **Train U-Net**:
   ```bash
   python scripts/train_unet.py --config configs/car_unet_resnet34.yaml
   ```
5. **Run inference**:
   ```bash
   python scripts/infer_unet.py      --weights runs/exp_best.pth      --input_dir data/raw/images/test      --out_dir runs/preds_test
   ```

---

## Data Preparation (Image–Mask Pairs)

Two modes are supported:

### 1) **BBox-to-mask** (fast, coarse)
- For each image, fill the provided car bounding box as `1` (car), elsewhere `0`.
- Pros: simple and fast. Cons: rectangular mask may include background.

### 2) **GrabCut refinement** (better boundaries)
- Initialize GrabCut with the bbox and iterate for `n` steps to refine the foreground.
- Produces tighter car masks without hand annotations.

**Example CLI**:
```bash
python scripts/make_masks_from_bboxes.py   --images_dir data/raw/images   --ann_file data/raw/cars_ann.csv   --out_dir data/masks   --mode grabcut   --grabcut_iters 5
```

**Mask spec**:
- Single-channel PNG (H×W), `{0, 1}` values.
- Same filename stem as image (e.g., `img_0001.jpg` → `img_0001.png`).

---

## Configuration

Example `configs/car_unet_resnet34.yaml`:
```yaml
# data
images_dir: data/raw/images
masks_dir: data/masks
train_split: data/splits/train.txt
val_split:   data/splits/val.txt
num_classes: 1                # binary (car vs background)
mask_values: [0, 1]

# model
arch: unet
encoder: resnet34
encoder_weights: imagenet     # transfer learning
in_channels: 3

# training
epochs: 50
batch_size: 8
img_size: 512
optimizer: adamw
lr: 3.0e-4
weight_decay: 1.0e-4
loss: bce_dice                # BCE + Dice combination
amp: true                     # mixed precision
num_workers: 4
seed: 42

# logging / ckpt
out_dir: runs/car_unet_r34
save_best_metric: dice
```

---

## Training

```bash
python scripts/train_unet.py --config configs/car_unet_resnet34.yaml
```

**What it does:**
- Builds U-Net with the chosen **pretrained encoder** (e.g., ResNet34 via SMP).
- Uses **Albumentations** for train-time augmentation (e.g., flips, resize, color jitter).
- Logs to **TensorBoard** (`runs/...`). Saves best weights by `dice` (configurable).

**Common knobs:**
- `img_size` (e.g., 384/512)
- `encoder` (e.g., `resnet34`, `efficientnet-b0`, `timm-mobilenetv3_large_100`)
- `loss` (e.g., `bce`, `dice`, `bce_dice`, `focal_dice`)
- `amp` (enable/disable mixed precision)

Launch TensorBoard:
```bash
tensorboard --logdir runs
```

---

## Evaluation & Metrics

Typical segmentation metrics logged:
- **Dice** (F1), **IoU/Jaccard**, **Precision/Recall**, **Pixel accuracy**

```text
val/dice:       0.91
val/iou:        0.84
val/precision:  0.93
val/recall:     0.90
```

> Exact numbers depend on split, encoder, and mask quality (bbox vs grabcut).

---

## Inference

```bash
python scripts/infer_unet.py   --weights runs/car_unet_r34/best.pth   --input_dir data/raw/images/test   --out_dir runs/preds_test   --threshold 0.5
```

- Saves predicted **binary masks** (PNG), optionally **overlay** images.
- Set `--threshold` for binarization.

---

## Results (Example)

| Encoder        | Img Size | Loss      | Dice ↑ | IoU ↑ | Notes                |
|----------------|----------|-----------|--------|-------|----------------------|
| ResNet34       | 512      | BCE+Dice  | 0.90   | 0.82  | GrabCut masks        |
| EfficientNet-B0| 512      | BCE+Dice  | 0.91   | 0.84  | Slightly better Dice |

> These are illustrative; run on your split to produce exact numbers and figures.

---

## Reproducibility

- Set `seed` in config to fix dataloader order, splits, and augmentations where possible.
- Pin package versions (consider a `requirements.txt` or `environment.yml`).

Example `requirements.txt` (minimal):
```
torch
torchvision
segmentation-models-pytorch
timm
albumentations
opencv-python
numpy
pillow
scikit-learn
matplotlib
tqdm
pyyaml
tensorboard
```

---

## Known Limitations

- **BBox-only masks** are coarse; expect lower ceiling without refinement.
- **GrabCut** quality depends on bbox tightness and image content.
- This setup targets **binary segmentation** (car vs background); multi-class needs changes.
- Stanford Cars includes **fine-grained categories** but only **bbox annotations**; this pipeline **does not** perform full instance segmentation without additional tooling/labels.

---

## FAQ

**Q: Why U-Net with a pretrained encoder?**  
A: Transfer learning accelerates convergence and improves generalization, especially when masks are noisy/coarse.

**Q: Can I use a different backbone?**  
A: Yes—change `encoder` in the config (any **SMP/timm**-supported backbone).

**Q: How do I improve mask quality?**  
A: Use **GrabCut** mode, try **guided filtering**, or integrate a stronger segmenter (e.g., SAM) as an optional refinement step.

**Q: Multi-class support?**  
A: Set `num_classes > 1`, adjust loss (e.g., soft Dice), and produce multi-class masks.

---

## Citations & Acknowledgments

**Stanford Cars dataset**:  
Krause, J., Stark, M., Deng, J., & Fei-Fei, L. (2013). *3D Object Representations for Fine-Grained Categorization*. ICCV Workshops.

**Libraries**:  
- [PyTorch](https://pytorch.org/)  
- [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch)  
- [timm](https://github.com/huggingface/pytorch-image-models)  
- [Albumentations](https://github.com/albumentations-team/albumentations)  
- [OpenCV](https://opencv.org/)

> Please follow the dataset’s original license/terms. This repo provides code, not data.

---

## License

- **Code**: MIT (or your chosen license).  
- **Data**: Not included. Users must download Stanford Cars separately under its terms.
