# Car Segmentation with U‑Net (Stanford Cars) — Colab-First

> **Pipeline:** **Images → OWL‑V2 (zero‑shot detection) → Bounding Boxes → SAM 2 (mask refinement) → Binary Masks → U‑Net training**  
> Notebook-first repo: run everything from `Car_Segmentation_UNet_Colab.ipynb`.

---

## What’s in this repo
```
.
├── Car_Segmentation_UNet_Colab.ipynb   # end‑to‑end pipeline (data → masks → training → eval)
└── README.md                           # you’re here
```
No separate scripts yet — the notebook contains all code cells.

---

## End‑to‑End Overview

1) **Data generation (image–mask pairs)**  
   - Use **Google OWL‑V2** (`google/owlv2-large-patch14-ensemble`) for **zero‑shot car detection** from text prompts (e.g., “car”, “sedan”, “SUV”, “pickup”).  
   - Convert OWL‑V2 **boxes → pixel masks** with **Segment Anything v2 (SAM 2)** using **`facebook/sam2.1-hiera-base-plus`**.  
   - Merge per‑box masks into a single **binary car mask** for semantic segmentation (car=1, background=0).  
   - Save `images/` (JPEG) and `masks/` (PNG, 0/255), plus **`meta.csv`** with provenance.

2) **Training (U‑Net)**  
   - **Architecture:** `smp.Unet` with **EfficientNet‑B2** encoder (**ImageNet** weights), optional **SCSE** decoder attention.  
   - **Transforms:** Albumentations for resize/letterbox + geometric & color augs.  
   - **Loss/Optim:** **BCE + Dice** (0.5/0.5), **AdamW**, **CosineAnnealingLR**, **AMP** (mixed precision).  
   - **Warm start:** freeze encoder for a few epochs, then **unfreeze** for fine‑tuning.  
   - **Metrics:** **IoU (Jaccard)** and **Dice (F1)** via TorchMetrics.  
   - **Checkpoint:** best by **val IoU** → `unet_effb2_best.pth` under `OUT_DIR`.

---

## Data Generation — OWL‑V2 → SAM 2

**Key variables (set in the notebook):**
- `ROOT_DIR`: root folder of raw car images (can be nested by brand/model).  
- `OUT_DIR`: output dataset root (created with `images/` + `masks/`).  
- `MODEL_TYPE = "sam2.1_hiera_base_plus"` and `SAM2_CKPT` path (auto‑downloaded if not present).  
- `USE_DETECTOR = True` → use **OWL‑V2** boxes; set to `False` to run **SAM 2 automatic masks** (slower).  
- `LONG_SIDE = 1024`: images are resized so the **longer edge = 1024** (aspect‑ratio kept) before labeling.

**Detector init (when `USE_DETECTOR=True`):**
```python
from transformers import Owlv2Processor, Owlv2ForObjectDetection
processor = Owlv2Processor.from_pretrained("google/owlv2-large-patch14-ensemble")
det_model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-large-patch14-ensemble").to(device).eval()
# Prompts: ["car", "sedan", "SUV", "pickup", ...]
```

**SAM 2 init:**
```python
from sam2.sam2_image_predictor import SAM2ImagePredictor
predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-base-plus")
predictor.model.to(device)
```

**Boxes → masks (core logic):**
```python
def masks_from_boxes(img_rgb, boxes_xyxy):
    predictor.set_image(img_rgb)  # one encoder pass per image
    ms = []
    for b in boxes_xyxy:
        masks, scores, _ = predictor.predict(box=b, multimask_output=True)
        ms.append(masks[np.argmax(scores)].astype(np.uint8))  # pick best proposal
    return np.maximum.reduce(ms) if ms else np.zeros(img_rgb.shape[:2], np.uint8)
```
- Multiple instance masks are **merged** with `np.maximum.reduce` → **one binary mask** per image.
- Saved as **PNG** (0/255). Images saved as **JPEG (quality=95)**.

**Balanced selection & resume:**
- Notebook **recursively lists** images, **groups by folder**, then **samples a balanced subset** (brand/model‑wise) with a fixed `SEED`.  
- Resume is supported via `selected_paths.txt` and `SKIP_EXISTING=True` (skips stems already saved).

**Metadata:** a **`meta.csv`** is appended with per‑item rows:  
`[orig_path, brand, stem, n_boxes, mask_pixels, H, W]`

> If an external split file is not found, the notebook falls back to a **random train/test split** and reports counts (e.g., `train=1118, test=280`).

---

## Training — U‑Net (SMP)

**Config block in notebook (defaults):**
```python
# Paths
TRAIN_DIR = "/content/.../train"   # must contain images/, masks/
TEST_DIR  = "/content/.../test"
OUT_DIR   = "/content/.../UNet_EffB2_runs"

# Model
ENCODER = "timm-efficientnet-b2"
ENCODER_WEIGHTS = "imagenet"
ATTN_SCSE = True                    # decoder attention

# Hyper‑params
IMG_SIZE = 512
BATCH = 8
EPOCHS = 30
LR = 3e-4
WEIGHT_DECAY = 1e-4
WARM_FREEZE = 3                    # freeze encoder for first WARM_FREEZE epochs
MIXED = True                       # AMP
```

**Albumentations transforms:**
```python
# Train
A.Compose([
    A.LongestMaxSize(max_size=IMG_SIZE, interpolation=cv2.INTER_CUBIC),
    A.PadIfNeeded(IMG_SIZE, IMG_SIZE, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.25, rotate_limit=10,
                       border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.8),
    A.RandomBrightnessContrast(0.15, 0.15, p=0.5),
    A.HueSaturationValue(10, 15, 10, p=0.3),
    A.GaussNoise(p=0.2),
    ToTensorV2(),
])

# Test/Val
A.Compose([
    A.LongestMaxSize(max_size=IMG_SIZE, interpolation=cv2.INTER_CUBIC),
    A.PadIfNeeded(IMG_SIZE, IMG_SIZE, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
    ToTensorV2(),
])
```
- Normalization uses **SMP encoder preprocessing** (`mean/std` from `smp.encoders.get_preprocessing_params(...)`).

**Model & attention:**
```python
model = smp.Unet(
    encoder_name=ENCODER,
    encoder_weights=ENCODER_WEIGHTS,
    classes=1, activation=None,
    decoder_attention_type=("scse" if ATTN_SCSE else None),
).to(device)
```

**Loss / Optim / LR schedule:**
```python
# Loss
bce = nn.BCEWithLogitsLoss()
def dice_loss(logits, targets, eps=1.0): ...  # standard differentiable Dice
def bce_dice(logits, targets, wb=0.5, wd=0.5):
    return wb*bce(logits, targets) + wd*dice_loss(logits, targets)

# Optimizer
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# LR scheduler (cosine decay over epochs)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
```
- **Warm‑freeze:** encoder params are **frozen** initially; at epoch `WARM_FREEZE+1` the encoder is **unfrozen** and a **fresh AdamW** is instantiated with the same `LR`/`weight_decay`. The cosine scheduler is **re‑initialized** with `T_max = remaining_epochs`.

**Mixed precision (AMP):** training/eval use `autocast(enabled=MIXED)` and `GradScaler(enabled=MIXED)`.

**Metrics & checkpointing:**
```python
iou_m  = BinaryJaccardIndex(threshold=0.5).to(device)  # IoU
dice_m = BinaryF1Score(threshold=0.5).to(device)       # Dice (F1)
# Save best by val IoU
torch.save({"state_dict": model.state_dict(),
            "encoder": ENCODER,
            "encoder_weights": ENCODER_WEIGHTS}, f"{OUT_DIR}/unet_effb2_best.pth")
```

**Visualization:** after training, the notebook writes a small **gallery** of predictions (`pred_samples/`) with edge overlays for visual QC.

---

## How to Run (Colab)

1. Open the notebook and **set paths** in the configuration cells:
   - data roots (`ROOT_DIR`, `OUT_DIR`), model checkpoints (`SAM2_CKPT`), dataset split paths.
2. Run the **data generation** section — it will create `images/`, `masks/`, and `meta.csv`.  
   You can re‑run to resume where it left off.
3. Run the **training** section — monitor IoU/Dice; best weights saved to `OUT_DIR`.
4. Run the **evaluation/inference** section — preview predictions or heatmaps.

---

## Notes & Tips
- If you don’t want zero‑shot detection, set `USE_DETECTOR=False` to rely solely on **SAM 2 automatic masks** (usually slower and sometimes less precise on cars).
- `LONG_SIDE` controls pre‑labeling resize; larger values improve SAM accuracy but cost more memory.
- For faster convergence, reduce augmentation strength; for robustness, keep the defaults.
- To switch encoders, change `ENCODER` (any SMP/timm backbone) and keep `ENCODER_WEIGHTS="imagenet"` for transfer learning.

---

## Acknowledgments
- **Stanford Cars dataset** (Krause et al., ICCV Workshops 2013).  
- **SAM 2** (Meta/FAIR) and **OWL‑V2** (Google).  
- **PyTorch**, **Albumentations**, **segmentation-models-pytorch**, **timm**, **TorchMetrics**.

---

## License
Code: MIT (or your choice). Dataset not included; obtain it under its original terms.
