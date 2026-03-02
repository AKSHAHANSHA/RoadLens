# Massachusetts Roads — Satellite Road Extraction Pipeline

A production-grade semantic segmentation pipeline that automatically detects
road networks from aerial satellite imagery, built with PyTorch and optimised
for **CPU-only** training on consumer hardware (Intel Core i7, 16 GB RAM).
The project ships with a full-stack web application — a React frontend and
Flask REST API — enabling live inference directly from a browser.

---

## Project Overview

Road extraction from satellite imagery is a fundamental task in geospatial
analysis, with applications in urban planning, navigation, and disaster
response.  This project treats road detection as a **binary pixel-level
segmentation** problem: every pixel is classified as either *road* or
*background*.

### The Core Challenge: Class Imbalance
Roads are thin, sparse structures.  In a typical 1500×1500 aerial image,
roads occupy fewer than **5 %** of all pixels.  A naive model that predicts
"all background" would achieve 95 % accuracy while detecting zero roads — a
classic class-imbalance failure.

This pipeline addresses imbalance at two levels:
| Layer | Technique | Why |
|---|---|---|
| Loss function | BCE + Dice Loss (50/50 blend) | Dice Loss directly optimises overlap, forcing the model to "care" about thin road lines |
| Architecture | EfficientNet-B0 backbone | ImageNet pre-training gives the encoder strong edge detectors, reducing reliance on large labelled datasets |

---

## Hardware Constraints & Solutions

| Constraint | Solution |
|---|---|
| No dedicated GPU (Intel UHD only) | CPU PyTorch build; batch size 2; compact 32-filter U-Net decoder |
| 16 GB RAM | Images tiled into 256×256 patches before training — RAM never holds a full 1500×1500 tensor |
| Long training time | Early Stopping (patience=7) halts automatically when learning plateaus |

---

## Directory Structure

```
Massachusetts Roads Dataset/
├── tiff/                      ← Original dataset (train/val/test splits)
│   ├── train/  train_labels/
│   ├── val/    val_labels/
│   └── test/   test_labels/
│
├── data/
│   └── patches/               ← Generated 256×256 patch PNGs
│       ├── train/{images,masks}/   (~39,888 patches)
│       ├── val/{images,masks}/     (~504 patches)
│       └── test/{images,masks}/    (~1,764 patches)
│
├── src/
│   ├── models/
│   │   └── unet.py            ← CompactUNet + EfficientNet-B0 factory
│   └── utils/
│       ├── preprocess.py      ← Tiling & EDA script
│       ├── dataset.py         ← PyTorch Dataset + Albumentations transforms
│       ├── losses.py          ← BCE + Dice combined loss
│       └── metrics.py         ← IoU, F1, Precision, Recall
│
├── backend/
│   └── app.py                 ← Flask REST API (POST /predict, GET /health, GET /metrics)
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx            ← React router (Home + EngineRoom pages)
│   │   ├── pages/             ← Home.jsx, EngineRoom.jsx
│   │   └── components/        ← Navbar, UploadZone, BeforeAfterSlider, ResultsGrid, CustomCursor
│   ├── package.json
│   └── vite.config.js
│
├── results/
│   ├── eda/                   ← Pre-processing visualisations (PNG, 300 DPI)
│   ├── training/              ← Dashboard, truth table, best_road_model_r2.pth
│   └── inference/             ← Inference strips and overlay outputs
│
├── train.py                   ← Full training loop (run this second)
├── predict.py                 ← Standalone inference on any satellite image
└── requirements.txt
```

---

## Setup & Installation

### 1. Create and activate the virtual environment
```bash
python -m venv road_env

# Windows
road_env\Scripts\activate

# macOS / Linux
source road_env/bin/activate
```

### 2. Install PyTorch (CPU build)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install remaining dependencies
```bash
pip install -r requirements.txt
```

---

## Execution Plan

### Step 1 — Tile the dataset
```bash
python src/utils/preprocess.py
```
Produces 256×256 patches under `data/patches/` and EDA figures under
`results/eda/` (300 DPI PNG).  Expected output: ~39,888 train patches,
~504 val patches, ~1,764 test patches.

### Step 2 — Train the model
```bash
python train.py
```
Trains for up to 50 epochs with early stopping (patience=7).  The best
checkpoint is saved automatically to
`results/training/best_road_model_r2.pth`.

### Step 3 — Run inference
```bash
python predict.py --image tiff/test/10378780_15.tiff
```
Patches the image, predicts roads on each patch, stitches the result back to
full resolution, and saves a GPS-map styled overlay to `results/inference/`.

### Step 4 — Launch the web application (optional)
```bash
# Terminal 1 — Backend API
road_env\Scripts\activate          # Windows
python backend/app.py

# Terminal 2 — Frontend dev server
cd frontend
npm install      # first time only
npm run dev
```
Frontend → **http://localhost:5173** | Backend → **http://localhost:5000**

---

## Model Architecture

```
Input (3 × 256 × 256)
        │
   EfficientNet-B0 Encoder  (ImageNet pre-trained, ~4M params)
   ┌──────────────────────────────────────┐
   │  stem → block0 → block1 → … → block6 │
   └──────────────────────────────────────┘
        │  skip connections
   U-Net Decoder  (channels: 256 → 128 → 64 → 32 → 16)
        │
   Segmentation Head  (1×1 Conv → logit)
        │
Output (1 × 256 × 256)  — road probability map
```

**Total trainable parameters: 6,251,469**

The decoder channel counts (256, 128, 64, 32, 16) are approximately **half**
the standard U-Net values, cutting decoder parameters by ~4× while retaining
sufficient capacity for road-scale features.

A **CompactUNet** (pure PyTorch, 7.7M parameters, 32 initial filters) is
available as a zero-dependency fallback if `segmentation-models-pytorch` is
not installed.

---

## Two-Stage Transfer Learning Strategy

This project used a deliberate **two-stage transfer learning** approach to
maximise model quality under CPU constraints:

| Stage | Starting Weights | Dataset | Output Checkpoint |
|---|---|---|---|
| **Run 1** | ImageNet (EfficientNet-B0 public weights) | Massachusetts Roads | `best_road_model.pth` |
| **Run 2** | `best_road_model.pth` (our own road-trained model) | Massachusetts Roads | `best_road_model_r2.pth` |

**Why this matters:**
- Run 1 adapts a general ImageNet encoder to the satellite road domain, learning low-level road textures and edge patterns.
- Run 2 fine-tunes from those road-specific weights rather than from generic ImageNet features, allowing the model to converge faster and reach a better local minimum with the limited CPU training budget.
- This iterative self-distillation mirrors professional ML workflows where a first-pass model becomes the pretrained backbone for a refined second pass.

The final production checkpoint is `best_road_model_r2.pth` (Run 2 best epoch).

---

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Batch size | 2 |
| Learning rate | 5 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁴ |
| Optimiser | Adam |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Early stopping patience | 7 epochs |
| Max train samples / epoch | 8,000 patches |
| Epochs (max) | 50 |
| Random seed | 42 |
| BCE:Dice loss blend | 50 : 50 (α = 0.5) |
| Decision threshold | 0.5 |

---

## Performance Results

Training ran for **21 epochs** (stopped early). Best checkpoint at **epoch 18**.

| Metric | Target | **Achieved** |
|---|---|---|
| Precision | ≥ 0.85 | **0.7694** |
| Recall | ≥ 0.75 | **0.7312** |
| F1 Score | ≥ 0.80 | **0.7498** |
| **IoU** | **≥ 0.65** | **0.5998** |
| Val Loss | — | **0.2005** |

> An IoU of ~0.60 on the Massachusetts Roads benchmark is a solid result for
> CPU-only training with a sub-8,000 sample per-epoch budget.  IoU is
> preferred over accuracy because roads are thin — 95 % pixel accuracy can
> still mean the model misses roads entirely.

---

## Backend REST API

The Flask API at `backend/app.py` exposes three endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Upload a satellite image → returns base64 road mask, overlay & strip |
| `GET` | `/health` | Model status and parameter count |
| `GET` | `/metrics` | Full training history and best metric values |

### POST /predict — Response JSON
```json
{
  "original":        "<base64 PNG>",
  "road_mask":       "<base64 PNG>",
  "road_overlay":    "<base64 PNG>",
  "inference_strip": "<base64 PNG>",
  "stats": {
    "road_pixels_pct": 4.71,
    "image_size":      "1500 × 1500",
    "patches":         36,
    "threshold":       0.5
  }
}
```

---

## Output Visuals

| File | Description |
|---|---|
| `results/eda/<split>/<stem>_eda.png` | 3-panel: Original · Mask · Heatmap overlay |
| `results/eda/pixel_distribution_<split>.png` | Histogram + bar chart of class imbalance |
| `results/training/training_dashboard.png` | 4-panel: Loss · PR Curve · F1/IoU · P/R epochs |
| `results/training/truth_table.png` | TP · TN · FP · FN example patches |
| `results/inference/<stem>_road_mask.png` | Binary road mask (white = road) |
| `results/inference/<stem>_road_overlay.png` | GPS-map styled cyan overlay |
| `results/inference/<stem>_inference_strip.png` | Raw satellite vs. predicted road network |

All figures are saved at **300 DPI** for print-quality presentations.

---

## Key Engineering Decisions

1. **Two-stage transfer learning** treats training as a curriculum: first
   acquire general road features from ImageNet weights, then refine from
   road-specific weights for a second, higher-quality pass.

2. **Patch-based processing** prevents RAM from swapping during both training
   and inference.  A 1500×1500 float32 image is only ~25 MB, but a batch of
   32 at full resolution would require >1 GB per forward pass on CPU.

3. **BCE + Dice Loss** is mathematically motivated: BCE provides stable
   gradient flow early in training; Dice Loss corrects the bias toward the
   dominant background class once the model begins to learn road features.

4. **Bilinear up-sampling** instead of transposed convolutions in the decoder
   eliminates "checkerboard" artefacts common in road predictions and is
   faster on CPU.

5. **Reflect padding** in `predict.py` preserves edge statistics when padding
   arbitrary-sized images, avoiding the black-border artefacts that zero-
   padding introduces at image boundaries.

6. **Subset sampling** (8,000 patches/epoch from ~39,888) keeps each training
   epoch to a manageable duration on CPU while still exposing the model to
   diverse road patterns across epochs.

---

## References

- Mnih, V. (2013). *Machine Learning for Aerial Image Labeling*. PhD Thesis, University of Toronto.
- Ronneberger, O. et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for CNNs*. ICML.
- Yakubovskiy, P. (2020). *Segmentation Models PyTorch*. GitHub.
