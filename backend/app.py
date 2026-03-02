"""
backend/app.py
==============
Flask API that serves the Massachusetts Roads segmentation model.

Endpoints
---------
POST /predict   — accepts an image upload, returns base64 road mask + overlay
GET  /health    — returns model status
GET  /metrics   — returns training metrics for the Engine Room page
"""

import base64
import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from src.models.unet import build_model

app = Flask(__name__)
CORS(app)

# ── Constants ──────────────────────────────────────────────────────────────────
CHECKPOINT     = BASE_DIR / "results" / "training" / "best_road_model_r2.pth"
PATCH_SIZE     = 256
PAD_MULTIPLE   = 256
THRESHOLD      = 0.5
IMAGENET_MEAN  = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD   = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Load model once at startup ─────────────────────────────────────────────────
print("Loading model …")
device = torch.device("cpu")
model  = build_model(use_pretrained_backbone=False)
model.load_state_dict(torch.load(str(CHECKPOINT), map_location=device))
model.eval()
print("Model ready.")


# ── Inference helpers ──────────────────────────────────────────────────────────

def pad_image(image: np.ndarray):
    h, w   = image.shape[:2]
    pad_h  = (PAD_MULTIPLE - h % PAD_MULTIPLE) % PAD_MULTIPLE
    pad_w  = (PAD_MULTIPLE - w % PAD_MULTIPLE) % PAD_MULTIPLE
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, pad_h, pad_w


def extract_patches(image: np.ndarray):
    h, w    = image.shape[:2]
    n_rows  = h // PATCH_SIZE
    n_cols  = w // PATCH_SIZE
    patches = []
    for r in range(n_rows):
        for c in range(n_cols):
            crop = image[
                r * PATCH_SIZE:(r + 1) * PATCH_SIZE,
                c * PATCH_SIZE:(c + 1) * PATCH_SIZE,
            ]
            norm = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            patches.append(norm.transpose(2, 0, 1))
    return patches, n_rows, n_cols


def infer_patches(patches: list, batch_size: int = 4):
    prob_maps = []
    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            batch  = patches[start:start + batch_size]
            tensor = torch.from_numpy(np.stack(batch)).to(device)
            logits = model(tensor)
            probs  = torch.sigmoid(logits).cpu().numpy()
            for p in probs:
                prob_maps.append(p[0])
    gc.collect()
    return prob_maps


def stitch_patches(prob_maps: list, n_rows: int, n_cols: int) -> np.ndarray:
    h    = n_rows * PATCH_SIZE
    w    = n_cols * PATCH_SIZE
    full = np.zeros((h, w), dtype=np.float32)
    for idx, pm in enumerate(prob_maps):
        r = idx // n_cols
        c = idx  % n_cols
        full[r * PATCH_SIZE:(r + 1) * PATCH_SIZE,
             c * PATCH_SIZE:(c + 1) * PATCH_SIZE] = pm
    return full


def build_overlay(original: np.ndarray, binary: np.ndarray) -> np.ndarray:
    grey    = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    grey3   = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)
    overlay = grey3.copy().astype(np.float32)
    road    = binary > 128
    overlay[road, 0] = np.clip(overlay[road, 0] * 0.3,               0, 255)
    overlay[road, 1] = np.clip(overlay[road, 1] * 0.3 + 255 * 0.7,   0, 255)
    overlay[road, 2] = np.clip(overlay[road, 2] * 0.3 + 200 * 0.7,   0, 255)
    return overlay.astype(np.uint8)


def build_inference_strip(original: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    """Side-by-side original | overlay, resized to max 800px tall."""
    h, w  = original.shape[:2]
    scale = min(1.0, 800 / h)
    nh    = int(h * scale)
    nw    = int(w * scale)
    left  = cv2.resize(original, (nw, nh))
    right = cv2.resize(overlay,  (nw, nh))
    return np.concatenate([left, right], axis=1)


def to_base64(arr: np.ndarray, is_gray: bool = False) -> str:
    if is_gray:
        enc = arr
    else:
        enc = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".png", enc)
    return base64.b64encode(buf).decode("utf-8")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":     "ok",
        "model":      "smp.Unet + EfficientNet-B0",
        "checkpoint": "best_road_model_r2.pth",
        "parameters": "6,251,469",
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file in request."}), 400

    file     = request.files["image"]
    img_bytes = file.read()
    nparr    = np.frombuffer(img_bytes, np.uint8)
    img_bgr  = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        return jsonify({"error": "Could not decode image. Upload a valid PNG/TIFF/JPG."}), 400

    original = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w     = original.shape[:2]

    padded, _, _         = pad_image(original)
    patches, n_rows, n_cols = extract_patches(padded)
    prob_maps            = infer_patches(patches)
    full_prob            = stitch_patches(prob_maps, n_rows, n_cols)

    prob_crop = full_prob[:h, :w]
    binary    = (prob_crop >= THRESHOLD).astype(np.uint8) * 255
    overlay   = build_overlay(original, binary)
    strip     = build_inference_strip(original, overlay)

    road_pct  = float((binary > 128).sum()) / float(binary.size) * 100.0

    return jsonify({
        "original":        to_base64(original),
        "road_mask":       to_base64(binary, is_gray=True),
        "road_overlay":    to_base64(overlay),
        "inference_strip": to_base64(strip),
        "stats": {
            "road_pixels_pct": round(road_pct, 2),
            "image_size":      f"{w} × {h}",
            "patches":         n_rows * n_cols,
            "threshold":       THRESHOLD,
        },
    })


@app.route("/metrics", methods=["GET"])
def metrics():
    """Return training metrics for the Engine Room page."""
    return jsonify({
        "model": {
            "name":       "smp.Unet + EfficientNet-B0",
            "parameters": 6251469,
            "backbone":   "EfficientNet-B0 (ImageNet pretrained)",
            "decoder":    "U-Net upsampler with skip connections (5 stages: 256, 128, 64, 32, 16 channels)",
            "loss":       "Binary Cross-Entropy + Dice Loss (equal 50/50 blend)",
        },
        "training": {
            "epochs_run":   21,
            "best_epoch":   18,
            "train_patches": 8000,
            "val_patches":   504,
            "batch_size":    4,
            "learning_rate": 0.0005,
            "optimizer":     "Adam",
            "scheduler":     "ReduceLROnPlateau (factor=0.5, patience=3)",
        },
        "best_metrics": {
            "val_loss":  0.2005,
            "iou":       0.5998,
            "f1":        0.7498,
            "precision": 0.7694,
            "recall":    0.7312,
        },
        "targets": {
            "iou":       0.65,
            "f1":        0.80,
            "precision": 0.85,
            "recall":    0.75,
        },
        "epoch_history": [
            {"epoch": 1,  "val_loss": 0.2351, "iou": 0.5426, "f1": 0.7034},
            {"epoch": 2,  "val_loss": 0.2285, "iou": 0.5551, "f1": 0.7139},
            {"epoch": 3,  "val_loss": 0.2209, "iou": 0.5662, "f1": 0.7230},
            {"epoch": 4,  "val_loss": 0.2201, "iou": 0.5689, "f1": 0.7252},
            {"epoch": 5,  "val_loss": 0.2360, "iou": 0.5436, "f1": 0.7043},
            {"epoch": 6,  "val_loss": 0.2301, "iou": 0.5513, "f1": 0.7108},
            {"epoch": 7,  "val_loss": 0.2258, "iou": 0.5652, "f1": 0.7222},
            {"epoch": 8,  "val_loss": 0.2203, "iou": 0.5715, "f1": 0.7273},
            {"epoch": 9,  "val_loss": 0.2065, "iou": 0.5876, "f1": 0.7402},
            {"epoch": 10, "val_loss": 0.2122, "iou": 0.5804, "f1": 0.7345},
            {"epoch": 11, "val_loss": 0.2090, "iou": 0.5874, "f1": 0.7401},
            {"epoch": 12, "val_loss": 0.2111, "iou": 0.5847, "f1": 0.7379},
            {"epoch": 13, "val_loss": 0.2124, "iou": 0.5838, "f1": 0.7372},
            {"epoch": 14, "val_loss": 0.2031, "iou": 0.5955, "f1": 0.7465},
            {"epoch": 15, "val_loss": 0.2030, "iou": 0.5984, "f1": 0.7488},
            {"epoch": 16, "val_loss": 0.2028, "iou": 0.5973, "f1": 0.7479},
            {"epoch": 17, "val_loss": 0.2094, "iou": 0.5865, "f1": 0.7393},
            {"epoch": 18, "val_loss": 0.2005, "iou": 0.5998, "f1": 0.7498},
            {"epoch": 19, "val_loss": 0.2073, "iou": 0.5912, "f1": 0.7431},
            {"epoch": 20, "val_loss": 0.2054, "iou": 0.5911, "f1": 0.7430},
        ],
    })


if __name__ == "__main__":
    app.run(debug=False, port=5000, host="0.0.0.0")
