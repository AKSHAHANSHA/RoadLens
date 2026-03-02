"""
predict.py
==========
Standalone inference script for the Massachusetts Roads segmentation model.

Pipeline
--------
1. Read any raw satellite image (arbitrary size).
2. Pad it to the nearest multiple of 256 (same strategy as pre-processing).
3. Extract 256×256 patches in raster-scan order.
4. Run the trained model on every patch (in small batches).
5. Stitch the predicted probability maps back into a single full-resolution
   output the same size as the original input.
6. Apply a binary threshold and save:
       • ``<stem>_road_mask.png``    — binary road mask.
       • ``<stem>_road_overlay.png`` — GPS-map styled overlay on the original.
       • ``<stem>_inference_strip.png`` — side-by-side presentation visual.

Usage
-----
    python predict.py --image path/to/satellite.tiff
    python predict.py --image path/to/satellite.tiff --threshold 0.45
    python predict.py --image path/to/satellite.tiff --checkpoint custom.pth

All outputs are written to ``results/inference/``.
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.models.unet import build_model

# ── Constants ─────────────────────────────────────────────────────────────────
PATCH_SIZE        = 256
PAD_MULTIPLE      = 256
DEFAULT_CHECKPOINT = BASE_DIR / "results" / "training" / "best_road_model.pth"
INFERENCE_DIR      = BASE_DIR / "results" / "inference"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── Image I/O ─────────────────────────────────────────────────────────────────

def read_image(path: Path) -> np.ndarray:
    """Load any image file as an RGB uint8 array.

    Parameters
    ----------
    path : Path
        Path to the input satellite image.

    Returns
    -------
    np.ndarray
        Shape (H, W, 3), dtype uint8.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── Padding helpers ───────────────────────────────────────────────────────────

def pad_image(image: np.ndarray, multiple: int = PAD_MULTIPLE):
    """Pad an image so both spatial dimensions are multiples of *multiple*.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, 3).
    multiple : int
        Target alignment multiple.

    Returns
    -------
    tuple[np.ndarray, int, int]
        ``(padded_image, pad_h, pad_w)`` — the padding added to each axis.
    """
    h, w = image.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, pad_h, pad_w


# ── Patch extraction ──────────────────────────────────────────────────────────

def extract_patches(image: np.ndarray, patch_size: int = PATCH_SIZE):
    """Split a padded image into a grid of non-overlapping patches.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, 3).  Both H and W must be multiples of *patch_size*.
    patch_size : int

    Returns
    -------
    tuple[list[np.ndarray], int, int]
        ``(patches, n_rows, n_cols)`` where *patches* is a flat list of
        normalised float32 arrays each of shape (3, patch_size, patch_size).
    """
    h, w = image.shape[:2]
    n_rows = h // patch_size
    n_cols = w // patch_size
    patches = []

    for r in range(n_rows):
        for c in range(n_cols):
            crop = image[
                r * patch_size:(r + 1) * patch_size,
                c * patch_size:(c + 1) * patch_size,
            ]
            # Normalise with ImageNet statistics
            norm = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            patches.append(norm.transpose(2, 0, 1))   # (3, H, W)

    return patches, n_rows, n_cols


# ── Inference loop ────────────────────────────────────────────────────────────

def infer_patches(
    model: torch.nn.Module,
    patches: list,
    batch_size: int = 8,
    device: torch.device = torch.device("cpu"),
) -> list:
    """Run the model on a list of normalised patch tensors.

    Parameters
    ----------
    model : nn.Module
    patches : list of np.ndarray
        Each array has shape (3, 256, 256).
    batch_size : int
        Number of patches to process per forward pass.
    device : torch.device

    Returns
    -------
    list of np.ndarray
        Sigmoid probability maps, each of shape (256, 256).
    """
    model.eval()
    prob_maps = []

    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            batch = patches[start:start + batch_size]
            tensor = torch.from_numpy(np.stack(batch)).to(device)  # (B,3,H,W)
            logits = model(tensor)
            probs  = torch.sigmoid(logits).cpu().numpy()            # (B,1,H,W)
            for p in probs:
                prob_maps.append(p[0])

    return prob_maps


# ── Stitching ─────────────────────────────────────────────────────────────────

def stitch_patches(
    prob_maps: list,
    n_rows: int,
    n_cols: int,
    patch_size: int = PATCH_SIZE,
) -> np.ndarray:
    """Reconstruct the full probability map from individual patch predictions.

    Parameters
    ----------
    prob_maps : list of np.ndarray
        Flat list of (patch_size, patch_size) float32 probability maps,
        in row-major order.
    n_rows : int
    n_cols : int
    patch_size : int

    Returns
    -------
    np.ndarray
        Full probability map, shape (n_rows * patch_size, n_cols * patch_size).
    """
    full = np.zeros((n_rows * patch_size, n_cols * patch_size), dtype=np.float32)

    for idx, prob_map in enumerate(prob_maps):
        r = idx // n_cols
        c = idx  % n_cols
        full[
            r * patch_size:(r + 1) * patch_size,
            c * patch_size:(c + 1) * patch_size,
        ] = prob_map

    return full


# ── Output visualisations ─────────────────────────────────────────────────────

def save_outputs(
    original: np.ndarray,
    prob_map: np.ndarray,
    stem: str,
    threshold: float,
    out_dir: Path,
    dpi: int = 300,
) -> None:
    """Save all three output files for one predicted image.

    Files saved
    -----------
    ``<stem>_road_mask.png``
        Binary road mask (white = road, black = background).
    ``<stem>_road_overlay.png``
        GPS-map styled overlay:  roads highlighted in cyan over greyscale base.
    ``<stem>_inference_strip.png``
        Side-by-side presentation strip for slides.

    Parameters
    ----------
    original : np.ndarray
        Original RGB satellite image, shape (H, W, 3).
    prob_map : np.ndarray
        Full-resolution probability map, shape (≥H, ≥W).
    stem : str
        Base filename used for output files.
    threshold : float
        Binary decision threshold.
    out_dir : Path
    dpi : int
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    h, w = original.shape[:2]
    prob_crop = prob_map[:h, :w]           # remove any padding
    binary    = (prob_crop >= threshold).astype(np.uint8) * 255

    # ── 1. Binary road mask ───────────────────────────────────────────────────
    cv2.imwrite(str(out_dir / f"{stem}_road_mask.png"), binary)

    # ── 2. GPS-map overlay ────────────────────────────────────────────────────
    grey  = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    grey3 = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)    # (H,W,3) greyscale base

    overlay = grey3.copy().astype(np.float32)
    road    = binary > 128

    # Cyan road highlight (RGB: 0, 255, 200)
    overlay[road, 0] = np.clip(overlay[road, 0] * 0.3,               0, 255)
    overlay[road, 1] = np.clip(overlay[road, 1] * 0.3 + 255 * 0.7,   0, 255)
    overlay[road, 2] = np.clip(overlay[road, 2] * 0.3 + 200 * 0.7,   0, 255)

    # Subtle probability heatmap on non-road pixels
    heat = (prob_crop * 60).astype(np.uint8)
    overlay[~road, 2] = np.clip(overlay[~road, 2].astype(np.uint8) + heat[~road], 0, 255)

    cv2.imwrite(
        str(out_dir / f"{stem}_road_overlay.png"),
        cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR),
    )

    # ── 3. Inference strip ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(20, 9), dpi=dpi)
    fig.patch.set_facecolor("#0d0d0d")

    for ax in axes:
        ax.set_facecolor("#0d0d0d")
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")

    axes[0].imshow(original)
    axes[0].set_title("Raw Satellite Image", color="white", fontsize=14, pad=10)

    axes[1].imshow(overlay.astype(np.uint8))
    axes[1].set_title("Predicted Road Network", color="#00ffcc", fontsize=14, pad=10)

    # Legend
    import matplotlib.patches as mpatches
    road_patch = mpatches.Patch(color=(0, 1, 0.78), label="Detected Road")
    axes[1].legend(handles=[road_patch], loc="lower right",
                   framealpha=0.7, facecolor="#0d0d0d", labelcolor="white", fontsize=10)

    plt.suptitle(
        f"Road Extraction  |  {stem}",
        color="white", fontsize=16, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(
        out_dir / f"{stem}_inference_strip.png",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        dpi=dpi,
    )
    plt.close(fig)

    print(f"  Saved:")
    print(f"    {out_dir / f'{stem}_road_mask.png'}")
    print(f"    {out_dir / f'{stem}_road_overlay.png'}")
    print(f"    {out_dir / f'{stem}_inference_strip.png'}")


# ── CLI entry point ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Road extraction inference on any satellite image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image", "-i", required=True,
        help="Path to the input satellite image (any format OpenCV can read).",
    )
    parser.add_argument(
        "--checkpoint", "-c", default=str(DEFAULT_CHECKPOINT),
        help="Path to the best_road_model.pth checkpoint.",
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.5,
        help="Binary decision threshold (0–1).",
    )
    parser.add_argument(
        "--batch-size", "-b", type=int, default=8,
        help="Number of patches per inference batch.",
    )
    parser.add_argument(
        "--output-dir", "-o", default=str(INFERENCE_DIR),
        help="Directory where output files are saved.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full patch-predict-stitch pipeline."""
    args      = parse_args()
    img_path  = Path(args.image)
    ckpt_path = Path(args.checkpoint)
    out_dir   = Path(args.output_dir)
    device    = torch.device("cpu")

    print("\n" + "═" * 60)
    print("  Massachusetts Roads — Inference")
    print("═" * 60)
    print(f"  Image      : {img_path}")
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  Threshold  : {args.threshold}")

    # Load model
    model = build_model(use_pretrained_backbone=False)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run train.py first to generate best_road_model.pth"
        )
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model = model.to(device)
    print("  Model loaded successfully.")

    # Read & pre-process
    original          = read_image(img_path)
    padded, pad_h, pw = pad_image(original)
    print(f"  Image size : {original.shape[1]}×{original.shape[0]}  "
          f"→  padded to {padded.shape[1]}×{padded.shape[0]}")

    patches, n_rows, n_cols = extract_patches(padded)
    print(f"  Patches    : {n_rows}×{n_cols} = {len(patches)} total")

    # Inference
    print("  Running inference …")
    prob_maps = infer_patches(model, patches, batch_size=args.batch_size, device=device)

    # Stitch
    full_prob = stitch_patches(prob_maps, n_rows, n_cols)

    # Save outputs
    stem = img_path.stem
    save_outputs(original, full_prob, stem, args.threshold, out_dir)

    print(f"\n✔  Inference complete.  Results → {out_dir}")


if __name__ == "__main__":
    main()
