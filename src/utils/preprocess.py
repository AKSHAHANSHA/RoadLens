"""
preprocess.py
=============
Tiling and pre-processing script for the Massachusetts Roads Dataset.

Responsibilities
----------------
1. Pad every 1500×1500 satellite image to 1536×1536 (6×256) so that tiles
   align perfectly with no border waste.
2. Extract non-overlapping 256×256 patches from both the image and its mask
   (36 patches per image) and persist them as PNG files under data/patches/.
3. For the first N images of each split save a 3-panel EDA figure:
       [Original Image | Road Mask | Overlaid Heatmap (30 % transparency)]
4. After processing each split produce a pixel-distribution chart that
   quantifies the Road vs. Background class imbalance.

Usage
-----
    python src/utils/preprocess.py

All outputs are written relative to the project root automatically.
"""

import os
import warnings
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from patchify import patchify
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parents[2]
RAW_DIR   = BASE_DIR / "tiff"
PATCH_DIR = BASE_DIR / "data" / "patches"
EDA_DIR   = BASE_DIR / "results" / "eda"

SPLITS     = ["train", "val", "test"]
PATCH_SIZE = 256
PAD_TO     = 1536   # 6 × 256  (nearest multiple of 256 that is ≥ 1500)


# ── Low-level helpers ─────────────────────────────────────────────────────────

def read_image(path: Path) -> np.ndarray:
    """Read a TIFF satellite image and return it as an RGB uint8 array.

    Parameters
    ----------
    path : Path
        Absolute path to the .tiff file.

    Returns
    -------
    np.ndarray
        Shape (H, W, 3), dtype uint8, channel order RGB.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    """Read a road-mask TIFF and return a binary uint8 array (0 or 255).

    The Massachusetts dataset encodes roads as white pixels (≥128).

    Parameters
    ----------
    path : Path
        Absolute path to the label .tiff file.

    Returns
    -------
    np.ndarray
        Shape (H, W), dtype uint8.  255 = road, 0 = background.
    """
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    return (gray >= 128).astype(np.uint8) * 255


def pad_to_size(arr: np.ndarray, target: int) -> np.ndarray:
    """Zero-pad a spatial array so both H and W equal *target*.

    Parameters
    ----------
    arr : np.ndarray
        Either shape (H, W) or (H, W, C).
    target : int
        Desired spatial dimension (same for both axes).

    Returns
    -------
    np.ndarray
        Padded array with shape (target, target) or (target, target, C).
    """
    h, w = arr.shape[:2]
    pad_h, pad_w = target - h, target - w
    if arr.ndim == 3:
        return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
    return np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant")


def extract_patches(arr: np.ndarray, patch_size: int) -> list:
    """Slice a padded array into non-overlapping square patches.

    Parameters
    ----------
    arr : np.ndarray
        Shape (H, W) or (H, W, C).  H and W must be multiples of *patch_size*.
    patch_size : int
        Side length of each patch in pixels.

    Returns
    -------
    list of np.ndarray
        Flat list of patches in row-major order.
    """
    if arr.ndim == 3:
        raw = patchify(arr, (patch_size, patch_size, arr.shape[2]), step=patch_size)
        n_row, n_col = raw.shape[:2]
        return [raw[r, c, 0] for r in range(n_row) for c in range(n_col)]
    raw = patchify(arr, (patch_size, patch_size), step=patch_size)
    n_row, n_col = raw.shape[:2]
    return [raw[r, c] for r in range(n_row) for c in range(n_col)]


# ── EDA visualisations ────────────────────────────────────────────────────────

def save_eda_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    stem: str,
    out_dir: Path,
    dpi: int = 300,
) -> None:
    """Save a three-panel EDA figure for one image–mask pair.

    The three panels are:
        1. Original satellite image.
        2. Binary road mask (ground truth).
        3. Overlay — road pixels tinted red at 30 % transparency.

    Parameters
    ----------
    image : np.ndarray
        RGB satellite image, shape (H, W, 3).
    mask : np.ndarray
        Binary road mask, shape (H, W), values 0 or 255.
    stem : str
        Base filename (without extension) used for the output PNG.
    out_dir : Path
        Directory in which to save the figure.
    dpi : int
        Output resolution in dots per inch (300 for print quality).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build 30 % transparent red overlay for road pixels
    overlay = image.copy().astype(np.float32)
    road = mask > 128
    alpha = 0.30
    overlay[road, 0] = np.clip(overlay[road, 0] * (1 - alpha) + 255 * alpha, 0, 255)
    overlay[road, 1] = np.clip(overlay[road, 1] * (1 - alpha),               0, 255)
    overlay[road, 2] = np.clip(overlay[road, 2] * (1 - alpha),               0, 255)
    overlay = overlay.astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")

    for ax in axes:
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#4a4e69")

    axes[0].imshow(image)
    axes[0].set_title("Original Satellite Image", color="white", fontsize=13, pad=8)

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Road Mask  (Ground Truth)", color="white", fontsize=13, pad=8)

    axes[2].imshow(overlay)
    road_patch = mpatches.Patch(color=(1.0, 0.2, 0.2), label="Road (30 % overlay)")
    axes[2].legend(
        handles=[road_patch], loc="lower right",
        framealpha=0.6, fontsize=9, labelcolor="white", facecolor="#1a1a2e",
    )
    axes[2].set_title("Overlaid Heatmap", color="white", fontsize=13, pad=8)

    plt.suptitle(f"EDA — {stem}", color="white", fontsize=15, y=1.01)
    plt.tight_layout()
    fig.savefig(
        out_dir / f"{stem}_eda.png",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)


def save_pixel_distribution(
    road_pct_list: list,
    split: str,
    out_dir: Path,
    dpi: int = 300,
) -> None:
    """Save a pixel-distribution chart that quantifies class imbalance.

    Produces two sub-plots side by side:
        • Histogram + KDE of road-pixel percentage across all images.
        • Bar chart comparing mean Road % vs. mean Background %.

    Parameters
    ----------
    road_pct_list : list of float
        Road-pixel percentage (0–100) for each image in the split.
    split : str
        Dataset split name used in the figure title and filename.
    out_dir : Path
        Directory in which to save the figure.
    dpi : int
        Output resolution (300 for print quality).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    mean_road = float(np.mean(road_pct_list))
    mean_bg   = 100.0 - mean_road

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")

    for ax in axes:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")
        ax.xaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#4a4e69")

    # Panel 1 — histogram + KDE
    sns.histplot(
        road_pct_list, bins=30, kde=True, color="#e94560",
        ax=axes[0], edgecolor="none",
    )
    axes[0].axvline(
        mean_road, color="gold", linestyle="--", linewidth=1.5,
        label=f"Mean = {mean_road:.2f} %",
    )
    axes[0].set_xlabel("Road pixel %")
    axes[0].set_ylabel("Image count")
    axes[0].set_title(f"Road Pixel Distribution — {split}")
    axes[0].legend(facecolor="#1a1a2e", labelcolor="white")

    # Panel 2 — bar chart
    bars = axes[1].bar(
        ["Road", "Background"],
        [mean_road, mean_bg],
        color=["#e94560", "#0f3460"],
        edgecolor="none",
        width=0.5,
    )
    axes[1].set_ylabel("Mean pixel %")
    axes[1].set_title("Class Balance  (Road vs. Background)")
    axes[1].set_ylim(0, 110)
    for bar, val in zip(bars, [mean_road, mean_bg]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, val + 1,
            f"{val:.2f} %", ha="center", va="bottom", color="white", fontsize=11,
        )

    plt.suptitle(
        f"Pixel-Level Class Imbalance Analysis — {split}",
        color="white", fontsize=14, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(
        out_dir / f"pixel_distribution_{split}.png",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)

    ratio = mean_bg / mean_road if mean_road > 0 else float("inf")
    print(
        f"  [EDA] {split:5s} — mean road: {mean_road:.3f} %  "
        f"(imbalance ≈ 1 : {ratio:.1f})"
    )


# ── Main tiling loop ──────────────────────────────────────────────────────────

def tile_split(split: str, n_eda_samples: int = 5) -> None:
    """Tile all images in one dataset split into 256×256 patches.

    For each image the function:
        1. Reads the satellite image and its corresponding road mask.
        2. Records the road-pixel percentage for the class-imbalance chart.
        3. Saves a 3-panel EDA overlay for the first *n_eda_samples* images.
        4. Pads both arrays to 1536×1536.
        5. Extracts 36 non-overlapping 256×256 patches from each.
        6. Writes the patch PNGs to data/patches/<split>/{images,masks}/.

    Parameters
    ----------
    split : str
        One of 'train', 'val', 'test'.
    n_eda_samples : int
        Number of full-image EDA overlays to generate.  Kept small to avoid
        producing thousands of PNG files.
    """
    img_dir  = RAW_DIR / split
    mask_dir = RAW_DIR / f"{split}_labels"
    out_img  = PATCH_DIR / split / "images"
    out_msk  = PATCH_DIR / split / "masks"
    eda_dir  = EDA_DIR / split

    out_img.mkdir(parents=True, exist_ok=True)
    out_msk.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(img_dir.glob("*.tiff"))
    road_pct_list = []
    patch_count   = 0

    print(f"\n{'='*60}")
    print(f"  Tiling split : {split}  ({len(img_paths)} images)")
    print(f"{'='*60}")

    for idx, img_path in enumerate(tqdm(img_paths, desc=f"  {split}", unit="img")):
        stem = img_path.stem

        # Labels use .tif (single f); images use .tiff (double f)
        mask_path = mask_dir / (stem + ".tif")
        if not mask_path.exists():
            mask_path = mask_dir / img_path.name   # fallback: same extension
        if not mask_path.exists():
            print(f"  [WARN] mask not found for {img_path.name}, skipping.")
            continue

        image = read_image(img_path)
        mask  = read_mask(mask_path)

        # Class-imbalance statistics
        road_pct = 100.0 * float((mask > 128).sum()) / float(mask.size)
        road_pct_list.append(road_pct)

        # EDA overlay for first N images
        if idx < n_eda_samples:
            save_eda_overlay(image, mask, stem, eda_dir)

        # Pad to 1536×1536 then tile into 256×256 patches
        img_pad = pad_to_size(image, PAD_TO)
        msk_pad = pad_to_size(mask,  PAD_TO)

        img_patches = extract_patches(img_pad, PATCH_SIZE)
        msk_patches = extract_patches(msk_pad, PATCH_SIZE)

        for i, (ip, mp) in enumerate(zip(img_patches, msk_patches)):
            fname = f"{stem}_p{i:03d}.png"
            cv2.imwrite(str(out_img / fname), cv2.cvtColor(ip, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_msk / fname), mp)
            patch_count += 1

    # Pixel-distribution chart for this split
    if road_pct_list:
        save_pixel_distribution(road_pct_list, split, EDA_DIR)

    print(f"  Saved {patch_count:,} patches  →  {PATCH_DIR / split}")


def main() -> None:
    """Entry point: tile all three dataset splits sequentially."""
    print("\n" + "═" * 60)
    print("  Massachusetts Roads Dataset — Tiling & Pre-processing")
    print("═" * 60)

    for split in SPLITS:
        tile_split(split)

    print("\n✔  Pre-processing complete.")
    print(f"   Patches : {PATCH_DIR}")
    print(f"   EDA     : {EDA_DIR}")


if __name__ == "__main__":
    main()
