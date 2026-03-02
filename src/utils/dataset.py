"""
dataset.py
==========
PyTorch Dataset for the Massachusetts Roads patch dataset.

Each sample is a (image, mask) pair where:
    • image — float32 tensor, shape (3, 256, 256), values in [0, 1].
    • mask  — float32 tensor, shape (1, 256, 256), values in {0, 1}.

Albumentations is used for data augmentation (train split only).
"""

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_train_transforms() -> A.Compose:
    """Return an augmentation pipeline suitable for road-segmentation training.

    Augmentations applied
    ---------------------
    • Random horizontal + vertical flips.
    • Random 90-degree rotation.
    • Mild brightness / contrast jitter.
    • Normalise with ImageNet statistics (matches EfficientNet pre-training).
    • Convert to (C, H, W) float32 tensor.

    Returns
    -------
    A.Compose
        Albumentations composition applied to both image and mask.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms() -> A.Compose:
    """Return a deterministic transform pipeline for validation / test.

    Only normalisation and tensor conversion are applied — no augmentation.

    Returns
    -------
    A.Compose
        Albumentations composition applied to both image and mask.
    """
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


# ── Dataset class ─────────────────────────────────────────────────────────────

class RoadPatchDataset(Dataset):
    """PyTorch Dataset that loads 256×256 road-segmentation patch pairs.

    Expects the directory layout produced by ``src/utils/preprocess.py``::

        data/patches/<split>/images/*.png
        data/patches/<split>/masks/*.png

    Parameters
    ----------
    patch_dir : Path
        Root patch directory, e.g. ``BASE_DIR / "data" / "patches"``.
    split : str
        One of ``"train"``, ``"val"``, or ``"test"``.
    transforms : A.Compose, optional
        Albumentations transform applied to every (image, mask) pair.
        If ``None`` only basic tensor conversion is performed.
    """

    def __init__(self, patch_dir: Path, split: str, transforms=None,
                 max_samples: int = None, seed: int = 42):
        self.img_dir    = Path(patch_dir) / split / "images"
        self.msk_dir    = Path(patch_dir) / split / "masks"
        self.transforms = transforms

        all_paths = sorted(self.img_dir.glob("*.png"))
        if len(all_paths) == 0:
            raise FileNotFoundError(
                f"No PNG patches found in {self.img_dir}. "
                "Run src/utils/preprocess.py first."
            )

        if max_samples is not None and max_samples < len(all_paths):
            import random
            rng = random.Random(seed)
            self.img_paths = rng.sample(all_paths, max_samples)
        else:
            self.img_paths = all_paths

    def __len__(self) -> int:
        """Return the number of patches in this split."""
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        """Load and return a single (image, mask) pair as tensors.

        Parameters
        ----------
        idx : int
            Index into the patch list.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(image, mask)`` where image has shape ``(3, 256, 256)`` and
            mask has shape ``(1, 256, 256)``, both float32.
        """
        img_path = self.img_paths[idx]
        msk_path = self.msk_dir / img_path.name

        image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        mask  = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)

        # Binarise mask: road = 1, background = 0
        mask = (mask >= 128).astype(np.float32)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]      # (3, H, W) float32
            mask  = augmented["mask"]       # (H, W) float32
        else:
            image = image.astype(np.float32) / 255.0
            image = np.transpose(image, (2, 0, 1))
            import torch
            image = torch.from_numpy(image)
            mask  = torch.from_numpy(mask)

        # Ensure mask has channel dimension: (1, H, W)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return image, mask
