"""
unet.py
=======
Compact U-Net model definitions for CPU-bound road segmentation.

Two model variants are provided:

1. ``CompactUNet``  — pure PyTorch U-Net with 32 initial filters.
   Designed for CPU training: the reduced filter count cuts parameter
   count by ~4× compared to a standard 64-filter U-Net.

2. ``build_model``  — convenience factory that returns an
   ``smp.Unet`` with EfficientNet-B0 backbone when
   ``segmentation_models_pytorch`` is available, falling back to
   ``CompactUNet`` if the library is missing.

EfficientNet-B0 was chosen as the backbone because:
    • It has the best accuracy-to-FLOPS ratio in the EfficientNet family.
    • ImageNet pre-training gives the encoder strong low-level features
      "for free", reducing the amount of data needed to learn road edges.
    • Its compound-scaling means the CPU cost is lower than ResNet-50
      while maintaining comparable (or better) feature quality.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ───────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two consecutive Conv → BatchNorm → ReLU blocks (the U-Net 'cell').

    Parameters
    ----------
    in_channels : int
    out_channels : int
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels,  out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the double-convolution block."""
        return self.block(x)


class Down(nn.Module):
    """Max-pool spatial halving followed by a DoubleConv.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Down-sample and convolve."""
        return self.pool_conv(x)


class Up(nn.Module):
    """Bilinear up-sampling followed by a DoubleConv with skip connection.

    Parameters
    ----------
    in_channels : int
        Number of channels entering the block (encoder skip + decoder).
    out_channels : int
        Number of channels produced by the block.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Up-sample *x*, concatenate *skip*, then convolve.

        Parameters
        ----------
        x : torch.Tensor
            Feature map from the decoder path.
        skip : torch.Tensor
            Corresponding encoder skip-connection feature map.
        """
        x = self.up(x)
        # Handle odd spatial dimensions introduced by padding
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ── Compact U-Net ─────────────────────────────────────────────────────────────

class CompactUNet(nn.Module):
    """CPU-friendly U-Net with 32 initial filters.

    Architecture (filter counts at each level)::

        Encoder:  3 → 32 → 64 → 128 → 256
        Bottleneck:          256 → 512
        Decoder:  256 → 128 → 64 → 32
        Head:     32 → 1  (road probability logit)

    Starting with 32 filters instead of the standard 64 reduces the total
    parameter count from ~31 M to ~7.7 M — a 4× reduction that makes forward
    and backward passes feasible on an Intel Core i7 with 16 GB RAM.

    Parameters
    ----------
    in_channels : int
        Number of input image channels (3 for RGB).
    out_channels : int
        Number of output segmentation classes (1 for binary road / no-road).
    init_features : int
        Number of filters in the first encoder block (default 32).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        init_features: int = 32,
    ):
        super().__init__()
        f = init_features          # shorthand

        # Encoder
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = Down(f,      f * 2)
        self.enc3 = Down(f * 2,  f * 4)
        self.enc4 = Down(f * 4,  f * 8)

        # Bottleneck
        self.bottleneck = Down(f * 8, f * 16)

        # Decoder
        self.dec4 = Up(f * 16 + f * 8,  f * 8)
        self.dec3 = Up(f * 8  + f * 4,  f * 4)
        self.dec2 = Up(f * 4  + f * 2,  f * 2)
        self.dec1 = Up(f * 2  + f,       f)

        # Segmentation head
        self.head = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the U-Net.

        Parameters
        ----------
        x : torch.Tensor
            Input batch, shape (N, 3, H, W).

        Returns
        -------
        torch.Tensor
            Raw logits, shape (N, 1, H, W).  Apply sigmoid for probabilities.
        """
        s1 = self.enc1(x)          # (N,  32, H,   W  )
        s2 = self.enc2(s1)         # (N,  64, H/2, W/2)
        s3 = self.enc3(s2)         # (N, 128, H/4, W/4)
        s4 = self.enc4(s3)         # (N, 256, H/8, W/8)

        b  = self.bottleneck(s4)   # (N, 512, H/16,W/16)

        d4 = self.dec4(b,  s4)     # (N, 256, H/8, W/8)
        d3 = self.dec3(d4, s3)     # (N, 128, H/4, W/4)
        d2 = self.dec2(d3, s2)     # (N,  64, H/2, W/2)
        d1 = self.dec1(d2, s1)     # (N,  32, H,   W  )

        return self.head(d1)       # (N,   1, H,   W  )


# ── Model factory ─────────────────────────────────────────────────────────────

def build_model(use_pretrained_backbone: bool = True) -> nn.Module:
    """Return the best available model for CPU road segmentation.

    Preference order:
    1. ``smp.Unet`` with EfficientNet-B0 backbone + ImageNet weights.
       Best feature extraction quality.  Pre-trained encoder weights mean
       the model starts with strong low-level edge detectors "for free".
    2. ``CompactUNet`` (pure PyTorch, no dependency on smp).
       Used as a fallback if ``segmentation_models_pytorch`` is not installed.

    Parameters
    ----------
    use_pretrained_backbone : bool
        Whether to load ImageNet pre-trained encoder weights.
        Set to ``False`` for offline environments without internet access.

    Returns
    -------
    nn.Module
        The model instance (not moved to any device yet).
    """
    try:
        import segmentation_models_pytorch as smp

        encoder_weights = "imagenet" if use_pretrained_backbone else None
        model = smp.Unet(
            encoder_name="efficientnet-b0",
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            activation=None,          # raw logits — loss applies sigmoid
            decoder_channels=(256, 128, 64, 32, 16),
        )
        print("  [Model] Using smp.Unet + EfficientNet-B0 backbone "
              f"(pretrained={use_pretrained_backbone})")
        return model

    except ImportError:
        model = CompactUNet(in_channels=3, out_channels=1, init_features=32)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  [Model] Using CompactUNet  ({n_params:,} trainable parameters)")
        return model


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in *model*.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    int
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
