"""
losses.py
=========
Combined BCE + Dice loss for road segmentation.

Roads are thin, sparse structures that occupy a small fraction of each image.
A pure Binary Cross-Entropy (BCE) loss would be dominated by the majority
background class and ignore the rare road pixels.  Dice Loss directly
optimises the overlap between prediction and ground truth, making it ideal
for highly imbalanced segmentation tasks.

The combined loss is:
    L = alpha * BCE + (1 - alpha) * Dice

with ``alpha = 0.5`` by default (equal weighting).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice Loss for binary segmentation.

    Parameters
    ----------
    smooth : float
        Small constant added to both numerator and denominator to prevent
        division by zero and improve gradient flow near 0.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute soft Dice loss.

        Parameters
        ----------
        logits : torch.Tensor
            Raw model outputs (before sigmoid), shape (N, 1, H, W).
        targets : torch.Tensor
            Binary ground-truth masks, shape (N, 1, H, W), values in {0, 1}.

        Returns
        -------
        torch.Tensor
            Scalar Dice loss, value in [0, 1].
        """
        probs = torch.sigmoid(logits)
        probs   = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Weighted combination of Binary Cross-Entropy and Dice Loss.

    Parameters
    ----------
    alpha : float
        Weight assigned to BCE.  ``(1 - alpha)`` is assigned to Dice.
        Default 0.5 gives equal weighting.
    smooth : float
        Smoothing constant passed to :class:`DiceLoss`.
    pos_weight : float or None
        Optional positive-class weight for BCE to further address imbalance.
        If ``None`` no class weighting is applied.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        smooth: float = 1.0,
        pos_weight: float = None,
    ):
        super().__init__()
        self.alpha     = alpha
        self.dice_loss = DiceLoss(smooth=smooth)

        if pos_weight is not None:
            pw = torch.tensor([pos_weight])
            self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute BCE + Dice combined loss.

        Parameters
        ----------
        logits : torch.Tensor
            Raw model outputs (before sigmoid), shape (N, 1, H, W).
        targets : torch.Tensor
            Binary ground-truth masks, shape (N, 1, H, W).

        Returns
        -------
        torch.Tensor
            Scalar combined loss.
        """
        bce  = self.bce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return self.alpha * bce + (1.0 - self.alpha) * dice
