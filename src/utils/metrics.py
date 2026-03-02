"""
metrics.py
==========
Pixel-level segmentation metrics for binary road detection.

All functions operate on flattened prediction / target tensors (or numpy
arrays) and return plain Python floats for easy logging.

Metrics implemented
-------------------
• IoU  (Intersection over Union / Jaccard Index) — the gold standard.
• F1   (Dice coefficient on hard predictions).
• Precision — fraction of predicted road pixels that are truly roads.
• Recall    — fraction of true road pixels that the model detected.
"""

import numpy as np
import torch


def _to_numpy(t) -> np.ndarray:
    """Convert a torch.Tensor or numpy array to a flat numpy binary array."""
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    return t.astype(np.float32).ravel()


def compute_iou(preds: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> float:
    """Compute Intersection over Union (Jaccard Index).

    IoU = TP / (TP + FP + FN)

    A value above 0.60 is considered strong for student road-segmentation
    projects on this dataset.

    Parameters
    ----------
    preds : array-like
        Raw sigmoid probabilities or hard binary predictions.
    targets : array-like
        Binary ground-truth labels (0 or 1).
    threshold : float
        Decision threshold converting probabilities to binary predictions.

    Returns
    -------
    float
        IoU score in [0, 1].
    """
    preds   = (_to_numpy(preds) >= threshold).astype(np.uint8)
    targets = (_to_numpy(targets) >= threshold).astype(np.uint8)

    intersection = (preds & targets).sum()
    union        = (preds | targets).sum()
    return float(intersection) / float(union + 1e-8)


def compute_f1(preds: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> float:
    """Compute F1 score (harmonic mean of Precision and Recall).

    F1 = 2*TP / (2*TP + FP + FN)

    Parameters
    ----------
    preds : array-like
        Raw sigmoid probabilities or hard binary predictions.
    targets : array-like
        Binary ground-truth labels.
    threshold : float
        Decision threshold.

    Returns
    -------
    float
        F1 score in [0, 1].
    """
    preds   = (_to_numpy(preds) >= threshold).astype(np.uint8)
    targets = (_to_numpy(targets) >= threshold).astype(np.uint8)

    tp = (preds & targets).sum()
    fp = (preds & (1 - targets)).sum()
    fn = ((1 - preds) & targets).sum()
    return float(2 * tp) / float(2 * tp + fp + fn + 1e-8)


def compute_precision(
    preds: np.ndarray, targets: np.ndarray, threshold: float = 0.5
) -> float:
    """Compute Precision = TP / (TP + FP).

    High precision means the model rarely hallucinates roads in forests or
    urban backgrounds.

    Parameters
    ----------
    preds : array-like
        Raw sigmoid probabilities or hard binary predictions.
    targets : array-like
        Binary ground-truth labels.
    threshold : float
        Decision threshold.

    Returns
    -------
    float
        Precision score in [0, 1].
    """
    preds   = (_to_numpy(preds) >= threshold).astype(np.uint8)
    targets = (_to_numpy(targets) >= threshold).astype(np.uint8)

    tp = (preds & targets).sum()
    fp = (preds & (1 - targets)).sum()
    return float(tp) / float(tp + fp + 1e-8)


def compute_recall(
    preds: np.ndarray, targets: np.ndarray, threshold: float = 0.5
) -> float:
    """Compute Recall = TP / (TP + FN).

    High recall means the model does not "break" the road line — it finds
    most of the road pixels.

    Parameters
    ----------
    preds : array-like
        Raw sigmoid probabilities or hard binary predictions.
    targets : array-like
        Binary ground-truth labels.
    threshold : float
        Decision threshold.

    Returns
    -------
    float
        Recall score in [0, 1].
    """
    preds   = (_to_numpy(preds) >= threshold).astype(np.uint8)
    targets = (_to_numpy(targets) >= threshold).astype(np.uint8)

    tp = (preds & targets).sum()
    fn = ((1 - preds) & targets).sum()
    return float(tp) / float(tp + fn + 1e-8)


def compute_all_metrics(
    preds: np.ndarray, targets: np.ndarray, threshold: float = 0.5
) -> dict:
    """Compute IoU, F1, Precision, and Recall in a single call.

    Parameters
    ----------
    preds : array-like
        Raw sigmoid probabilities or hard binary predictions.
    targets : array-like
        Binary ground-truth labels.
    threshold : float
        Decision threshold.

    Returns
    -------
    dict
        Keys: ``"iou"``, ``"f1"``, ``"precision"``, ``"recall"``.
    """
    return {
        "iou":       compute_iou(preds, targets, threshold),
        "f1":        compute_f1(preds, targets, threshold),
        "precision": compute_precision(preds, targets, threshold),
        "recall":    compute_recall(preds, targets, threshold),
    }


def precision_recall_curve_data(
    probs: np.ndarray, targets: np.ndarray, n_thresholds: int = 50
) -> tuple:
    """Generate (precision, recall) pairs across a range of thresholds.

    Used for plotting the Precision-Recall curve in the training dashboard.

    Parameters
    ----------
    probs : array-like
        Sigmoid probabilities, shape (N,).
    targets : array-like
        Binary ground-truth labels, shape (N,).
    n_thresholds : int
        Number of threshold values to evaluate.

    Returns
    -------
    tuple of (list[float], list[float])
        ``(precisions, recalls)`` both of length *n_thresholds*.
    """
    probs   = _to_numpy(probs)
    targets = (_to_numpy(targets) >= 0.5).astype(np.uint8)

    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    precisions, recalls = [], []

    for t in thresholds:
        p_bin = (probs >= t).astype(np.uint8)
        tp = (p_bin & targets).sum()
        fp = (p_bin & (1 - targets)).sum()
        fn = ((1 - p_bin) & targets).sum()
        precisions.append(float(tp) / float(tp + fp + 1e-8))
        recalls.append(float(tp) / float(tp + fn + 1e-8))

    return precisions, recalls
