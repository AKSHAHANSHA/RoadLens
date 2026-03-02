"""
train.py
========
Production training script for the Massachusetts Roads segmentation model.

Features
--------
• BCE + Dice combined loss to handle thin-road class imbalance.
• Early Stopping  — stops training when ``val_loss`` does not improve for
  ``PATIENCE`` consecutive epochs.
• Model Checkpointing — saves ``results/training/best_road_model.pth`` every
  time a new best validation loss is achieved.
• Per-epoch logging of Loss, IoU, F1, Precision, and Recall for both splits.
• Post-training Performance Dashboard saved as a high-DPI PNG:
    1. Training vs. Validation Loss curve.
    2. Precision-Recall Curve (from best epoch probabilities).
    3. F1 and IoU tracked over epochs.
    4. Truth-Table visual  (TP / TN / FP / FN example patches).

Usage
-----
    python train.py

All hyper-parameters are defined in the CONFIG block below.
"""

import gc
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ── Project imports ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.models.unet       import build_model, count_parameters
from src.utils.dataset     import RoadPatchDataset, get_train_transforms, get_val_transforms
from src.utils.losses      import BCEDiceLoss
from src.utils.metrics     import (
    compute_all_metrics,
    precision_recall_curve_data,
)

# ── Configuration ─────────────────────────────────────────────────────────────
CONFIG = {
    "patch_dir":         BASE_DIR / "data" / "patches",
    "results_dir":       BASE_DIR / "results" / "training",
    "checkpoint_path":   BASE_DIR / "results" / "training" / "best_road_model_r2.pth",

    # Training
    "epochs":            50,
    "batch_size":        2,       # reduced to 2 — prevents RAM exhaustion on long runs
    "learning_rate":     5e-4,    # lower LR — pretrained encoder needs gentle fine-tuning
    "weight_decay":      1e-4,
    "patience":          7,       # more patience — pretrained models improve more slowly

    # Subset sampling — keeps each epoch to ~25-35 min on CPU
    "max_train_samples": 8000,    # more patches — pretrained backbone can use them
    "max_val_samples":   None,    # use all 504 val patches

    # Loss
    "bce_weight":        0.5,     # alpha for BCE; (1-alpha) for Dice
    "pos_weight":        None,    # set e.g. 5.0 to up-weight road pixels in BCE

    # Model
    "pretrained_backbone": True,  # EfficientNet-B0 with ImageNet weights — the big lever

    # Misc
    "num_workers":       0,       # 0 is safer on Windows
    "threshold":         0.5,
    "seed":              42,
}


# ── Early stopping ────────────────────────────────────────────────────────────

class EarlyStopping:
    """Stop training when validation loss stops improving.

    Parameters
    ----------
    patience : int
        Number of epochs with no improvement before stopping.
    min_delta : float
        Minimum absolute improvement to count as an improvement.
    checkpoint_path : Path
        File path where the best model state dict is saved.
    """

    def __init__(self, patience: int, min_delta: float = 1e-4,
                 checkpoint_path: Path = None):
        self.patience         = patience
        self.min_delta        = min_delta
        self.checkpoint_path  = checkpoint_path
        self.best_loss        = float("inf")
        self.counter          = 0
        self.best_epoch       = 0

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Check whether to stop training.

        Saves the model whenever a new best is reached.

        Parameters
        ----------
        val_loss : float
            Current epoch validation loss.
        model : nn.Module
            Model to checkpoint.
        epoch : int
            Current epoch number (1-indexed, for logging).

        Returns
        -------
        bool
            ``True`` if training should stop, ``False`` otherwise.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.best_epoch = epoch
            self.counter    = 0
            if self.checkpoint_path:
                torch.save(model.state_dict(), self.checkpoint_path)
                print(f"    ✔  Checkpoint saved  (val_loss={val_loss:.4f})")
        else:
            self.counter += 1
            print(f"    EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                return True
        return False


# ── One epoch helpers ─────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer = None,
    device: torch.device = torch.device("cpu"),
    threshold: float = 0.5,
) -> dict:
    """Run one full pass over *loader*.

    Parameters
    ----------
    model : nn.Module
    loader : DataLoader
    criterion : nn.Module
    optimiser : Optimizer or None
        If ``None`` the function runs in evaluation mode (no gradients).
    device : torch.device
    threshold : float
        Binary decision threshold for metric computation.

    Returns
    -------
    dict
        Keys: ``"loss"``, ``"iou"``, ``"f1"``, ``"precision"``, ``"recall"``.
    """
    training = optimiser is not None
    model.train(training)

    total_loss  = 0.0
    running_tp  = running_fp = running_fn = 0

    # Keep only first 50 batches of raw probabilities for the PR-curve —
    # avoids accumulating gigabytes of float32 over thousands of batches.
    sample_probs, sample_tgts = [], []
    MAX_SAMPLE_BATCHES = 50

    with torch.set_grad_enabled(training):
        for batch_idx, (images, masks) in enumerate(loader):
            images = images.to(device)
            masks  = masks.to(device)

            logits = model(images)
            loss   = criterion(logits, masks)

            if training:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            total_loss += loss.item() * images.size(0)

            probs_np = torch.sigmoid(logits).detach().cpu().numpy()
            tgts_np  = masks.detach().cpu().numpy()
            preds_bin = (probs_np >= threshold).astype(np.uint8)
            tgts_bin  = (tgts_np  >= 0.5      ).astype(np.uint8)

            # Running confusion-matrix counts (memory-safe)
            running_tp += int((preds_bin & tgts_bin).sum())
            running_fp += int((preds_bin & (1 - tgts_bin)).sum())
            running_fn += int(((1 - preds_bin) & tgts_bin).sum())

            # Small raw sample for PR-curve only
            if batch_idx < MAX_SAMPLE_BATCHES:
                sample_probs.append(probs_np.ravel())
                sample_tgts.append(tgts_bin.ravel())

    avg_loss  = total_loss / len(loader.dataset)
    eps       = 1e-8
    iou       = running_tp / (running_tp + running_fp + running_fn + eps)
    f1        = (2 * running_tp) / (2 * running_tp + running_fp + running_fn + eps)
    precision = running_tp / (running_tp + running_fp + eps)
    recall    = running_tp / (running_tp + running_fn + eps)

    pr_probs = np.concatenate(sample_probs) if sample_probs else np.zeros(1)
    pr_tgts  = np.concatenate(sample_tgts)  if sample_tgts  else np.zeros(1)

    return {
        "loss":      avg_loss,
        "iou":       float(iou),
        "f1":        float(f1),
        "precision": float(precision),
        "recall":    float(recall),
        "probs":     pr_probs,   # sampled — used only for PR-curve
        "tgts":      pr_tgts,
    }


# ── Dashboard plots ───────────────────────────────────────────────────────────

def plot_training_dashboard(
    history: dict,
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    results_dir: Path,
    dpi: int = 300,
) -> None:
    """Save the 4-panel post-training performance dashboard.

    Panels
    ------
    1. Training vs. Validation Loss (line chart).
    2. Precision-Recall Curve (from best-epoch probabilities).
    3. F1 and IoU tracked over epochs.
    4. Precision and Recall tracked over epochs.

    Parameters
    ----------
    history : dict
        Keys ``"train_loss"``, ``"val_loss"``, ``"val_iou"``, ``"val_f1"``,
        ``"val_precision"``, ``"val_recall"`` — each a list of per-epoch values.
    val_probs : np.ndarray
        Sigmoid probabilities from the best checkpoint on the validation set.
    val_targets : np.ndarray
        Ground-truth binary labels for the validation set.
    results_dir : Path
    dpi : int
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig = plt.figure(figsize=(18, 14), dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    style = dict(facecolor="#16213e", tick_params=dict(colors="white"))

    def _style_ax(ax, title: str):
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        ax.title.set_color("white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.set_title(title, fontsize=12, pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#4a4e69")

    # ── Panel 1: Loss curves ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1, "Training vs. Validation Loss")
    ax1.plot(epochs, history["train_loss"], color="#e94560", lw=2, label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   color="#0f9b8e", lw=2, label="Val Loss", linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(facecolor="#1a1a2e", labelcolor="white")

    # ── Panel 2: Precision-Recall curve ──────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, "Precision-Recall Curve")
    precisions, recalls = precision_recall_curve_data(val_probs, val_targets)
    ax2.plot(recalls, precisions, color="#e94560", lw=2)
    ax2.fill_between(recalls, precisions, alpha=0.15, color="#e94560")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axhline(0.85, color="gold", linestyle=":", linewidth=1, label="Target P=0.85")
    ax2.axvline(0.75, color="cyan", linestyle=":", linewidth=1, label="Target R=0.75")
    ax2.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)

    # ── Panel 3: F1 & IoU over epochs ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3, "F1 & IoU over Epochs")
    ax3.plot(epochs, history["val_f1"],  color="#e94560", lw=2, label="F1")
    ax3.plot(epochs, history["val_iou"], color="#0f9b8e", lw=2, label="IoU", linestyle="--")
    ax3.axhline(0.80, color="gold",  linestyle=":", linewidth=1, label="F1 target 0.80")
    ax3.axhline(0.65, color="cyan",  linestyle=":", linewidth=1, label="IoU target 0.65")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Score")
    ax3.set_ylim(0, 1)
    ax3.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=9)

    # ── Panel 4: Precision & Recall over epochs ───────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4, "Precision & Recall over Epochs")
    ax4.plot(epochs, history["val_precision"], color="#a29bfe", lw=2, label="Precision")
    ax4.plot(epochs, history["val_recall"],    color="#fd79a8", lw=2, label="Recall", linestyle="--")
    ax4.axhline(0.85, color="gold", linestyle=":", linewidth=1, label="P target 0.85")
    ax4.axhline(0.75, color="cyan", linestyle=":", linewidth=1, label="R target 0.75")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Score")
    ax4.set_ylim(0, 1)
    ax4.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=9)

    plt.suptitle("Road Segmentation — Training Dashboard", color="white", fontsize=16, y=1.01)
    fig.savefig(
        results_dir / "training_dashboard.png",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        dpi=dpi,
    )
    plt.close(fig)
    print(f"  [Plot] Dashboard saved  →  {results_dir / 'training_dashboard.png'}")


def plot_truth_table(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    results_dir: Path,
    threshold: float = 0.5,
    dpi: int = 300,
) -> None:
    """Save a 2×2 truth-table visual showing TP, TN, FP, FN examples.

    Each quadrant contains one representative 256×256 patch that best
    illustrates that prediction category.

    Parameters
    ----------
    model : nn.Module
    val_loader : DataLoader
    device : torch.device
    results_dir : Path
    threshold : float
    dpi : int
    """
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    examples = {"TP": None, "TN": None, "FP": None, "FN": None}

    with torch.no_grad():
        for images, masks in val_loader:
            if all(v is not None for v in examples.values()):
                break
            logits = model(images.to(device))
            probs  = torch.sigmoid(logits).cpu().numpy()  # (N,1,H,W)
            preds  = (probs >= threshold).astype(np.uint8)
            tgts   = masks.numpy().astype(np.uint8)       # (N,1,H,W)

            for i in range(images.size(0)):
                img_np   = images[i].permute(1, 2, 0).numpy()
                img_vis  = np.clip(img_np * std + mean, 0, 1)
                pred_map = preds[i, 0]
                gt_map   = tgts[i, 0]
                prob_map = probs[i, 0]

                tp_frac = float((pred_map & gt_map).sum()) / float(gt_map.sum() + 1)
                tn_frac = float(((1-pred_map) & (1-gt_map)).sum()) / float((1-gt_map).sum() + 1)
                fp_frac = float((pred_map & (1-gt_map)).sum()) / float(pred_map.sum() + 1)
                fn_frac = float(((1-pred_map) & gt_map).sum()) / float((1-pred_map).sum() + 1)

                if examples["TP"] is None and tp_frac > 0.30:
                    examples["TP"] = (img_vis, gt_map, pred_map, prob_map)
                if examples["TN"] is None and tn_frac > 0.95 and tp_frac < 0.05:
                    examples["TN"] = (img_vis, gt_map, pred_map, prob_map)
                if examples["FP"] is None and fp_frac > 0.30:
                    examples["FP"] = (img_vis, gt_map, pred_map, prob_map)
                if examples["FN"] is None and fn_frac > 0.30:
                    examples["FN"] = (img_vis, gt_map, pred_map, prob_map)

    labels = {
        "TP": "True Positive\n(Correctly identified road)",
        "TN": "True Negative\n(Correctly identified background)",
        "FP": "False Positive\n(Model hallucinated a road)",
        "FN": "False Negative\n(Model missed a road)",
    }
    colors = {"TP": "#00b894", "TN": "#0984e3", "FP": "#d63031", "FN": "#e17055"}
    order  = [("TP", "FP"), ("FN", "TN")]

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=dpi)
    fig.patch.set_facecolor("#1a1a2e")

    for row_idx, row in enumerate(order):
        for col_idx, key in enumerate(row):
            ax = axes[row_idx][col_idx]
            ax.set_facecolor("#1a1a2e")
            ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            for spine in ax.spines.values():
                spine.set_edgecolor(colors[key])
                spine.set_linewidth(3)

            ex = examples.get(key)
            if ex is not None:
                img_vis, gt, pred, prob = ex
                overlay = img_vis.copy()
                overlay[pred == 1] = overlay[pred == 1] * 0.5 + np.array([1, 0.2, 0.2]) * 0.5
                ax.imshow(np.clip(overlay, 0, 1))
            else:
                ax.text(0.5, 0.5, "No example\nfound",
                        ha="center", va="center", color="white", fontsize=11,
                        transform=ax.transAxes)

            ax.set_title(labels[key], color=colors[key], fontsize=11, pad=6)

    plt.suptitle("Truth Table — Prediction Categories", color="white", fontsize=15, y=1.01)
    plt.tight_layout()
    fig.savefig(
        results_dir / "truth_table.png",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        dpi=dpi,
    )
    plt.close(fig)
    print(f"  [Plot] Truth table saved  →  {results_dir / 'truth_table.png'}")


# ── Main training entry point ─────────────────────────────────────────────────

def main() -> None:
    """Run the full training pipeline."""
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    device = torch.device("cpu")
    CONFIG["results_dir"].mkdir(parents=True, exist_ok=True)

    print("\n" + "═" * 60)
    print("  Massachusetts Roads — Model Training")
    print("═" * 60)
    print(f"  Device : {device}")
    print(f"  Config : batch={CONFIG['batch_size']}, lr={CONFIG['learning_rate']}, "
          f"patience={CONFIG['patience']}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = RoadPatchDataset(
        CONFIG["patch_dir"], "train", transforms=get_train_transforms(),
        max_samples=CONFIG["max_train_samples"], seed=CONFIG["seed"],
    )
    val_ds = RoadPatchDataset(
        CONFIG["patch_dir"], "val", transforms=get_val_transforms(),
        max_samples=CONFIG["max_val_samples"], seed=CONFIG["seed"],
    )

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG["batch_size"],
        shuffle=True,  num_workers=CONFIG["num_workers"], pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=False,
    )

    print(f"  Train patches : {len(train_ds):,}  (sampled from 39,888)")
    print(f"  Val   patches : {len(val_ds):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(use_pretrained_backbone=CONFIG["pretrained_backbone"])
    model = model.to(device)
    print(f"  Parameters    : {count_parameters(model):,}")

    # ── Loss & optimiser ──────────────────────────────────────────────────────
    criterion = BCEDiceLoss(
        alpha=CONFIG["bce_weight"],
        pos_weight=CONFIG["pos_weight"],
    )
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=3
    )
    early_stop = EarlyStopping(
        patience=CONFIG["patience"],
        checkpoint_path=CONFIG["checkpoint_path"],
    )

    # ── History ───────────────────────────────────────────────────────────────
    history = {
        "train_loss":    [],
        "val_loss":      [],
        "val_iou":       [],
        "val_f1":        [],
        "val_precision": [],
        "val_recall":    [],
    }
    best_val_probs   = None
    best_val_targets = None

    # ── Epoch loop ────────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    for epoch in range(1, CONFIG["epochs"] + 1):
        print(f"\n  Epoch {epoch:3d}/{CONFIG['epochs']}")

        train_m = run_epoch(model, train_loader, criterion, optimiser, device,
                            CONFIG["threshold"])
        val_m   = run_epoch(model, val_loader,   criterion, None,      device,
                            CONFIG["threshold"])

        scheduler.step(val_m["loss"])

        history["train_loss"].append(train_m["loss"])
        history["val_loss"].append(val_m["loss"])
        history["val_iou"].append(val_m["iou"])
        history["val_f1"].append(val_m["f1"])
        history["val_precision"].append(val_m["precision"])
        history["val_recall"].append(val_m["recall"])

        print(
            f"    Train Loss={train_m['loss']:.4f} | "
            f"Val Loss={val_m['loss']:.4f}  "
            f"IoU={val_m['iou']:.4f}  F1={val_m['f1']:.4f}  "
            f"P={val_m['precision']:.4f}  R={val_m['recall']:.4f}"
        )

        if val_m["loss"] <= min(history["val_loss"]):
            best_val_probs   = val_m["probs"].copy()
            best_val_targets = val_m["tgts"].copy()

        # Free fragmented CPU memory between epochs
        gc.collect()

        if early_stop(val_m["loss"], model, epoch):
            print(f"\n  Early stopping triggered at epoch {epoch}. "
                  f"Best epoch: {early_stop.best_epoch}.")
            break

    # ── Post-training visuals ─────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print("  Generating performance dashboard …")

    plot_training_dashboard(history, best_val_probs, best_val_targets,
                            CONFIG["results_dir"])

    # Load best checkpoint for truth-table
    if CONFIG["checkpoint_path"].exists():
        model.load_state_dict(torch.load(CONFIG["checkpoint_path"],
                                         map_location=device))
        print("  Best checkpoint loaded for truth-table generation.")

    plot_truth_table(model, val_loader, device, CONFIG["results_dir"],
                     CONFIG["threshold"])

    # Final summary
    best_iou = max(history["val_iou"]) if history["val_iou"] else 0.0
    best_f1  = max(history["val_f1"])  if history["val_f1"]  else 0.0
    print("\n" + "═" * 60)
    print("  Training complete.")
    print(f"  Best val IoU : {best_iou:.4f}  (target > 0.65)")
    print(f"  Best val F1  : {best_f1:.4f}  (target > 0.80)")
    print(f"  Checkpoint   : {CONFIG['checkpoint_path']}")
    print("═" * 60)


if __name__ == "__main__":
    main()
