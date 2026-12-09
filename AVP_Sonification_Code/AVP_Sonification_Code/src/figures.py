"""Figures built from the saved prediction records and training histories.

    roc_<subset>.png          test-set ROC of all five seeds, legend per seed, mean +/- SD title
    confusion_<subset>.png    confusion matrix of the MEDIAN-accuracy run, counts and row-%
    loss_<subset>.png         training / validation loss of that same run, best epoch marked

Nothing here invents a value: every panel is read from `results/.../predictions.csv` and
`results/.../history.csv`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data_splits import CLASS_NAMES  # noqa: E402
from .metrics import confusion_counts, roc_auc, sample_std  # noqa: E402


def roc_figure(runs: list[dict], path: str | Path, title: str = "") -> Path:
    """`runs` items: {'seed': int, 'y_true': array, 'y_score': array}."""
    from sklearn.metrics import roc_curve

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    aucs = []
    for run in sorted(runs, key=lambda r: int(r["seed"])):
        fpr, tpr, _ = roc_curve(run["y_true"], run["y_score"])
        auc = roc_auc(run["y_true"], run["y_score"])
        aucs.append(auc)
        ax.plot(fpr, tpr, linewidth=1.4, label=f"seed {int(run['seed'])} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    if aucs:
        mean, std = 100.0 * float(np.mean(aucs)), 100.0 * sample_std(aucs)
        ax.set_title(f"{title}\nAUC {mean:.2f} ± {std:.2f}" if title
                     else f"AUC {mean:.2f} ± {std:.2f}")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def confusion_figure(y_true, y_score, path: str | Path, subset: str = "", seed=None,
                     threshold: float = 0.5, normalize_rows: bool = True) -> Path:
    """Counts with row-wise percentages, rows = true classes, columns = predicted classes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    counts = confusion_counts(y_true, y_score, threshold=threshold)
    matrix = np.array([[counts["tn"], counts["fp"]],
                       [counts["fn"], counts["tp"]]], dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(matrix, np.where(row_sums == 0, 1, row_sums)) * 100.0

    names = CLASS_NAMES.get(subset, {0: "negative", 1: "positive"})
    labels = [f"{names.get(0, 'negative')}\n(0)", f"{names.get(1, 'positive')}\n(1)"]

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    image = ax.imshow(percentages if normalize_rows else matrix, cmap="Blues",
                      vmin=0, vmax=100 if normalize_rows else matrix.max())
    ax.set_xticks([0, 1], labels=["predicted 0", "predicted 1"])
    ax.set_yticks([0, 1], labels=labels, fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    total = int(matrix.sum())
    header = f"ENNAVIA-{subset}" if subset else "Confusion matrix"
    if seed is not None:
        header += f", seed {seed}"
    ax.set_title(f"{header}  (test n = {total})", fontsize=10)

    for i in range(2):
        for j in range(2):
            value = percentages[i, j] if normalize_rows else matrix[i, j]
            colour = "white" if value > (50 if normalize_rows else matrix.max() / 2) else "black"
            ax.text(j, i, f"{int(matrix[i, j])}\n{percentages[i, j]:.1f}%",
                    ha="center", va="center", color=colour, fontsize=11)

    fig.colorbar(image, ax=ax, shrink=0.8,
                 label="row-normalized %" if normalize_rows else "count")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def loss_figure(history: pd.DataFrame, path: str | Path, title: str = "",
                best_epoch: int | None = None) -> Path:
    """Training and validation loss, with the restored checkpoint marked by a dotted line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(history["epoch"], history["train_loss"], linewidth=1.4, label="training loss")
    ax.plot(history["epoch"], history["val_loss"], linewidth=1.4, label="validation loss")

    if best_epoch is None and "val_loss" in history:
        best_epoch = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    if best_epoch is not None:
        ax.axvline(best_epoch, linestyle=":", color="black", linewidth=1.1,
                   label=f"restored checkpoint (epoch {best_epoch})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (BCE + L2 penalty)")
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def median_accuracy_seed(per_seed: list[dict]) -> int | None:
    """Seed whose test accuracy is the median of the five runs (used by Figs. 5 and 6)."""
    if not per_seed:
        return None
    ordered = sorted(per_seed, key=lambda run: float(run["accuracy"]))
    return int(ordered[(len(ordered) - 1) // 2]["seed"])
