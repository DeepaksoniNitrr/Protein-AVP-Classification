"""Inference over one partition and the per-peptide prediction records.

The test partition is touched exactly once per run, after the best validation checkpoint has
been restored (manuscript Section III-D).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .metrics import classification_metrics, majority_class_accuracy, per_class_metrics

PREDICTION_COLUMNS = ("dataset", "seed", "peptide_id", "y_true", "y_score")


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (y_true, y_score, peptide_ids) for every sample of `loader`."""
    model.eval()
    y_true: list[float] = []
    y_score: list[float] = []
    peptide_ids: list[str] = []

    for images, labels, ids in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        scores = torch.sigmoid(logits.float()).detach().cpu().numpy().ravel()
        y_score.extend(scores.tolist())
        y_true.extend(np.asarray(labels).ravel().tolist())
        peptide_ids.extend(list(ids))

    return (
        np.asarray(y_true, dtype=int),
        np.asarray(y_score, dtype=float),
        peptide_ids,
    )


def predictions_frame(y_true, y_score, peptide_ids, subset: str, seed: int) -> pd.DataFrame:
    """Per-peptide prediction records, schema of Supplementary Table S11."""
    return pd.DataFrame({
        "dataset": subset,
        "seed": int(seed),
        "peptide_id": list(peptide_ids),
        "y_true": np.asarray(y_true, dtype=int),
        "y_score": np.asarray(y_score, dtype=float),
    })[list(PREDICTION_COLUMNS)]


def evaluate_run(model, loader, device, subset: str, seed: int, threshold: float = 0.5) -> dict:
    """Evaluate once and return metrics plus the prediction records."""
    y_true, y_score, peptide_ids = predict(model, loader, device)

    metrics = classification_metrics(y_true, y_score, threshold=threshold)
    metrics.update(per_class_metrics(y_true, y_score, threshold=threshold))
    metrics["majority_accuracy"] = majority_class_accuracy(y_true)
    metrics["n_positive"] = int(np.sum(y_true == 1))
    metrics["n_negative"] = int(np.sum(y_true == 0))
    metrics["threshold"] = float(threshold)
    metrics["seed"] = int(seed)
    metrics["dataset"] = subset

    return {
        "metrics": metrics,
        "predictions": predictions_frame(y_true, y_score, peptide_ids, subset, seed),
    }


def save_run(run_dir: str | Path, metrics: dict, predictions: pd.DataFrame,
             history: pd.DataFrame | None = None, extra: dict | None = None) -> Path:
    """Write metrics.json, predictions.csv and history.csv of one run."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    payload = dict(metrics)
    if extra:
        payload.update(extra)
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_jsonable)

    predictions.to_csv(run_dir / "predictions.csv", index=False)
    if history is not None and len(history):
        history.to_csv(run_dir / "history.csv", index=False)
    return run_dir


def load_run(run_dir: str | Path) -> dict | None:
    """Read back one run's metrics.json, or None when the run has not been executed."""
    path = Path(run_dir) / "metrics.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)
