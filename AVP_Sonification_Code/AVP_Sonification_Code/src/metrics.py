"""Classification metrics and five-seed aggregation.

Conventions taken from the manuscript and supplement:

* label 1 is the positive class (AVP / anti-coronavirus); label 0 the negative class,
* a prediction is positive when y_score >= 0.5,
* precision, recall and F1 refer to label 1,
* undefined precision or MCC denominators are reported as 0,
* AUC is computed from the class-1 scores using average ranks for ties, never from a
  thresholded confusion matrix,
* every metric is multiplied by 100,
* the five-seed summary is the mean and the SAMPLE standard deviation (divisor n-1).
"""

from __future__ import annotations

import math

import numpy as np

METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "mcc", "auc")


def confusion_counts(y_true, y_score, threshold: float = 0.5) -> dict:
    """TN, FP, FN, TP at the given decision threshold."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = (np.asarray(y_score, dtype=float).ravel() >= float(threshold)).astype(int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_score must have the same length")

    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def roc_auc(y_true, y_score) -> float:
    """Rank-based AUC (Mann-Whitney U) with average ranks for ties, on the 0-1 scale.

    Returns 0.0 when one of the two classes is absent, where AUC is undefined.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]

    # Average ranks (1-based) within every group of tied scores.
    ranks = np.empty(len(sorted_scores), dtype=float)
    start = 0
    while start < len(sorted_scores):
        stop = start + 1
        while stop < len(sorted_scores) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[start:stop] = 0.5 * (start + stop + 1)  # mean of ranks start+1 .. stop
        start = stop

    rank_of_sample = np.empty(len(y_score), dtype=float)
    rank_of_sample[order] = ranks

    rank_sum_positive = float(np.sum(rank_of_sample[y_true == 1]))
    u_statistic = rank_sum_positive - n_pos * (n_pos + 1) / 2.0
    return float(u_statistic / (n_pos * n_neg))


def classification_metrics(y_true, y_score, threshold: float = 0.5, scale: float = 100.0) -> dict:
    """All six reported metrics plus the confusion counts, scaled by `scale`."""
    counts = confusion_counts(y_true, y_score, threshold=threshold)
    tn, fp, fn, tp = counts["tn"], counts["fp"], counts["fn"], counts["tp"]
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0          # undefined -> 0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    denominator = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn - fp * fn) / denominator) if denominator > 0 else 0.0   # undefined -> 0

    out = {
        "accuracy": accuracy * scale,
        "precision": precision * scale,
        "recall": recall * scale,
        "f1": f1 * scale,
        "mcc": mcc * scale,
        "auc": roc_auc(y_true, y_score) * scale,
    }
    out.update(counts)
    out["n"] = int(total)
    out["correct"] = int(tp + tn)
    return out


def per_class_metrics(y_true, y_score, threshold: float = 0.5, scale: float = 100.0) -> dict:
    """Precision, recall and F1 for each class separately (manuscript Section IV-B)."""
    counts = confusion_counts(y_true, y_score, threshold=threshold)
    tn, fp, fn, tp = counts["tn"], counts["fp"], counts["fn"], counts["tp"]

    def triple(true_pos, false_pos, false_neg):
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else 0.0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return precision * scale, recall * scale, f1 * scale

    p1, r1, f1_1 = triple(tp, fp, fn)
    p0, r0, f1_0 = triple(tn, fn, fp)
    return {
        "precision_1": p1, "recall_1": r1, "f1_1": f1_1,
        "precision_0": p0, "recall_0": r0, "f1_0": f1_0,
    }


def sample_std(values) -> float:
    """Sample standard deviation, divisor n-1 (0.0 for a single value)."""
    values = np.asarray(list(values), dtype=float)
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def aggregate_seeds(per_seed: list[dict], metrics=METRIC_NAMES) -> dict:
    """mean +/- sample SD across seeds for every metric, plus the number of runs."""
    summary: dict = {"n_runs": len(per_seed)}
    for name in metrics:
        values = [float(run[name]) for run in per_seed if name in run]
        if not values:
            continue
        summary[f"{name}_mean"] = float(np.mean(values))
        summary[f"{name}_std"] = sample_std(values)
    if per_seed and "correct" in per_seed[0] and "n" in per_seed[0]:
        summary["correct_total"] = int(sum(int(run["correct"]) for run in per_seed))
        summary["n_total"] = int(sum(int(run["n"]) for run in per_seed))
    return summary


def format_mean_std(summary: dict, metric: str, decimals: int = 2) -> str:
    """'82.27 +/- 1.53' style string for a table cell."""
    mean = summary.get(f"{metric}_mean")
    std = summary.get(f"{metric}_std")
    if mean is None:
        return "NR"
    if std is None:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def majority_class_accuracy(y_true, scale: float = 100.0) -> float:
    """Accuracy of always predicting the majority class (reported alongside Table II)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    if y_true.size == 0:
        return 0.0
    counts = np.bincount(y_true, minlength=2)
    return float(counts.max() / y_true.size * scale)
