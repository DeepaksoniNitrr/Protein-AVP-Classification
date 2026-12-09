"""Tables assembled from the saved runs.

    table2_selected_configurations.csv   manuscript Table II
    table6_backbone_attention.csv        manuscript Table VI (nine configurations)
    per_seed_<SUBSET>.csv                per-seed TN/FP/FN/TP and metrics
    per_class_<SUBSET>.csv               class-wise precision / recall / F1
    training_time.csv                    epochs actually run and seconds per epoch

A configuration that has not been run is reported as `not run`; no value is ever filled in
from the manuscript or from any other source.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data_splits import SUBSETS
from .evaluate import load_run
from .metrics import METRIC_NAMES, aggregate_seeds, format_mean_std
from .models import all_configurations, config_name, display_name
from .train import run_directory

NOT_RUN = "not run"


def collect_runs(config: dict, subset: str, backbone: str, attention: str,
                 seeds=None, tag: str = "") -> list[dict]:
    """Metrics of every seed of one configuration that has actually been executed."""
    seeds = list(seeds or config["train"]["seeds"])
    runs = []
    for seed in seeds:
        run_dir = run_directory(config["paths"]["results_dir"], subset, backbone, attention,
                                seed, tag)
        metrics = load_run(run_dir)
        if metrics is not None:
            metrics.setdefault("seed", seed)
            runs.append(metrics)
    return runs


def load_predictions(config: dict, subset: str, backbone: str, attention: str, seed: int,
                     tag: str = "") -> pd.DataFrame | None:
    path = run_directory(config["paths"]["results_dir"], subset, backbone, attention, seed,
                         tag) / "predictions.csv"
    return pd.read_csv(path) if path.is_file() else None


def load_history(config: dict, subset: str, backbone: str, attention: str, seed: int,
                 tag: str = "") -> pd.DataFrame | None:
    path = run_directory(config["paths"]["results_dir"], subset, backbone, attention, seed,
                         tag) / "history.csv"
    return pd.read_csv(path) if path.is_file() else None


def selected_configuration(config: dict, subset: str) -> tuple[str, str]:
    """The backbone/attention pair reported for a subset (fixed before the runs)."""
    entry = config.get("subset_model", {}).get(subset, {})
    return entry.get("backbone", "inceptionv3"), entry.get("attention", "se")


def table2(config: dict) -> pd.DataFrame:
    """Manuscript Table II: the selected configuration of each subset, five-seed mean +/- SD."""
    rows = []
    for subset in config.get("subsets", SUBSETS):
        backbone, attention = selected_configuration(config, subset)
        runs = collect_runs(config, subset, backbone, attention)
        mapping = config.get("subset_mapping", {}).get(subset, "")
        row = {
            "dataset": f"ENNAVIA-{subset}",
            "mapping/model": f"{mapping} / {display_name(backbone, attention)}",
            "n_test": NOT_RUN,
            "majority": NOT_RUN,
            "n_runs": len(runs),
        }
        if runs:
            summary = aggregate_seeds(runs)
            first = runs[0]
            row["n_test"] = f"{int(first.get('n', 0))} " \
                            f"({int(first.get('n_positive', 0))}/{int(first.get('n_negative', 0))})"
            row["majority"] = f"{float(first.get('majority_accuracy', 0.0)):.1f}"
            for metric in METRIC_NAMES:
                row[metric] = format_mean_std(summary, metric)
        else:
            for metric in METRIC_NAMES:
                row[metric] = NOT_RUN
        rows.append(row)
    return pd.DataFrame(rows)


def table6(config: dict) -> pd.DataFrame:
    """Manuscript Table VI: accuracy and MCC of all nine configurations on every subset."""
    subsets = list(config.get("subsets", SUBSETS))
    rows = []
    for backbone, attention in all_configurations(config):
        row = {"configuration": display_name(backbone, attention),
               "key": config_name(backbone, attention)}
        for subset in subsets:
            runs = collect_runs(config, subset, backbone, attention)
            selected = (backbone, attention) == selected_configuration(config, subset)
            marker = "\u2020" if selected else ""
            if runs:
                summary = aggregate_seeds(runs)
                row[f"{subset}_acc"] = format_mean_std(summary, "accuracy") + marker
                row[f"{subset}_mcc"] = format_mean_std(summary, "mcc") + marker
                row[f"{subset}_n_runs"] = len(runs)
            else:
                row[f"{subset}_acc"] = NOT_RUN
                row[f"{subset}_mcc"] = NOT_RUN
                row[f"{subset}_n_runs"] = 0
        rows.append(row)
    return pd.DataFrame(rows)


def per_seed_table(config: dict, subset: str, backbone: str | None = None,
                   attention: str | None = None) -> pd.DataFrame:
    """Per-seed confusion counts and metrics of one configuration (Supplementary S6-S9)."""
    if backbone is None or attention is None:
        backbone, attention = selected_configuration(config, subset)
    rows = []
    for run in collect_runs(config, subset, backbone, attention):
        row = {
            "dataset": f"ENNAVIA-{subset}",
            "configuration": display_name(backbone, attention),
            "seed": int(run.get("seed", 0)),
            "tn": int(run.get("tn", 0)), "fp": int(run.get("fp", 0)),
            "fn": int(run.get("fn", 0)), "tp": int(run.get("tp", 0)),
            "correct": int(run.get("correct", 0)), "n": int(run.get("n", 0)),
            "epochs_run": run.get("epochs_run", ""),
            "best_epoch": run.get("best_epoch", ""),
        }
        for metric in METRIC_NAMES:
            row[metric] = round(float(run.get(metric, 0.0)), 2)
        rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.sort_values("seed").reset_index(drop=True) if len(frame) else frame


def per_class_table(config: dict) -> pd.DataFrame:
    """Class-wise precision / recall / F1, mean +/- SD over the seeds (Section IV-B)."""
    rows = []
    for subset in config.get("subsets", SUBSETS):
        backbone, attention = selected_configuration(config, subset)
        runs = collect_runs(config, subset, backbone, attention)
        if not runs:
            continue
        summary = aggregate_seeds(
            runs,
            metrics=("precision_1", "recall_1", "f1_1", "precision_0", "recall_0", "f1_0"),
        )
        for label in (1, 0):
            rows.append({
                "dataset": f"ENNAVIA-{subset}",
                "configuration": display_name(backbone, attention),
                "label": label,
                "precision": format_mean_std(summary, f"precision_{label}"),
                "recall": format_mean_std(summary, f"recall_{label}"),
                "f1": format_mean_std(summary, f"f1_{label}"),
                "n_runs": len(runs),
            })
    return pd.DataFrame(rows)


def timing_table(config: dict) -> pd.DataFrame:
    """Measured epochs and training time of the selected models (manuscript Table V)."""
    rows = []
    for subset in config.get("subsets", SUBSETS):
        backbone, attention = selected_configuration(config, subset)
        runs = collect_runs(config, subset, backbone, attention)
        if not runs:
            continue
        epochs = [float(run.get("epochs_run", 0)) for run in runs]
        seconds = [float(run.get("seconds_per_epoch", 0.0)) for run in runs]
        totals = [float(run.get("seconds_total", 0.0)) for run in runs]
        rows.append({
            "dataset": f"ENNAVIA-{subset}",
            "model": display_name(backbone, attention),
            "epochs_mean": round(sum(epochs) / len(epochs), 1),
            "epochs_range": f"{int(min(epochs))}-{int(max(epochs))}",
            "seconds_per_epoch": round(sum(seconds) / len(seconds), 2),
            "minutes_per_run": round(sum(totals) / len(totals) / 60.0, 2),
            "device": runs[0].get("device", ""),
            "n_runs": len(runs),
        })
    return pd.DataFrame(rows)


def attention_effect_table(config: dict) -> pd.DataFrame:
    """Change in accuracy and MCC from adding SE or CBAM to the same backbone.

    Reproduces the comparison counted in Section VI (24 comparisons: three backbones, two
    modules, four subsets).
    """
    rows = []
    ablation = config.get("ablation", {})
    backbones = list(ablation.get("backbones", ("cnn", "resnet50", "inceptionv3")))
    for subset in config.get("subsets", SUBSETS):
        for backbone in backbones:
            base_runs = collect_runs(config, subset, backbone, "none")
            if not base_runs:
                continue
            base = aggregate_seeds(base_runs)
            for attention in ("se", "cbam"):
                runs = collect_runs(config, subset, backbone, attention)
                if not runs:
                    continue
                summary = aggregate_seeds(runs)
                rows.append({
                    "dataset": f"ENNAVIA-{subset}",
                    "backbone": display_name(backbone, "none"),
                    "attention": attention.upper(),
                    "accuracy_delta": round(summary["accuracy_mean"] - base["accuracy_mean"], 2),
                    "mcc_delta": round(summary["mcc_mean"] - base["mcc_mean"], 2),
                    "pooled_sd": round(
                        ((summary["accuracy_std"] ** 2 + base["accuracy_std"] ** 2) / 2.0) ** 0.5, 2
                    ),
                })
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["larger_than_pooled_sd"] = frame["accuracy_delta"].abs() > frame["pooled_sd"]
    return frame


def to_latex(frame: pd.DataFrame, caption: str = "", label: str = "") -> str:
    """A booktabs LaTeX table, ready to paste into the manuscript."""
    if frame is None or not len(frame):
        return f"% {caption or 'table'}: no runs available\n"
    body = frame.to_latex(index=False, escape=True, column_format="l" * len(frame.columns))
    if not caption and not label:
        return body
    return (
        "\\begin{table}[t]\n\\centering\n"
        + (f"\\caption{{{caption}}}\n" if caption else "")
        + (f"\\label{{{label}}}\n" if label else "")
        + body
        + "\\end{table}\n"
    )


def write_tables(config: dict, out_dir: str | Path | None = None) -> dict:
    """Write every table as CSV and LaTeX. Returns {name: path}."""
    out_dir = Path(out_dir or Path(config["paths"]["results_dir"]) / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    products = [
        ("table2_selected_configurations", table2(config),
         "Five-seed results of the selected spectrogram configuration for each ENNAVIA subset.",
         "tab:selected"),
        ("table6_backbone_attention", table6(config),
         "Backbone and attention ablation: test accuracy and MCC over five seeds.",
         "tab:ablation"),
        ("per_class", per_class_table(config),
         "Class-wise precision, recall and F1 of the selected configurations.", "tab:perclass"),
        ("training_time", timing_table(config),
         "Measured training time of the selected models.", "tab:time"),
        ("attention_effect", attention_effect_table(config),
         "Change in accuracy and MCC from adding SE or CBAM to the same backbone.",
         "tab:attention"),
    ]
    for subset in config.get("subsets", SUBSETS):
        products.append((
            f"per_seed_ENNAVIA-{subset}", per_seed_table(config, subset),
            f"ENNAVIA-{subset}: individual-seed confusion counts and metrics.",
            f"tab:seeds{subset}",
        ))

    for name, frame, caption, label in products:
        csv_path = out_dir / f"{name}.csv"
        if frame is not None and len(frame):
            frame.to_csv(csv_path, index=False)
        else:
            pd.DataFrame().to_csv(csv_path, index=False)
        (out_dir / f"{name}.tex").write_text(to_latex(frame, caption, label), encoding="utf-8")
        written[name] = csv_path

    return written
