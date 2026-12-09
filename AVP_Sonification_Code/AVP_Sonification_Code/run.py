#!/usr/bin/env python
"""Single entry point for every stage of the pipeline.

    python run.py selftest                         installation check, no dataset needed
    python run.py splits   --subset all            sequence-level 70:15:15 partition
    python run.py sonify   --subset all            peptide -> WAV
    python run.py images   --subset all            WAV -> bare spectral PNG
    python run.py verify   --subset all            cross-partition leakage checks
    python run.py train    --subset A --model inceptionv3 --attention se
    python run.py ablation --subset all            9 configurations x 5 seeds
    python run.py control  --subset B              random-mapping control
    python run.py tables                           CSV + LaTeX tables from the saved runs
    python run.py figures  --subset all            ROC, confusion matrices, loss curves
    python run.py gradcam  --subset B --seed 3407  Grad-CAM on the median-probability peptides

Run `python run.py <command> --help` for the options of one stage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import (  # noqa: E402
    load_config,
    mapping_for,
    resolve_subsets,
    stage_images,
    stage_selftest,
    stage_sonify,
    stage_splits,
    stage_verify,
)
from src.sonification import MAPPINGS  # noqa: E402
from src.spectral import REPRESENTATIONS  # noqa: E402

# Mirrors src.models.BACKBONES / ATTENTIONS, repeated here so that the audio and image
# stages work in an environment without torch installed (`src.models` imports torch).
BACKBONES = ("cnn", "resnet50", "inceptionv3")
ATTENTIONS = ("none", "se", "cbam")


# ----------------------------------------------------------------------- helpers

# command-line option -> dotted key in the configuration dictionary
OVERRIDE_KEYS = {
    "raw_dir": "paths.raw_dir",
    "splits_dir": "paths.splits_dir",
    "audio_dir": "paths.audio_dir",
    "images_dir": "paths.images_dir",
    "results_dir": "paths.results_dir",
    "device": "train.device",
    "batch_size": "train.batch_size",
    "max_epochs": "train.max_epochs",
    "learning_rate": "train.learning_rate",
    "early_stopping_patience": "train.early_stopping_patience",
    "num_workers": "train.num_workers",
    "representation": "spectral.representation",
    "image_size": "spectral.image_size",
}


def add_common(parser: argparse.ArgumentParser, with_subset: bool = True) -> None:
    parser.add_argument("--config", default=None,
                        help="path to a YAML config (default: configs/default.yaml)")
    if with_subset:
        parser.add_argument("--subset", nargs="+", default=["all"],
                            help="A B C D or all (default: all)")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument("--audio-dir", default=None)
    parser.add_argument("--images-dir", default=None)
    parser.add_argument("--results-dir", default=None)


def add_train_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="override the five seeds")
    parser.add_argument("--device", default=None, help="auto | cuda | cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, dest="learning_rate")
    parser.add_argument("--patience", type=int, default=None, dest="early_stopping_patience")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--tag", default="", help="suffix for the run directory")
    parser.add_argument("--rerun", action="store_true",
                        help="retrain runs that already have metrics.json")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="do not write best.pt (saves disk space)")
    parser.add_argument("--quiet", action="store_true")


def config_from(args: argparse.Namespace) -> dict:
    """Build the configuration, applying only the options that were actually given."""
    values = vars(args)
    overrides = {
        dotted: values[name]
        for name, dotted in OVERRIDE_KEYS.items()
        if values.get(name) is not None
    }
    return load_config(values.get("config"), overrides)


# ---------------------------------------------------------------------- commands


def cmd_splits(args) -> int:
    config = config_from(args)
    for subset in resolve_subsets(args.subset):
        stage_splits(config, subset, force=args.force)
    return 0


def cmd_sonify(args) -> int:
    config = config_from(args)
    for subset in resolve_subsets(args.subset):
        stage_sonify(config, subset, mapping=args.mapping, overwrite=args.overwrite)
    return 0


def cmd_images(args) -> int:
    config = config_from(args)
    for subset in resolve_subsets(args.subset):
        stage_images(config, subset, representation=args.representation, mapping=args.mapping,
                     overwrite=args.overwrite, use_audio_files=not args.from_sequence)
    return 0


def cmd_verify(args) -> int:
    config = config_from(args)
    ok = True
    for subset in resolve_subsets(args.subset):
        ok = stage_verify(config, subset) and ok
    return 0 if ok else 1


def cmd_train(args) -> int:
    from src.tables import selected_configuration
    from src.train import train_seeds

    config = config_from(args)
    for subset in resolve_subsets(args.subset):
        backbone = args.model or selected_configuration(config, subset)[0]
        attention = args.attention or selected_configuration(config, subset)[1]
        train_seeds(
            config, subset, backbone, attention,
            seeds=args.seeds, skip_existing=not args.rerun, tag=args.tag,
            save_checkpoint=not args.no_checkpoint, verbose=not args.quiet,
        )
    return 0


def cmd_ablation(args) -> int:
    from src.models import all_configurations, display_name
    from src.train import train_seeds

    config = config_from(args)
    subsets = resolve_subsets(args.subset)
    configurations = all_configurations(config)
    seeds = list(args.seeds or config["train"]["seeds"])
    total = len(subsets) * len(configurations) * len(seeds)
    print(f"[ablation] {len(subsets)} subset(s) x {len(configurations)} configuration(s) "
          f"x {len(seeds)} seed(s) = {total} runs")

    for subset in subsets:
        for backbone, attention in configurations:
            print(f"\n=== ENNAVIA-{subset} | {display_name(backbone, attention)} ===")
            train_seeds(
                config, subset, backbone, attention,
                seeds=seeds, skip_existing=not args.rerun, tag=args.tag,
                save_checkpoint=not args.no_checkpoint, verbose=not args.quiet,
            )
    return 0


def cmd_control(args) -> int:
    from src.control import run_control

    config = config_from(args)
    subsets = resolve_subsets(args.subset) if args.subset != ["all"] else [
        config.get("control", {}).get("subset", "B")
    ]
    for subset in subsets:
        run_control(config, subset=subset, seeds=args.seeds,
                    save_checkpoint=not args.no_checkpoint, verbose=not args.quiet)
    return 0


def cmd_tables(args) -> int:
    from src.tables import write_tables

    config = config_from(args)
    written = write_tables(config, out_dir=args.out_dir)
    for name, path in written.items():
        print(f"[tables] {name:<34} -> {path}")
    return 0


def cmd_figures(args) -> int:
    from src.figures import confusion_figure, loss_figure, median_accuracy_seed, roc_figure
    from src.models import display_name
    from src.tables import (
        collect_runs,
        load_history,
        load_predictions,
        selected_configuration,
    )

    config = config_from(args)
    out_dir = Path(args.out_dir or Path(config["paths"]["results_dir"]) / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    for subset in resolve_subsets(args.subset):
        backbone = args.model or selected_configuration(config, subset)[0]
        attention = args.attention or selected_configuration(config, subset)[1]
        runs = collect_runs(config, subset, backbone, attention)
        if not runs:
            print(f"[figures] ENNAVIA-{subset}: no runs found for "
                  f"{display_name(backbone, attention)}, skipping")
            continue

        label = f"ENNAVIA-{subset} ({display_name(backbone, attention)})"

        roc_runs = []
        for run in runs:
            predictions = load_predictions(config, subset, backbone, attention,
                                           int(run["seed"]), args.tag)
            if predictions is not None:
                roc_runs.append({"seed": int(run["seed"]),
                                 "y_true": predictions["y_true"].to_numpy(),
                                 "y_score": predictions["y_score"].to_numpy()})
        if roc_runs:
            path = roc_figure(roc_runs, out_dir / f"roc_ENNAVIA-{subset}.png", title=label)
            print(f"[figures] {path}")

        seed = median_accuracy_seed(runs)
        predictions = load_predictions(config, subset, backbone, attention, seed, args.tag)
        if predictions is not None:
            path = confusion_figure(
                predictions["y_true"].to_numpy(), predictions["y_score"].to_numpy(),
                out_dir / f"confusion_ENNAVIA-{subset}.png", subset=subset, seed=seed,
                threshold=float(config["train"].get("threshold", 0.5)),
            )
            print(f"[figures] {path}  (median-accuracy seed {seed})")

        history = load_history(config, subset, backbone, attention, seed, args.tag)
        if history is not None and len(history):
            best = next((int(r["best_epoch"]) for r in runs if int(r["seed"]) == seed), None)
            path = loss_figure(history, out_dir / f"loss_ENNAVIA-{subset}.png",
                               title=f"{label}, seed {seed}", best_epoch=best)
            print(f"[figures] {path}")

    return 0


def cmd_gradcam(args) -> int:
    import torch

    from src.datasets import SpectrogramDataset
    from src.data_splits import load_split
    from src.gradcam import denormalize, gradcam_map, overlay_figure, select_examples
    from src.models import build_model, display_name
    from src.tables import load_predictions, selected_configuration
    from src.train import run_directory

    config = config_from(args)
    out_dir = Path(args.out_dir or Path(config["paths"]["results_dir"]) / "figures")

    for subset in resolve_subsets(args.subset):
        backbone = args.model or selected_configuration(config, subset)[0]
        attention = args.attention or selected_configuration(config, subset)[1]
        seed = int(args.seed) if args.seed is not None else int(config["train"]["seeds"][0])

        run_dir = run_directory(config["paths"]["results_dir"], subset, backbone, attention,
                                seed, args.tag)
        checkpoint_path = run_dir / "best.pt"
        predictions = load_predictions(config, subset, backbone, attention, seed, args.tag)
        if not checkpoint_path.is_file() or predictions is None:
            print(f"[gradcam] ENNAVIA-{subset}: need {checkpoint_path} and predictions.csv; "
                  f"train that run first (without --no-checkpoint)")
            continue

        model = build_model(backbone, attention, config)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        manifest = load_split(config["paths"]["splits_dir"], subset)
        test_frame = manifest[manifest["split"] == "test"].reset_index(drop=True)
        dataset = SpectrogramDataset(
            frame=test_frame, images_dir=config["paths"]["images_dir"], subset=subset,
            split="test", input_size=int(config["train"].get("input_size", 299)),
            augment=False, augmentation=config.get("augmentation", {}),
        )
        index_of = {str(pid): i for i, pid in enumerate(dataset.frame["peptide_id"])}

        chosen = select_examples(predictions, float(config["train"].get("threshold", 0.5)))
        items = []
        for group, peptide_id in chosen.items():
            if peptide_id not in index_of:
                continue
            tensor, _, _ = dataset[index_of[peptide_id]]
            cam, probability = gradcam_map(model, tensor.unsqueeze(0),
                                           float(config["train"].get("threshold", 0.5)))
            items.append({
                "group": group,
                "label": peptide_id,
                "image": denormalize(tensor, dataset.mean.ravel(), dataset.std.ravel()),
                "cam": cam,
                "probability": probability,
            })

        if not items:
            print(f"[gradcam] ENNAVIA-{subset}: no outcome group had a test peptide")
            continue

        path = overlay_figure(
            items, out_dir / f"gradcam_ENNAVIA-{subset}_seed{seed}.png",
            title=f"Grad-CAM, ENNAVIA-{subset}, {display_name(backbone, attention)}, "
                  f"seed {seed} (median-probability peptide per outcome group)",
        )
        print(f"[gradcam] {path}")
    return 0


def cmd_selftest(args) -> int:
    config = config_from(args)
    return 0 if stage_selftest(config, out_dir=args.out_dir) else 1


def cmd_mapping(args) -> int:
    """Print the residue -> frequency table of a mapping (documentation helper)."""
    from src.amino_acids import ALPHABET, HYDROPHOBICITY, ISOELECTRIC_POINT, MOLECULAR_MASS
    from src.sonification import Sonifier

    config = config_from(args)
    mapping = args.mapping or mapping_for(config, resolve_subsets(args.subset)[0])
    sonifier = Sonifier(config.get("sonification", {}), mapping=mapping)

    print(f"mapping: {mapping}   sample rate: {sonifier.sample_rate} Hz")
    print(f"{'AA':<4}{'freq (Hz)':>12}{'amp':>8}{'dur (s)':>10}"
          f"{'hydropathy':>12}{'mass':>10}{'pI':>8}")
    for residue in ALPHABET:
        tone = sonifier.residue_tone(residue)
        print(f"{residue:<4}{tone.frequency:>12.2f}{tone.amplitude:>8.2f}{tone.duration:>10.3f}"
              f"{HYDROPHOBICITY[residue]:>12.1f}{MOLECULAR_MASS[residue]:>10.2f}"
              f"{ISOELECTRIC_POINT[residue]:>8.2f}")
    return 0


# -------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("splits", help="create the sequence-level 70:15:15 partition")
    add_common(p)
    p.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    p.set_defaults(func=cmd_splits)

    p = sub.add_parser("sonify", help="peptide sequences -> mono 44.1 kHz WAV")
    add_common(p)
    p.add_argument("--mapping", choices=MAPPINGS, default=None,
                   help="override the per-subset mapping")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_sonify)

    p = sub.add_parser("images", help="audio -> bare spectral PNG")
    add_common(p)
    p.add_argument("--representation", choices=REPRESENTATIONS, default=None)
    p.add_argument("--mapping", choices=MAPPINGS, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--from-sequence", action="store_true",
                   help="synthesize in memory instead of reading the WAV files")
    p.set_defaults(func=cmd_images)

    p = sub.add_parser("verify", help="cross-partition leakage checks")
    add_common(p)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("train", help="train one configuration over the five seeds")
    add_common(p)
    add_train_options(p)
    p.add_argument("--model", "--backbone", dest="model", choices=BACKBONES, default=None)
    p.add_argument("--attention", choices=ATTENTIONS, default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("ablation", help="all nine configurations over the five seeds")
    add_common(p)
    add_train_options(p)
    p.set_defaults(func=cmd_ablation)

    p = sub.add_parser("control", help="random amino-acid-to-frequency mapping control")
    add_common(p)
    add_train_options(p)
    p.set_defaults(func=cmd_control)

    p = sub.add_parser("tables", help="write the CSV and LaTeX tables")
    add_common(p, with_subset=False)
    p.add_argument("--out-dir", default=None)
    p.set_defaults(func=cmd_tables)

    p = sub.add_parser("figures", help="ROC, confusion matrices and loss curves")
    add_common(p)
    p.add_argument("--model", "--backbone", dest="model", choices=BACKBONES, default=None)
    p.add_argument("--attention", choices=ATTENTIONS, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default=None)
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("gradcam", help="Grad-CAM on the attention-refined feature map")
    add_common(p)
    p.add_argument("--model", "--backbone", dest="model", choices=BACKBONES, default=None)
    p.add_argument("--attention", choices=ATTENTIONS, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default=None)
    p.set_defaults(func=cmd_gradcam)

    p = sub.add_parser("mapping", help="print a mapping's residue -> frequency table")
    add_common(p)
    p.add_argument("--mapping", choices=MAPPINGS, default=None)
    p.set_defaults(func=cmd_mapping)

    p = sub.add_parser("selftest", help="installation check; needs no dataset")
    add_common(p, with_subset=False)
    p.add_argument("--out-dir", default=None)
    p.set_defaults(func=cmd_selftest)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
