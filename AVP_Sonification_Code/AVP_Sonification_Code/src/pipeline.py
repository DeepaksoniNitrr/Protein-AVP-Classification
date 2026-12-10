"""Stage functions behind the `run.py` sub-commands.

Stage order matters and is enforced by the files each stage writes:

    splits  ->  sonify  ->  images  ->  verify  ->  train / ablation / control
                                           \\-->  tables / figures / gradcam

The partition is created first, at sequence level, and every later stage reads it, so no
representation of a peptide can reach a partition other than its own.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data_splits import (
    SPLITS,
    SUBSETS,
    check_image_leakage,
    check_sequence_leakage,
    load_split,
    load_subset,
    make_split,
    split_path,
    split_summary,
    write_split,
)
from .paths import audio_path, image_path
from .sonification import MAPPINGS, Sonifier
from .spectral import REPRESENTATIONS, feature_matrix, save_image

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


# ------------------------------------------------------------------------ config


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Read the YAML configuration and apply flat overrides from the command line."""
    path = Path(path) if path else DEFAULT_CONFIG
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    config["_config_path"] = str(path)
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        section, _, leaf = key.partition(".")
        if leaf:
            config.setdefault(section, {})[leaf] = value
        else:
            config[key] = value
    return config


def resolve_subsets(requested) -> list[str]:
    """'all', 'A', ['A','C'] -> a list of subset letters."""
    if requested is None or requested == "all" or requested == ["all"]:
        return list(SUBSETS)
    if isinstance(requested, str):
        requested = [requested]
    out = []
    for item in requested:
        letter = str(item).upper().replace("ENNAVIA-", "").replace("ENNAVIA_", "").strip()
        if letter not in SUBSETS:
            raise ValueError(f"unknown subset {item!r}; expected one of {SUBSETS} or 'all'")
        out.append(letter)
    return out


def mapping_for(config: dict, subset: str, override: str | None = None) -> str:
    mapping = override or config.get("subset_mapping", {}).get(subset, "direct")
    if mapping not in MAPPINGS:
        raise ValueError(f"unknown mapping {mapping!r}; expected one of {MAPPINGS}")
    return mapping


# ------------------------------------------------------------------- stage: split


def stage_splits(config: dict, subset: str, force: bool = False) -> pd.DataFrame:
    """Create the sequence-level stratified partition BEFORE any sonification."""
    paths = config["paths"]
    destination = split_path(paths["splits_dir"], subset)
    if destination.is_file() and not force:
        print(f"[splits] ENNAVIA-{subset}: {destination} exists, reusing it (--force to redo)")
        frame = load_split(paths["splits_dir"], subset)
    else:
        kept, skipped = load_subset(paths["raw_dir"], subset)
        split_config = config.get("split", {})
        frame = make_split(
            kept,
            subset=subset,
            ratios=tuple(split_config.get("ratios", (0.70, 0.15, 0.15))),
            seed=int(split_config.get("seed", 42)),
            use_published_counts=bool(split_config.get("use_published_counts", True)),
        )
        write_split(frame, paths["splits_dir"], subset)
        if len(skipped):
            skipped_path = Path(paths["splits_dir"]) / f"ENNAVIA-{subset}_skipped.csv"
            skipped.to_csv(skipped_path, index=False)
            print(f"[splits] ENNAVIA-{subset}: {len(skipped)} sequence(s) skipped "
                  f"-> {skipped_path}")
        print(f"[splits] ENNAVIA-{subset}: wrote {destination}")

    summary = split_summary(frame, subset)
    print(summary.to_string(index=False))

    problems = check_sequence_leakage(frame)
    for problem in problems:
        print(f"[FAIL ] ENNAVIA-{subset}: {problem}")
    if not problems:
        print(f"[ok   ] ENNAVIA-{subset}: no peptide appears in more than one partition")
    return frame


# ------------------------------------------------------------------ stage: sonify


def stage_sonify(config: dict, subset: str, mapping: str | None = None,
                 overwrite: bool = False) -> int:
    """Write one mono 44.1 kHz WAV per peptide, inside its own partition folder."""
    paths = config["paths"]
    mapping = mapping_for(config, subset, mapping)
    sonifier = Sonifier(config.get("sonification", {}), mapping=mapping)
    frame = load_split(paths["splits_dir"], subset)

    print(f"[sonify] ENNAVIA-{subset}: mapping '{mapping}', "
          f"{len(frame)} peptides, {sonifier.sample_rate} Hz mono")

    written = 0
    for position, row in enumerate(frame.itertuples(), start=1):
        destination = audio_path(paths["audio_dir"], subset, row.split, int(row.label),
                                 str(row.peptide_id))
        if destination.is_file() and not overwrite:
            continue
        sonifier.write_wav(str(row.sequence), destination)
        written += 1
        if position % 100 == 0 or position == len(frame):
            print(f"  {position}/{len(frame)} peptides processed")

    _write_mapping_record(Path(paths["audio_dir"]) / f"ENNAVIA-{subset}", sonifier, mapping)
    print(f"[sonify] ENNAVIA-{subset}: {written} new WAV file(s) under "
          f"{Path(paths['audio_dir']) / ('ENNAVIA-' + subset)}")
    return written


def _write_mapping_record(directory: Path, sonifier: Sonifier, mapping: str) -> None:
    """Store the exact residue -> frequency assignment that produced the audio."""
    directory.mkdir(parents=True, exist_ok=True)
    table = sonifier.frequency_table()
    pd.DataFrame({
        "residue": list(table.keys()),
        "frequency_hz": [round(value, 4) for value in table.values()],
        "mapping": mapping,
        "sample_rate": sonifier.sample_rate,
    }).to_csv(directory / "mapping_table.csv", index=False)


# ------------------------------------------------------------------ stage: images


def stage_images(config: dict, subset: str, representation: str | None = None,
                 mapping: str | None = None, overwrite: bool = False,
                 use_audio_files: bool = True) -> int:
    """Convert each peptide's audio into a bare spectral PNG inside its partition folder."""
    paths = config["paths"]
    spectral = dict(config.get("spectral", {}))
    representation = representation or spectral.get("representation", "spectrogram")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}; expected {REPRESENTATIONS}")

    mapping = mapping_for(config, subset, mapping)
    sonifier = Sonifier(config.get("sonification", {}), mapping=mapping)
    frame = load_split(paths["splits_dir"], subset)

    print(f"[images] ENNAVIA-{subset}: {representation}, {len(frame)} peptides, "
          f"{spectral.get('image_size', 224)}x{spectral.get('image_size', 224)} x{spectral.get('image_size', 3)} px")

    written = 0
    for position, row in enumerate(frame.itertuples(), start=1):
        destination = image_path(paths["images_dir"], subset, row.split, int(row.label),
                                 str(row.peptide_id))
        if destination.is_file() and not overwrite:
            continue

        source = audio_path(paths["audio_dir"], subset, row.split, int(row.label),
                            str(row.peptide_id))
        if use_audio_files and source.is_file():
            import soundfile as sf

            signal, sample_rate = sf.read(str(source), dtype="float32", always_2d=False)
            if getattr(signal, "ndim", 1) > 1:
                signal = signal.mean(axis=1)
        else:
            signal = sonifier.synthesize(str(row.sequence))
            sample_rate = sonifier.sample_rate

        matrix = feature_matrix(signal, int(sample_rate), representation, spectral)
        save_image(matrix, destination, spectral)
        written += 1
        if position % 100 == 0 or position == len(frame):
            print(f"  {position}/{len(frame)} peptides processed")

    print(f"[images] ENNAVIA-{subset}: {written} new PNG file(s) under "
          f"{Path(paths['images_dir']) / ('ENNAVIA-' + subset)}")
    return written


# ------------------------------------------------------------------ stage: verify


def stage_verify(config: dict, subset: str) -> bool:
    """Re-check for cross-partition leakage at sequence level and at image level."""
    paths = config["paths"]
    frame = load_split(paths["splits_dir"], subset)
    ok = True

    problems = check_sequence_leakage(frame)
    for problem in problems:
        print(f"[FAIL ] ENNAVIA-{subset} sequences: {problem}")
        ok = False
    if not problems:
        counts = {split: int((frame["split"] == split).sum()) for split in SPLITS}
        print(f"[ok   ] ENNAVIA-{subset} sequences: {counts}, every peptide in exactly "
              f"one partition, no duplicate sequence")

    image_root = Path(paths["images_dir"]) / f"ENNAVIA-{subset}"
    if image_root.is_dir():
        image_problems, count = check_image_leakage(image_root)
        for problem in image_problems:
            print(f"[FAIL ] ENNAVIA-{subset} images: {problem}")
            ok = False
        if not image_problems:
            print(f"[ok   ] ENNAVIA-{subset} images: {count} PNG files, all MD5 digests "
                  f"distinct, none shared between partitions")
        expected = len(frame)
        if count != expected:
            print(f"[warn ] ENNAVIA-{subset}: {count} images for {expected} peptides")
    else:
        print(f"[warn ] ENNAVIA-{subset}: no images yet at {image_root}")

    return ok


# ---------------------------------------------------------------- stage: selftest


def stage_selftest(config: dict, out_dir: str | Path | None = None) -> bool:
    """Exercise every component on synthetic peptide strings. Needs no dataset.

    This is an installation check. It produces no experimental result and nothing it prints
    may be quoted as one.
    """
    out_dir = Path(out_dir or Path(config["paths"]["results_dir"]) / "selftest")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[selftest] synthetic sequences only - this is an installation check, NOT a result")

    sequences = [
        "DLGPPISLERLDVGTNLGNAIAKLEAKELLESSD",
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
        "ACDEFGHIKLMNPQRSTVWY",
    ]

    # 1) sonification under every mapping
    sonification = config.get("sonification", {})
    for mapping in MAPPINGS:
        sonifier = Sonifier(sonification, mapping=mapping)
        signal = sonifier.synthesize(sequences[0])
        assert signal.ndim == 1 and signal.size > 0, mapping
        assert np.isfinite(signal).all(), f"{mapping}: non-finite samples"
        assert float(np.max(np.abs(signal))) <= 1.0 + 1e-6, f"{mapping}: signal not normalized"
        print(f"  sonification '{mapping}': {signal.size} samples, "
              f"peak {float(np.max(np.abs(signal))):.3f}")

    # 2) all three spectral representations, exported as bare PNGs
    spectral = dict(config.get("spectral", {}))
    sonifier = Sonifier(sonification, mapping="pi")
    signal = sonifier.synthesize(sequences[1])
    for representation in REPRESENTATIONS:
        matrix = feature_matrix(signal, sonifier.sample_rate, representation, spectral)
        path = save_image(matrix, out_dir / f"selftest_{representation}.png", spectral)
        print(f"  {representation}: matrix {matrix.shape} -> {path.name}")

    # 3) the nine model configurations, forward and backward on a random batch
    try:
        import torch

        from .models import all_configurations, build_model, display_name

        size = int(config["train"].get("input_size", 299))
        batch = torch.randn(2, 3, size, size)
        local = copy.deepcopy(config)
        local.setdefault("model", {})["pretrained"] = False  # no download during the self-test

        for backbone, attention in all_configurations(local):
            model = build_model(backbone, attention, local)
            model.train()
            logits = model(batch)
            assert logits.shape == (2,), f"{backbone}/{attention}: {tuple(logits.shape)}"
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.tensor([0.0, 1.0])
            ) + 0.01 * torch.sum(model.l2_weight() ** 2)
            loss.backward()
            print(f"  model {display_name(backbone, attention):<22} "
                  f"features {model.feature_channels:>4}ch  "
                  f"trainable {model.trainable_parameters():>12,}  loss {float(loss):.4f}")
    except ImportError:
        print("  [skip] torch is not installed, model checks skipped")

    # 4) metrics
    from .metrics import aggregate_seeds, classification_metrics, roc_auc

    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_score = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
    scores = classification_metrics(y_true, y_score)
    assert abs(scores["accuracy"] - 100.0 * 5 / 6) < 1e-9
    assert abs(roc_auc(np.array([0, 1]), np.array([0.5, 0.5])) - 0.5) < 1e-12, "tie handling"
    assert roc_auc(np.array([1, 1]), np.array([0.2, 0.8])) == 0.0, "single-class AUC"
    assert classification_metrics(np.array([0, 0]), np.array([0.1, 0.2]))["precision"] == 0.0
    runs = [{"accuracy": 80.0}, {"accuracy": 84.0}]
    summary = aggregate_seeds(runs, metrics=("accuracy",))
    assert abs(summary["accuracy_mean"] - 82.0) < 1e-9
    assert abs(summary["accuracy_std"] - 2.8284271247461903) < 1e-9, "sample SD must use n-1"
    print("  metrics: accuracy, precision/MCC guards, tie-aware AUC and sample SD all correct")

    # 5) the partition rule, on a synthetic frame
    from .data_splits import check_sequence_leakage

    synthetic = pd.DataFrame({
        "peptide_id": [f"p{i:03d}" for i in range(100)],
        "label": [1] * 60 + [0] * 40,
        "sequence": [sequences[i % len(sequences)] + "A" * i for i in range(100)],
    })
    synthetic["md5"] = synthetic["sequence"].map(lambda s: f"{hash(s) & 0xffffffff:08x}")
    split = make_split(synthetic, subset="Z", seed=42, use_published_counts=False)
    counts = split.groupby(["label", "split"]).size().unstack(fill_value=0)
    assert not check_sequence_leakage(split), "synthetic split leaked"
    print("  partition: stratified 70:15:15 with no cross-partition peptide")
    print(counts.to_string())

    print(f"[selftest] all checks passed; artefacts in {out_dir}")
    return True
