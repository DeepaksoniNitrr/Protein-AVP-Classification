"""Sequence-level data partitioning, performed BEFORE any sonification.

The manuscript requires the stratified 70:15:15 train/validation/test split to be created at
the original peptide-sequence level, before sonification, audio generation, spectrogram or
MFCC generation and before any image-domain augmentation, so that every representation derived
from a peptide stays inside that peptide's partition. This module is the only place a split is
ever created; every later stage reads the manifest it writes.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .amino_acids import clean_sequence, is_canonical, non_canonical_residues

SPLITS = ("train", "val", "test")

SUBSETS = ("A", "B", "C", "D")

# Published per-class train/validation/test counts (manuscript Table I, Supplementary Table S4).
# Key: subset -> label -> (n_train, n_val, n_test)
PARTITION_COUNTS = {
    "A": {1: (404, 86, 87), 0: (294, 63, 63)},
    "B": {1: (404, 86, 87), 0: (418, 89, 90)},
    "C": {1: (76, 17, 16), 0: (249, 54, 53)},
    "D": {1: (77, 16, 16), 0: (377, 81, 81)},
}

# Published class sizes, used only to decide whether PARTITION_COUNTS can be applied.
CLASS_SIZES = {
    "A": {1: 577, 0: 420},
    "B": {1: 577, 0: 597},
    "C": {1: 109, 0: 356},
    "D": {1: 109, 0: 539},
}

CLASS_NAMES = {
    "A": {1: "AVP", 0: "experimental non-antiviral"},
    "B": {1: "AVP", 0: "random non-secretory"},
    "C": {1: "anti-coronavirus", 0: "experimental non-antiviral"},
    "D": {1: "anti-coronavirus", 0: "random non-secretory"},
}

_POSITIVE_NAMES = ("positive", "positives", "pos", "p")
_NEGATIVE_NAMES = ("negative", "negatives", "neg", "n")
_FASTA_SUFFIXES = (".fasta", ".fa", ".fas", ".faa", ".txt", ".seq")


# --------------------------------------------------------------------------- FASTA


def parse_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Read a FASTA file into a list of (header, sequence) pairs."""
    path = Path(path)
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def _find_class_file(subset_dir: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        for suffix in _FASTA_SUFFIXES:
            candidate = subset_dir / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
    # last resort: any file whose stem starts with one of the accepted names
    for candidate in sorted(subset_dir.iterdir()):
        if candidate.is_file() and candidate.suffix.lower() in _FASTA_SUFFIXES:
            stem = candidate.stem.lower()
            if any(stem.startswith(name) for name in names):
                return candidate
    return None


def subset_directory(raw_dir: str | Path, subset: str) -> Path:
    """Locate the raw-data directory of a subset, accepting `ENNAVIA-A` or `A`."""
    raw_dir = Path(raw_dir)
    for name in (f"ENNAVIA-{subset}", f"ENNAVIA_{subset}", subset, subset.lower()):
        candidate = raw_dir / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"no raw directory for ENNAVIA-{subset} under {raw_dir}. "
        f"Expected {raw_dir / ('ENNAVIA-' + subset)} with positive.fasta and negative.fasta "
        f"(see data/README.md). No dataset ships with this package."
    )


def _sanitize_id(text: str, fallback: str) -> str:
    token = text.split()[0] if text.split() else ""
    token = re.sub(r"[^A-Za-z0-9._|+-]+", "_", token).strip("_")
    return token[:96] if token else fallback


def load_subset(raw_dir: str | Path, subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one subset's positive and negative FASTA files.

    Returns (kept, skipped). `kept` has columns peptide_id, label, sequence, length, md5;
    `skipped` records every sequence that was dropped and why.
    """
    directory = subset_directory(raw_dir, subset)
    rows: list[dict] = []
    skipped: list[dict] = []
    seen_sequences: dict[str, str] = {}
    seen_ids: set[str] = set()

    for label, names in ((1, _POSITIVE_NAMES), (0, _NEGATIVE_NAMES)):
        path = _find_class_file(directory, names)
        if path is None:
            raise FileNotFoundError(
                f"no {'positive' if label == 1 else 'negative'} FASTA file in {directory} "
                f"(looked for {', '.join(names)} with {', '.join(_FASTA_SUFFIXES)})"
            )

        for index, (header, raw_sequence) in enumerate(parse_fasta(path), start=1):
            sequence = clean_sequence(raw_sequence)
            base = _sanitize_id(header, fallback=f"{subset}_{label}_{index:05d}")
            peptide_id = f"{subset}{label}_{base}"
            suffix = 2
            while peptide_id in seen_ids:  # keep identifiers unique and stable
                peptide_id = f"{subset}{label}_{base}__{suffix}"
                suffix += 1
            seen_ids.add(peptide_id)

            if not sequence:
                skipped.append({"peptide_id": peptide_id, "label": label,
                                 "reason": "empty sequence", "detail": header})
                continue
            if not is_canonical(sequence):
                skipped.append({"peptide_id": peptide_id, "label": label,
                                "reason": "non-canonical residue",
                                "detail": non_canonical_residues(sequence)})
                continue
            if sequence in seen_sequences:
                skipped.append({"peptide_id": peptide_id, "label": label,
                                "reason": "duplicate sequence",
                                "detail": f"same as {seen_sequences[sequence]}"})
                continue

            seen_sequences[sequence] = peptide_id
            rows.append({
                "peptide_id": peptide_id,
                "label": int(label),
                "sequence": sequence,
                "length": len(sequence),
                "md5": hashlib.md5(sequence.encode("ascii")).hexdigest(),
                "source_file": path.name,
                "fasta_header": header,
            })

    kept = pd.DataFrame(rows)
    if kept.empty:
        raise ValueError(f"no usable sequences found in {directory}")
    return kept, pd.DataFrame(skipped)


# ---------------------------------------------------------------------- splitting


def _counts_for_class(n: int, ratios, published: tuple[int, int, int] | None) -> tuple[int, int, int]:
    """Per-class (train, val, test) counts."""
    if published is not None and sum(published) == n:
        return published
    train_ratio, val_ratio, _ = ratios
    n_train = int(round(train_ratio * n))
    remaining = n - n_train
    n_val = int(round(val_ratio / (val_ratio + (1.0 - train_ratio - val_ratio)) * remaining)) \
        if remaining > 0 else 0
    n_val = min(n_val, remaining)
    return n_train, n_val, remaining - n_val


def make_split(
    frame: pd.DataFrame,
    subset: str,
    ratios=(0.70, 0.15, 0.15),
    seed: int = 42,
    use_published_counts: bool = True,
) -> pd.DataFrame:
    """Assign every peptide to train/val/test, stratified by class.

    For each class the peptides are permuted once with `numpy.random.RandomState(seed)` and
    then assigned to train, validation and test using the per-class counts. When the class
    sizes match the published ones, the published counts (Table I) are used exactly; otherwise
    the ratios are applied and a warning is printed.
    """
    rng = np.random.RandomState(int(seed))
    published_all = PARTITION_COUNTS.get(subset) if use_published_counts else None
    out = frame.copy()
    out["split"] = ""

    for label in sorted(out["label"].unique()):
        index = out.index[out["label"] == label].to_numpy()
        index = np.sort(index)                       # deterministic starting order
        order = rng.permutation(len(index))          # one permutation per class, seed `seed`
        index = index[order]

        published = published_all.get(int(label)) if published_all else None
        expected = CLASS_SIZES.get(subset, {}).get(int(label))
        if published is not None and sum(published) != len(index):
            print(
                f"[warn] ENNAVIA-{subset} label {label}: found {len(index)} peptides but the "
                f"published partition expects {expected}. Falling back to a "
                f"{ratios[0]:.0%}/{ratios[1]:.0%}/{ratios[2]:.0%} split."
            )
        n_train, n_val, n_test = _counts_for_class(len(index), ratios, published)

        out.loc[index[:n_train], "split"] = "train"
        out.loc[index[n_train:n_train + n_val], "split"] = "val"
        out.loc[index[n_train + n_val:n_train + n_val + n_test], "split"] = "test"

    if (out["split"] == "").any():
        raise RuntimeError("internal error: some peptides were not assigned to a partition")
    return out


def split_path(splits_dir: str | Path, subset: str) -> Path:
    return Path(splits_dir) / f"ENNAVIA-{subset}_partition.csv"


def write_split(frame: pd.DataFrame, splits_dir: str | Path, subset: str) -> Path:
    path = split_path(splits_dir, subset)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["peptide_id", "label", "split", "sequence", "length", "md5",
               "source_file", "fasta_header"]
    frame[[c for c in columns if c in frame.columns]].to_csv(path, index=False)
    return path


def load_split(splits_dir: str | Path, subset: str) -> pd.DataFrame:
    path = split_path(splits_dir, subset)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing partition manifest {path}. Run `python run.py splits --subset {subset}` first."
        )
    return pd.read_csv(path, dtype={"peptide_id": str, "split": str, "sequence": str})


def split_summary(frame: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Per-class train/val/test counts of a manifest, in the layout of Table I."""
    rows = []
    for label in sorted(frame["label"].unique(), reverse=True):
        part = frame[frame["label"] == label]
        counts = {s: int((part["split"] == s).sum()) for s in SPLITS}
        rows.append({
            "dataset": f"ENNAVIA-{subset}",
            "label": int(label),
            "class": CLASS_NAMES.get(subset, {}).get(int(label), ""),
            "total": int(len(part)),
            "train": counts["train"],
            "val": counts["val"],
            "test": counts["test"],
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- leak checks


def check_sequence_leakage(frame: pd.DataFrame) -> list[str]:
    """Problems that would let information cross partitions. Empty list means clean."""
    problems: list[str] = []

    duplicate_ids = frame["peptide_id"][frame["peptide_id"].duplicated()].unique()
    if len(duplicate_ids):
        problems.append(f"{len(duplicate_ids)} duplicate peptide_id value(s): "
                        f"{', '.join(map(str, duplicate_ids[:5]))}")

    by_sequence = frame.groupby("md5")["split"].nunique()
    crossing = by_sequence[by_sequence > 1]
    if len(crossing):
        problems.append(f"{len(crossing)} sequence(s) appear in more than one partition")

    duplicate_sequences = frame["md5"][frame["md5"].duplicated()].unique()
    if len(duplicate_sequences):
        problems.append(f"{len(duplicate_sequences)} duplicate sequence(s) within the subset")

    return problems


def file_md5(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_image_leakage(image_root: str | Path) -> tuple[list[str], int]:
    """MD5-hash every generated image and report identical images in different partitions."""
    image_root = Path(image_root)
    digests: dict[str, list[tuple[str, str]]] = {}
    count = 0

    for split in SPLITS:
        split_dir = image_root / split
        if not split_dir.is_dir():
            continue
        for path in sorted(split_dir.rglob("*.png")):
            digests.setdefault(file_md5(path), []).append((split, path.name))
            count += 1

    problems = []
    for digest, entries in digests.items():
        splits = {split for split, _ in entries}
        if len(splits) > 1:
            names = ", ".join(f"{s}/{n}" for s, n in entries[:4])
            problems.append(f"identical image in {sorted(splits)}: {names} (md5 {digest[:8]})")
        elif len(entries) > 1:
            names = ", ".join(n for _, n in entries[:4])
            problems.append(f"identical images inside one partition: {names} (md5 {digest[:8]})")
    return problems, count
