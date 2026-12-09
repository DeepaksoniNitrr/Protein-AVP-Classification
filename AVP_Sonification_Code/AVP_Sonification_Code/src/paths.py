"""Canonical file locations.

Kept free of torch so the sonification and image stages run without a deep-learning install.
Every generated file lives under the partition its peptide belongs to, which is what keeps a
representation from reaching another partition.
"""

from __future__ import annotations

from pathlib import Path


def subset_dir(root, subset: str) -> Path:
    return Path(root) / f"ENNAVIA-{subset}"


def audio_path(audio_dir, subset: str, split: str, label: int, peptide_id: str) -> Path:
    """data/audio/ENNAVIA-A/train/label1/<peptide_id>.wav"""
    return subset_dir(audio_dir, subset) / split / f"label{int(label)}" / f"{peptide_id}.wav"


def image_path(images_dir, subset: str, split: str, label: int, peptide_id: str) -> Path:
    """data/images/ENNAVIA-A/train/label1/<peptide_id>.png"""
    return subset_dir(images_dir, subset) / split / f"label{int(label)}" / f"{peptide_id}.png"
