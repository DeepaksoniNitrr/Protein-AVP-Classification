"""Spectrogram-image dataset and data loaders.

Images are read from the partition folders written by `run.py images`, so a peptide can only
ever be served by the loader of its own partition. Augmentation -- random horizontal flip,
random vertical flip and random brightness -- is applied to the training partition only and is
image-domain regularization, not a biologically meaningful transformation of the peptide.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data_splits import SPLITS, load_split
from .paths import audio_path, image_path  # re-exported for convenience
from .reproducibility import make_generator, worker_init_fn

__all__ = ["SpectrogramDataset", "build_dataloaders", "class_counts", "audio_path", "image_path"]


class SpectrogramDataset(Dataset):
    """Serves (image tensor, label, peptide_id) triples for one partition."""

    def __init__(
        self,
        frame: pd.DataFrame,
        images_dir,
        subset: str,
        split: str,
        input_size: int = 299,
        augment: bool = False,
        augmentation: dict | None = None,
    ):
        self.frame = frame.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.subset = subset
        self.split = split
        self.input_size = int(input_size)
        self.augment = bool(augment)

        augmentation = augmentation or {}
        self.horizontal_flip_p = float(augmentation.get("horizontal_flip_p", 0.5))
        self.vertical_flip_p = float(augmentation.get("vertical_flip_p", 0.5))
        low, high = augmentation.get("brightness_range", [0.8, 1.2])
        self.brightness_range = (float(low), float(high))
        self.mean = np.asarray(augmentation.get("normalize_mean", [0.485, 0.456, 0.406]),
                               dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(augmentation.get("normalize_std", [0.229, 0.224, 0.225]),
                              dtype=np.float32).reshape(3, 1, 1)

        self.paths = [
            image_path(self.images_dir, subset, split, int(row.label), str(row.peptide_id))
            for row in self.frame.itertuples()
        ]
        missing = [str(p) for p in self.paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} image(s) missing for ENNAVIA-{subset}/{split}, e.g. {missing[0]}. "
                f"Run `python run.py images --subset {subset}` first."
            )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as handle:
            image = handle.convert("RGB")
            if image.size != (self.input_size, self.input_size):
                image = image.resize((self.input_size, self.input_size), Image.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0   # H x W x C

        if self.augment:
            # torch RNG so the augmentation stream is governed by the run seed.
            if self.horizontal_flip_p > 0 and torch.rand(1).item() < self.horizontal_flip_p:
                array = array[:, ::-1, :]
            if self.vertical_flip_p > 0 and torch.rand(1).item() < self.vertical_flip_p:
                array = array[::-1, :, :]
            low, high = self.brightness_range
            if high > low:
                factor = low + (high - low) * torch.rand(1).item()
                array = np.clip(array * factor, 0.0, 1.0)

        tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
        tensor = (tensor - torch.from_numpy(self.mean)) / torch.from_numpy(self.std)

        label = torch.tensor(float(self.frame.at[index, "label"]), dtype=torch.float32)
        return tensor, label, str(self.frame.at[index, "peptide_id"])


def build_dataloaders(config: dict, subset: str, seed: int, splits=SPLITS) -> dict:
    """One DataLoader per partition; only `train` is shuffled and augmented."""
    paths = config["paths"]
    train_config = config["train"]
    manifest = load_split(paths["splits_dir"], subset)

    loaders: dict[str, DataLoader] = {}
    for split in splits:
        frame = manifest[manifest["split"] == split]
        if frame.empty:
            raise ValueError(f"partition '{split}' of ENNAVIA-{subset} is empty")

        is_train = split == "train"
        dataset = SpectrogramDataset(
            frame=frame,
            images_dir=paths["images_dir"],
            subset=subset,
            split=split,
            input_size=int(train_config.get("input_size", 299)),
            augment=is_train,
            augmentation=config.get("augmentation", {}),
        )
        batch_size = int(train_config.get("batch_size", 32))
        # A trailing batch of one sample would break BatchNorm in training mode; dropping it
        # is the only case in which a training image is not seen in an epoch.
        drop_last = is_train and len(dataset) % batch_size == 1

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=int(train_config.get("num_workers", 0)),
            pin_memory=bool(train_config.get("pin_memory", True)),
            drop_last=drop_last,
            generator=make_generator(seed) if is_train else None,
            worker_init_fn=worker_init_fn if int(train_config.get("num_workers", 0)) > 0 else None,
        )
    return loaders


def class_counts(frame: pd.DataFrame) -> dict:
    """{label: count} for a manifest slice."""
    return {int(label): int(count) for label, count in frame["label"].value_counts().items()}
