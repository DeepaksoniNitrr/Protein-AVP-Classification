"""Seeding and device helpers.

Called once at the start of every run so that only layer initialization, mini-batch ordering
and augmentation vary with the seed, while the data partitions stay fixed.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch, and switch cuDNN to deterministic mode."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # the sonification stages do not need torch
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker a deterministic, distinct seed."""
    import torch

    base = torch.initial_seed() % 2 ** 32
    seed = (base + worker_id) % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def make_generator(seed: int):
    """A seeded torch generator for DataLoader shuffling."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def resolve_device(requested: str = "auto"):
    """'auto' picks CUDA when available, otherwise CPU."""
    import torch

    requested = (requested or "auto").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def describe_environment() -> dict:
    """Versions and hardware, stored next to every run's metrics for the record."""
    import platform
    import sys

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    for name in ("torch", "torchvision", "librosa", "matplotlib", "pandas", "scipy"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "unknown")
        except Exception:
            info[name] = "not installed"
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except Exception:
        pass
    return info
