"""Random amino-acid-to-frequency mapping control (manuscript Section IV-G).

The question the control answers is narrow: does the performance come from the biologically
informed mapping, or merely from turning peptide sequences into audio-derived images? The
original amino-acid-to-frequency assignment is replaced by one fixed randomly generated
one-to-one mapping; the spectrogram generation, image-domain augmentation, architecture and
metrics are unchanged.

Two caveats are enforced here rather than left to the reader:

* the control writes into its own `mapping_random` image tree, so it can never overwrite the
  pI-based images,
* the result is stored under the `random` tag with the number of runs recorded, so a single
  run is never mistaken for a five-seed mean.

As the manuscript states, a single random assignment cannot separate a mapping effect from
seed-to-seed variation. Pass `--seeds 42 123 2024 3407 7777` to run it over all five seeds,
which is what a matched comparison would require.
"""

from __future__ import annotations

import copy
from pathlib import Path

from .sonification import Sonifier, random_frequency_table
from .train import train_seeds

CONTROL_TAG = "random"


def control_config(config: dict, images_dir: str | Path | None = None) -> dict:
    """A copy of the configuration pointing at the random-mapping image tree."""
    out = copy.deepcopy(config)
    out["paths"] = dict(out["paths"])
    out["paths"]["images_dir"] = str(
        images_dir or Path(config["paths"]["images_dir"]).parent / "images_random"
    )
    out["paths"]["audio_dir"] = str(Path(config["paths"]["audio_dir"]).parent / "audio_random")
    return out


def frequency_assignment(config: dict) -> dict:
    """The control's residue -> frequency table, for the record."""
    sonification = config.get("sonification", {})
    direct = Sonifier(sonification, mapping="direct").frequency_table()
    return random_frequency_table(direct, seed=int(sonification.get("random_mapping_seed", 0)))


def run_control(config: dict, subset: str | None = None, seeds=None,
                save_checkpoint: bool = False, verbose: bool = True) -> list[dict]:
    """Train the control configuration on the random-mapping images."""
    settings = dict(config.get("control", {}))
    subset = subset or settings.get("subset", "B")
    backbone = settings.get("backbone", "inceptionv3")
    attention = settings.get("attention", "se")
    seeds = list(seeds or [settings.get("seed", 42)])

    overrides = {}
    if "early_stopping_patience" in settings:
        overrides["early_stopping_patience"] = int(settings["early_stopping_patience"])

    cfg = control_config(config)
    images_root = Path(cfg["paths"]["images_dir"]) / f"ENNAVIA-{subset}"
    if not images_root.is_dir():
        raise FileNotFoundError(
            f"random-mapping images not found under {images_root}. Generate them first:\n"
            f"  python run.py sonify --subset {subset} --mapping random "
            f"--audio-dir {cfg['paths']['audio_dir']}\n"
            f"  python run.py images --subset {subset} "
            f"--audio-dir {cfg['paths']['audio_dir']} --images-dir {cfg['paths']['images_dir']}"
        )

    if verbose:
        print(f"[control] ENNAVIA-{subset}: random amino-acid-to-frequency mapping, "
              f"{len(seeds)} run(s), patience "
              f"{overrides.get('early_stopping_patience', config['train']['early_stopping_patience'])}")
        print("[control] interpret narrowly: a single random assignment cannot separate a "
              "mapping effect from seed-to-seed variation.")

    return train_seeds(
        cfg, subset, backbone, attention, seeds=seeds, tag=CONTROL_TAG,
        overrides=overrides, save_checkpoint=save_checkpoint, verbose=verbose,
    )
