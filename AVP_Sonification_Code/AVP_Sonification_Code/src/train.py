"""One training run: one subset, one configuration, one seed.

Protocol (manuscript Section III-D and Supplementary Table S2):

    Adam, lr 1e-4, batch size 32, dropout 0.5
    L2 0.01 on the 512-unit dense layer weight, ADDED TO THE LOSS (so the reported loss
        curves start high, as in Fig. 6)
    learning rate multiplied by 0.9 every 10 000 optimization steps
    at most 200 epochs, early stopping on validation loss with patience 25
    best validation checkpoint restored before the test partition is evaluated once
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from .datasets import build_dataloaders
from .evaluate import evaluate_run, save_run
from .models import build_model, config_name, display_name
from .reproducibility import describe_environment, resolve_device, seed_everything


def run_directory(results_dir, subset: str, backbone: str, attention: str, seed: int,
                  tag: str = "") -> Path:
    """results/ENNAVIA-A/inceptionv3_se/seed42[_tag]/"""
    name = f"seed{int(seed)}" + (f"_{tag}" if tag else "")
    return Path(results_dir) / f"ENNAVIA-{subset}" / config_name(backbone, attention) / name


def make_lr_lambda(decay_rate: float, decay_steps: int, staircase: bool = False):
    """Keras-style exponential decay applied per optimization step."""
    decay_rate = float(decay_rate)
    decay_steps = max(1, int(decay_steps))

    def lr_lambda(step: int) -> float:
        exponent = step // decay_steps if staircase else step / decay_steps
        return decay_rate ** exponent

    return lr_lambda


def l2_penalty(model, l2_lambda: float) -> torch.Tensor:
    """0.01 * ||W||^2 of the 512-unit dense layer, matching an L2 kernel regularizer."""
    weight = model.l2_weight()
    return float(l2_lambda) * torch.sum(weight * weight)


def _epoch(model, loader, criterion, device, l2_lambda: float, optimizer=None,
           scheduler=None, include_l2: bool = True, threshold: float = 0.5) -> dict:
    """One pass over `loader`. Training when `optimizer` is given, evaluation otherwise."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    seen = 0

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            bce = criterion(logits, labels)
            penalty = l2_penalty(model, l2_lambda)
            loss = bce + penalty

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        reported = loss if include_l2 else bce
        batch_size = labels.shape[0]
        total_loss += float(reported.detach()) * batch_size
        correct += int(((torch.sigmoid(logits.detach()) >= threshold).float() == labels).sum())
        seen += batch_size

    return {"loss": total_loss / max(seen, 1), "accuracy": 100.0 * correct / max(seen, 1)}


def train_one(
    config: dict,
    subset: str,
    backbone: str,
    attention: str,
    seed: int,
    tag: str = "",
    overrides: dict | None = None,
    save_checkpoint: bool = True,
    verbose: bool = True,
) -> dict:
    """Train, early-stop, restore the best checkpoint, evaluate the test partition once."""
    train_config = dict(config["train"])
    train_config.update(overrides or {})

    device = resolve_device(train_config.get("device", "auto"))
    seed_everything(seed, deterministic=bool(train_config.get("deterministic", True)))

    loaders = build_dataloaders(config, subset, seed=seed)
    model = build_model(backbone, attention, config).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_config.get("learning_rate", 1e-4)),
        weight_decay=0.0,   # L2 is added to the loss explicitly instead
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        make_lr_lambda(
            decay_rate=train_config.get("lr_decay_rate", 0.9),
            decay_steps=train_config.get("lr_decay_steps", 10000),
            staircase=bool(train_config.get("lr_decay_staircase", False)),
        ),
    )

    l2_lambda = float(train_config.get("l2_lambda", 0.01))
    include_l2 = bool(train_config.get("include_l2_in_reported_loss", True))
    threshold = float(train_config.get("threshold", 0.5))
    max_epochs = int(train_config.get("max_epochs", 200))
    patience = int(train_config.get("early_stopping_patience", 25))

    label = f"ENNAVIA-{subset} | {display_name(backbone, attention)} | seed {seed}"
    if verbose:
        print(f"[train] {label} on {device} "
              f"({model.trainable_parameters():,} trainable parameters)")

    history: list[dict] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    started = time.time()

    for epoch in range(1, max_epochs + 1):
        epoch_started = time.time()
        train_stats = _epoch(model, loaders["train"], criterion, device, l2_lambda,
                             optimizer=optimizer, scheduler=scheduler,
                             include_l2=include_l2, threshold=threshold)
        val_stats = _epoch(model, loaders["val"], criterion, device, l2_lambda,
                           include_l2=include_l2, threshold=threshold)

        history.append({
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_accuracy": train_stats["accuracy"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "seconds": time.time() - epoch_started,
        })

        improved = val_stats["loss"] < best_loss - 1e-12
        if improved:
            best_loss = val_stats["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch % 10 == 0 or epoch == 1 or improved):
            print(f"  epoch {epoch:3d}  train_loss {train_stats['loss']:.4f}  "
                  f"val_loss {val_stats['loss']:.4f}  val_acc {val_stats['accuracy']:.2f}"
                  f"{'  *' if improved else ''}")

        if epoch - best_epoch >= patience:
            if verbose:
                print(f"  early stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
            break

    # Restore the best validation checkpoint before the single test evaluation.
    if best_state is not None and bool(train_config.get("restore_best_weights", True)):
        model.load_state_dict(best_state)

    result = evaluate_run(model, loaders["test"], device, subset=subset, seed=seed,
                          threshold=threshold)
    metrics = result["metrics"]
    metrics.update({
        "backbone": backbone,
        "attention": attention,
        "configuration": display_name(backbone, attention),
        "mapping": config.get("subset_mapping", {}).get(subset, ""),
        "representation": config.get("spectral", {}).get("representation", "spectrogram"),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "seconds_total": time.time() - started,
        "seconds_per_epoch": (time.time() - started) / max(len(history), 1),
        "device": str(device),
    })

    run_dir = run_directory(config["paths"]["results_dir"], subset, backbone, attention, seed, tag)
    save_run(
        run_dir,
        metrics=metrics,
        predictions=result["predictions"],
        history=pd.DataFrame(history),
        extra={"environment": describe_environment(), "train_config": train_config},
    )
    if save_checkpoint and best_state is not None:
        torch.save({"state_dict": best_state, "backbone": backbone, "attention": attention,
                    "subset": subset, "seed": int(seed), "best_epoch": best_epoch},
                   run_dir / "best.pt")

    if verbose:
        print(f"[done ] {label}: test acc {metrics['accuracy']:.2f}  "
              f"MCC {metrics['mcc']:.2f}  AUC {metrics['auc']:.2f}  -> {run_dir}")

    return metrics


def train_seeds(config: dict, subset: str, backbone: str, attention: str, seeds=None,
                skip_existing: bool = True, **kwargs) -> list[dict]:
    """Run every seed of one configuration and return the per-seed metrics."""
    from .evaluate import load_run

    seeds = list(seeds or config["train"]["seeds"])
    out: list[dict] = []
    for seed in seeds:
        run_dir = run_directory(config["paths"]["results_dir"], subset, backbone, attention, seed,
                                kwargs.get("tag", ""))
        existing = load_run(run_dir) if skip_existing else None
        if existing is not None:
            print(f"[skip ] ENNAVIA-{subset} | {display_name(backbone, attention)} | "
                  f"seed {seed} already present in {run_dir}")
            out.append(existing)
            continue
        out.append(train_one(config, subset, backbone, attention, seed, **kwargs))
    return out
