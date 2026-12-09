"""Grad-CAM on the attention-refined feature map.

The manuscript computes Grad-CAM on the SE-refined 2048-channel feature map with respect to
the logit of the predicted class. With a single sigmoid output the logit of class 1 is the
network output and the logit of class 0 is its negation, so the target is `logit` for a
positive prediction and `-logit` for a negative one.

To avoid hand-picking an example, `select_examples` returns, for each outcome group
(TP, TN, FN, FP), the test peptide with the median predicted probability inside that group.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUTCOME_GROUPS = ("TP", "TN", "FN", "FP")


def outcome(y_true: int, y_score: float, threshold: float = 0.5) -> str:
    predicted = 1 if y_score >= threshold else 0
    if y_true == 1 and predicted == 1:
        return "TP"
    if y_true == 0 and predicted == 0:
        return "TN"
    if y_true == 1 and predicted == 0:
        return "FN"
    return "FP"


def select_examples(predictions, threshold: float = 0.5) -> dict:
    """Median-probability test peptide of each outcome group."""
    frame = predictions.copy()
    frame["outcome"] = [
        outcome(int(row.y_true), float(row.y_score), threshold) for row in frame.itertuples()
    ]
    chosen: dict[str, str] = {}
    for group in OUTCOME_GROUPS:
        part = frame[frame["outcome"] == group]
        if part.empty:
            continue
        ordered = part.sort_values("y_score").reset_index(drop=True)
        median_row = ordered.iloc[(len(ordered) - 1) // 2]
        chosen[group] = str(median_row["peptide_id"])
    return chosen


def gradcam_map(model, image: torch.Tensor, threshold: float = 0.5) -> tuple[np.ndarray, float]:
    """Grad-CAM heat map for a single image tensor shaped (1, 3, H, W).

    Returns (cam in [0, 1] at the feature-map resolution, predicted probability).
    """
    model.eval()
    model.zero_grad(set_to_none=True)

    features = model.forward_features(image)
    if not features.requires_grad:
        # every feature layer is frozen: make the map itself the differentiation point
        features.requires_grad_(True)
    features.retain_grad()
    logit = model.forward_head(features)
    probability = float(torch.sigmoid(logit.detach()).item())

    target = logit if probability >= threshold else -logit
    target.sum().backward()

    gradients = features.grad.detach()                    # (1, C, h, w)
    weights = gradients.mean(dim=(2, 3), keepdim=True)     # channel importance
    cam = F.relu((weights * features.detach()).sum(dim=1, keepdim=True))

    cam = cam[0, 0].cpu().numpy()
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)
    return cam, probability


def overlay_figure(items: list[dict], path: str | Path, title: str = "", alpha: float = 0.45,
                   cmap: str = "jet") -> Path:
    """Two-row figure: input spectrograms on top, Grad-CAM over a grayscale copy below."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = max(1, len(items))
    fig, axes = plt.subplots(2, columns, figsize=(3.1 * columns, 6.6), squeeze=False)

    for column, item in enumerate(items):
        image = np.asarray(item["image"], dtype=np.float32)   # H x W x 3 in [0, 1]
        cam = np.asarray(item["cam"], dtype=np.float32)
        gray = image.mean(axis=2)

        top = axes[0][column]
        top.imshow(image)
        top.set_axis_off()
        top.set_title(f"{item.get('group', '')}\n{item.get('label', '')}", fontsize=9)

        bottom = axes[1][column]
        bottom.imshow(gray, cmap="gray")
        bottom.imshow(_resize(cam, gray.shape), cmap=cmap, alpha=alpha,
                      vmin=0.0, vmax=1.0)
        bottom.set_axis_off()
        bottom.set_title(f"p = {item.get('probability', float('nan')):.3f}", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def _resize(array: np.ndarray, shape) -> np.ndarray:
    """Bilinear resize of a 2-D array to `shape`, through torch to avoid extra dependencies."""
    tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))[None, None]
    resized = F.interpolate(tensor, size=tuple(int(s) for s in shape),
                            mode="bilinear", align_corners=False)
    return resized[0, 0].numpy()


def denormalize(tensor: torch.Tensor, mean, std) -> np.ndarray:
    """Undo the ImageNet normalization so the input can be displayed."""
    mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    array = tensor.detach().cpu().numpy()
    if array.ndim == 4:
        array = array[0]
    array = array * std + mean
    return np.clip(array.transpose(1, 2, 0), 0.0, 1.0)
