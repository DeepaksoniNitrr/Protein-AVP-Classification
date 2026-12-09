"""Squeeze-and-Excitation and Convolutional Block Attention Module.

SE   (Hu et al., 2018)  Eq. (7) of the manuscript: a channel descriptor obtained by global
                        average pooling is passed through a gating MLP and rescales channels.
CBAM (Woo et al., 2018) Eqs. (8) and (9): channel attention from average- and max-pooled
                        statistics through a shared MLP, then spatial attention from a 7x7
                        convolution over the channel-wise average and maximum maps.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (reduction ratio 16 in the manuscript)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // max(1, reduction))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels = x.shape[0], x.shape[1]
        z = self.pool(x).view(batch, channels)      # Eq. (7): global context vector
        s = self.fc(z).view(batch, channels, 1, 1)  # gating
        return x * s


class ChannelAttention(nn.Module):
    """CBAM channel attention, Eq. (8)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // max(1, reduction))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(                   # shared MLP
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels = x.shape[0], x.shape[1]
        avg = self.mlp(self.avg_pool(x).view(batch, channels))
        mx = self.mlp(self.max_pool(x).view(batch, channels))
        weights = self.gate(avg + mx).view(batch, channels, 1, 1)
        return x * weights


class SpatialAttention(nn.Module):
    """CBAM spatial attention, Eq. (9) (7x7 kernel in the manuscript)."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        weights = self.gate(self.conv(torch.cat([avg, mx], dim=1)))
        return x * weights


class CBAM(nn.Module):
    """Channel attention followed by spatial attention."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction=reduction)
        self.spatial = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


def build_attention(kind: str, channels: int, config: dict | None = None) -> nn.Module:
    """Factory: 'none' -> Identity, 'se' -> SEBlock, 'cbam' -> CBAM."""
    config = config or {}
    kind = (kind or "none").lower()
    if kind in ("none", "", "plain"):
        return nn.Identity()
    if kind == "se":
        return SEBlock(channels, reduction=int(config.get("se_reduction", 16)))
    if kind == "cbam":
        return CBAM(
            channels,
            reduction=int(config.get("cbam_reduction", 8)),
            kernel_size=int(config.get("cbam_spatial_kernel", 7)),
        )
    raise ValueError(f"unknown attention {kind!r}; expected none, se or cbam")
