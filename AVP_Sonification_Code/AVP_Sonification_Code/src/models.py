"""The nine backbone / attention configurations.

backbones   custom CNN (trained from scratch), ResNet50, InceptionV3 (ImageNet weights)
attention   none, SE, CBAM

Placement follows the manuscript: SE or CBAM is applied to the final 2048-channel feature map
of ResNet50 and InceptionV3, and at the end of every convolutional block of the custom CNN.
Fine-tuning is restricted to `layer4` (ResNet50) and `Mixed_7b`/`Mixed_7c` (InceptionV3); the
earlier layers stay frozen and are kept in eval mode so their batch-norm statistics do not
drift.

The classification head is: global average pooling -> 512-unit dense + ReLU (with batch
normalization for InceptionV3) -> dropout 0.5 -> single sigmoid output. The model returns a
LOGIT; apply `torch.sigmoid` for a probability, and use `BCEWithLogitsLoss` for training.

Every model exposes `forward_features` and `forward_head`, so Grad-CAM can hook the
attention-refined feature map.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn

from .attention import build_attention

BACKBONES = ("cnn", "resnet50", "inceptionv3")
ATTENTIONS = ("none", "se", "cbam")

# Forward order of torchvision's InceptionV3 up to the final 2048-channel map (Mixed_7c).
# The auxiliary classifier is deliberately not part of this list.
INCEPTION_LAYERS = (
    "Conv2d_1a_3x3", "Conv2d_2a_3x3", "Conv2d_2b_3x3", "maxpool1",
    "Conv2d_3b_1x1", "Conv2d_4a_3x3", "maxpool2",
    "Mixed_5b", "Mixed_5c", "Mixed_5d",
    "Mixed_6a", "Mixed_6b", "Mixed_6c", "Mixed_6d", "Mixed_6e",
    "Mixed_7a", "Mixed_7b", "Mixed_7c",
)


class ClassifierHead(nn.Module):
    """GAP -> dense(512) [-> BN] -> ReLU -> dropout -> 1 logit."""

    def __init__(self, in_channels: int, units: int = 512, dropout: float = 0.5,
                 batch_norm: bool = False):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dense = nn.Linear(in_channels, units)
        self.norm = nn.BatchNorm1d(units) if batch_norm else nn.Identity()
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p=float(dropout))
        self.out = nn.Linear(units, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.pool(features).flatten(1)
        x = self.drop(self.act(self.norm(self.dense(x))))
        return self.out(x).flatten(1).squeeze(1)


class _Base(nn.Module):
    """Shared plumbing: frozen modules stay in eval mode, and the L2-penalized weight."""

    def __init__(self):
        super().__init__()
        self._frozen: list[nn.Module] = []

    def train(self, mode: bool = True):  # noqa: A003 - torch API name
        super().train(mode)
        for module in self._frozen:
            module.eval()
        return self

    def l2_weight(self) -> torch.Tensor:
        """The 512-unit dense layer weight, the only tensor the L2 penalty applies to."""
        return self.head.dense.weight

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CustomCNN(_Base):
    """Four-block CNN trained from random initialization, attention after every block."""

    def __init__(self, channels=(32, 64, 128, 256), attention: str = "none",
                 dropout: float = 0.5, units: int = 512, model_config: dict | None = None):
        super().__init__()
        model_config = model_config or {}
        blocks = OrderedDict()
        in_channels = 3
        for index, out_channels in enumerate(channels, start=1):
            blocks[f"block{index}"] = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                build_attention(attention, out_channels, model_config),
            )
            in_channels = out_channels
        self.features = nn.Sequential(blocks)
        self.attention = nn.Identity()  # already inside each block
        self.head = ClassifierHead(in_channels, units=units, dropout=dropout, batch_norm=False)
        self.feature_channels = in_channels

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class ResNet50Backbone(_Base):
    """ResNet50 up to layer4 (2048 channels), attention on the final map."""

    def __init__(self, attention: str = "none", pretrained: bool = True,
                 finetune=("layer4",), dropout: float = 0.5, units: int = 512,
                 model_config: dict | None = None):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet50(weights=weights)

        self.features = nn.Sequential(OrderedDict([
            ("conv1", net.conv1), ("bn1", net.bn1), ("relu", net.relu),
            ("maxpool", net.maxpool),
            ("layer1", net.layer1), ("layer2", net.layer2),
            ("layer3", net.layer3), ("layer4", net.layer4),
        ]))
        self.feature_channels = 2048
        self.attention = build_attention(attention, self.feature_channels, model_config)
        self.head = ClassifierHead(self.feature_channels, units=units, dropout=dropout,
                                   batch_norm=False)
        _freeze_except(self, self.features, finetune)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(self.features(x))


class InceptionV3Backbone(_Base):
    """InceptionV3 up to Mixed_7c (2048 channels), attention on the final map."""

    def __init__(self, attention: str = "none", pretrained: bool = True,
                 finetune=("Mixed_7b", "Mixed_7c"), dropout: float = 0.5, units: int = 512,
                 model_config: dict | None = None):
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3

        weights = Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
        net = inception_v3(
            weights=weights,
            aux_logits=True,          # required by the pretrained checkpoint
            init_weights=False if pretrained else True,
            transform_input=False,    # inputs are already ImageNet-normalized
        )

        self.features = nn.Sequential(OrderedDict(
            (name, getattr(net, name)) for name in INCEPTION_LAYERS
        ))
        self.feature_channels = 2048
        self.attention = build_attention(attention, self.feature_channels, model_config)
        self.head = ClassifierHead(self.feature_channels, units=units, dropout=dropout,
                                   batch_norm=True)  # BN in the head for InceptionV3
        _freeze_except(self, self.features, finetune)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(self.features(x))


def _freeze_except(model: _Base, features: nn.Sequential, finetune) -> None:
    """Freeze every feature layer whose name is not listed in `finetune`."""
    finetune = set(finetune or ())
    for name, module in features.named_children():
        trainable = name in finetune
        for parameter in module.parameters():
            parameter.requires_grad = trainable
        if not trainable:
            model._frozen.append(module)   # keep frozen batch-norm in eval mode


def build_model(backbone: str, attention: str = "none", config: dict | None = None) -> _Base:
    """Create one of the nine configurations from the config dictionary."""
    config = config or {}
    model_config = dict(config.get("model", {}))
    train_config = dict(config.get("train", {}))

    backbone = (backbone or "cnn").lower()
    attention = (attention or "none").lower()
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; expected one of {BACKBONES}")
    if attention not in ATTENTIONS:
        raise ValueError(f"unknown attention {attention!r}; expected one of {ATTENTIONS}")

    dropout = float(train_config.get("dropout", 0.5))
    units = int(train_config.get("dense_units", 512))
    pretrained = bool(model_config.get("pretrained", True))
    finetune = dict(model_config.get("finetune", {}))

    if backbone == "cnn":
        return CustomCNN(
            channels=tuple(model_config.get("custom_cnn_channels", (32, 64, 128, 256))),
            attention=attention, dropout=dropout, units=units, model_config=model_config,
        )
    if backbone == "resnet50":
        return ResNet50Backbone(
            attention=attention, pretrained=pretrained,
            finetune=tuple(finetune.get("resnet50", ("layer4",))),
            dropout=dropout, units=units, model_config=model_config,
        )
    return InceptionV3Backbone(
        attention=attention, pretrained=pretrained,
        finetune=tuple(finetune.get("inceptionv3", ("Mixed_7b", "Mixed_7c"))),
        dropout=dropout, units=units, model_config=model_config,
    )


def config_name(backbone: str, attention: str) -> str:
    """Directory-safe run name, e.g. 'inceptionv3_se' or 'resnet50_none'."""
    return f"{backbone.lower()}_{(attention or 'none').lower()}"


def display_name(backbone: str, attention: str) -> str:
    """Table label, e.g. 'InceptionV3 + SE'."""
    labels = {"cnn": "CNN", "resnet50": "ResNet50", "inceptionv3": "InceptionV3"}
    base = labels.get(backbone.lower(), backbone)
    attention = (attention or "none").lower()
    if attention == "none":
        return base
    return f"{base} + {attention.upper()}"


def all_configurations(config: dict | None = None):
    """The nine (backbone, attention) pairs of the ablation, in table order."""
    config = config or {}
    ablation = dict(config.get("ablation", {}))
    backbones = list(ablation.get("backbones", BACKBONES))
    attentions = list(ablation.get("attentions", ATTENTIONS))
    return [(backbone, attention) for backbone in backbones for attention in attentions]
