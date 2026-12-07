"""Unified model dispatcher for FMP experiments.

All models are from-scratch PyTorch implementations (no timm / transformers
dependency) so that downstream FMP code can freely inspect and slice every
parameter.

Supported model_name values
---------------------------
CNN:   "resnet18", "vgg16"
ViT:   "vit_tiny", "vit_small", "vit_medium", "vit_base", "vit_large"
       ("vit" is an alias for "vit_tiny")
BERT:  "bert_tiny", "bert_small", "bert_medium", "bert_base", "bert_large"
       ("bert" is an alias for "bert_base")
Auto:  "auto"  (picks default model per dataset)
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from torchvision.models import resnet18


# ---------------------------------------------------------------------------
# ResNet-18 (CIFAR stem)
# ---------------------------------------------------------------------------
def resnet18_cifar(num_classes: int) -> nn.Module:
    """ResNet-18 adjusted for 32x32 images (CIFAR-10/100)."""
    m = resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


# ---------------------------------------------------------------------------
# VGG-16 (CIFAR stem)
# ---------------------------------------------------------------------------
_VGG16_CFG: List[int | str] = [
    64, 64, "M",
    128, 128, "M",
    256, 256, 256, "M",
    512, 512, 512, "M",
    512, 512, 512, "M",
]


class VGG(nn.Module):
    """VGG-style network for CIFAR (32x32 input).

    Uses BN after every conv, adaptive avg-pool before classifier,
    and a single linear head (no 4096-dim FC layers).
    """

    def __init__(
        self,
        cfg: List[int | str],
        num_classes: int = 10,
        in_channels: int = 3,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.features = self._make_layers(cfg, in_channels, batch_norm)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(cfg[-2] if cfg[-1] == "M" else cfg[-1], num_classes),
        )

    @staticmethod
    def _make_layers(
        cfg: List[int | str], in_channels: int, batch_norm: bool
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                assert isinstance(v, int)
                layers.append(nn.Conv2d(in_channels, v, 3, padding=1, bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(v))
                layers.append(nn.ReLU(inplace=True))
                in_channels = v
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def vgg16_cifar(num_classes: int, in_channels: int = 3) -> VGG:
    """VGG-16 with BN, adapted for CIFAR 32x32 images."""
    return VGG(_VGG16_CFG, num_classes=num_classes, in_channels=in_channels)


# ---------------------------------------------------------------------------
# ViT  (from fmp.vit — pure PyTorch)
# ---------------------------------------------------------------------------
from fmp.vit import (  # noqa: E402
    vit_tiny as _vit_tiny,
    vit_small as _vit_small,
    vit_medium as _vit_medium,
    vit_base as _vit_base,
    vit_large as _vit_large,
)

# ---------------------------------------------------------------------------
# BERT (from fmp.bert — pure PyTorch)
# ---------------------------------------------------------------------------
from fmp.bert import (  # noqa: E402
    bert_tiny as _bert_tiny,
    bert_small as _bert_small,
    bert_medium as _bert_medium,
    bert_base as _bert_base,
    bert_large as _bert_large,
)


# ===========================================================================
# Dispatcher
# ===========================================================================
def get_model(dataset: str, num_classes: int, model_name: str = "auto") -> nn.Module:
    """Build a model for the given dataset.

    Parameters
    ----------
    dataset : str
        Dataset name (cifar10, cifar100, imagenet, mnli, ...).
    num_classes : int
        Number of output classes.
    model_name : str
        Explicit model choice.  ``"auto"`` picks the default for the dataset.
    """
    dataset = dataset.lower().strip()
    model_name = model_name.lower().strip()

    # --- CNN ---
    if model_name == "resnet18":
        return resnet18_cifar(num_classes)
    if model_name == "vgg16":
        return vgg16_cifar(num_classes)

    # --- ViT variants ---
    if model_name in ("vit", "vit_tiny"):
        return _vit_tiny(num_classes)
    if model_name == "vit_small":
        return _vit_small(num_classes)
    if model_name == "vit_medium":
        return _vit_medium(num_classes)
    if model_name == "vit_base":
        return _vit_base(num_classes)
    if model_name == "vit_large":
        return _vit_large(num_classes)

    # --- BERT variants ---
    if model_name in ("bert", "bert_base"):
        return _bert_base(num_classes)
    if model_name == "bert_tiny":
        return _bert_tiny(num_classes)
    if model_name == "bert_small":
        return _bert_small(num_classes)
    if model_name == "bert_medium":
        return _bert_medium(num_classes)
    if model_name == "bert_large":
        return _bert_large(num_classes)

    # --- Auto selection by dataset ---
    if model_name != "auto":
        raise ValueError(
            f"Unknown model_name: {model_name!r}. Supported: "
            "resnet18, vgg16, vit[_tiny|_small|_medium|_base|_large], "
            "bert[_tiny|_small|_medium|_base|_large]"
        )

    if dataset in {"cifar10", "cifar100"}:
        return resnet18_cifar(num_classes)
    if dataset == "imagenet":
        return _vit_tiny(num_classes)
    if dataset == "mnli":
        return _bert_base(num_classes)
    raise ValueError(f"Unsupported dataset for model: {dataset}")
