"""LoRA (Low-Rank Adaptation) layers and utilities for FMP.

This module provides:
- LoRALinear: A linear layer with LoRA adapters
- inject_lora: Function to inject LoRA into existing models
- LoRA-aware model builders for ViT and BERT

Key design: LoRA rank becomes the "width" dimension for FMP pooling.
Different model tiers have different ranks, enabling heterogeneous
federated learning with minimal communication overhead.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Linear layer with LoRA adaptation.

    The original weight W is frozen. We train low-rank adapters:
        h = W @ x + (B @ A) @ x
    where A ∈ R^{r×in_features} and B ∈ R^{out_features×r}.

    For FMP, the rank r is decomposed into blocks of size G_lora:
        r = n_r * G_lora
    where n_r varies by model tier (tiny/small/base/large).

    Parameters
    ----------
    in_features : int
        Input dimension (frozen, comes from pretrained model).
    out_features : int
        Output dimension (frozen, comes from pretrained model).
    rank : int
        LoRA rank r. This is the dimension that varies across tiers.
    alpha : float, optional
        LoRA scaling factor. Default: rank (so scaling = 1.0).
    dropout : float, optional
        Dropout applied to the LoRA path. Default: 0.0.
    bias : bool, optional
        Whether to include bias in the original linear. Default: True.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: Optional[float] = None,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha if alpha is not None else rank
        self.scaling = self.alpha / rank if rank > 0 else 0.0

        # Original frozen linear (pretrained weights)
        self.weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.weight.requires_grad = False  # Frozen

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
            self.bias.requires_grad = False  # Frozen
        else:
            self.register_parameter("bias", None)

        # LoRA adapters (trainable)
        # A: (rank, in_features) - down-projection
        # B: (out_features, rank) - up-projection
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # Dropout on the LoRA path
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        """Initialize LoRA parameters."""
        # A: Kaiming uniform (like nn.Linear default)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B: zeros (so initial output is just the frozen path)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: frozen path + LoRA path."""
        # Frozen path: W @ x + b
        result = F.linear(x, self.weight, self.bias)

        # LoRA path: (B @ A) @ x = B @ (A @ x)
        if self.rank > 0:
            # x: (..., in_features)
            # lora_A: (rank, in_features)
            # lora_B: (out_features, rank)
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            lora_out = self.dropout(lora_out)
            result = result + lora_out

        return result

    def merge_weights(self) -> torch.Tensor:
        """Return the effective merged weight W + scaling * B @ A.

        This is useful for evaluation or exporting the model.
        """
        if self.rank > 0:
            delta_W = self.lora_B @ self.lora_A  # (out_features, in_features)
            return self.weight + self.scaling * delta_W
        return self.weight.clone()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}, "
            f"bias={self.bias is not None}"
        )


def replace_linear_with_lora(
    module: nn.Module,
    rank: int,
    target_modules: List[str],
    alpha: Optional[float] = None,
    dropout: float = 0.0,
) -> int:
    """Replace target Linear layers with LoRALinear in a module.

    Parameters
    ----------
    module : nn.Module
        The module to modify in-place.
    rank : int
        LoRA rank for this tier.
    target_modules : list[str]
        Names of modules to replace (e.g., ["qkv", "proj"]).
    alpha : float, optional
        LoRA alpha.
    dropout : float, optional
        LoRA dropout.

    Returns
    -------
    int
        Number of layers replaced.
    """
    replaced = 0
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name in target_modules:
            # Replace with LoRA version
            lora_layer = LoRALinear(
                in_features=child.in_features,
                out_features=child.out_features,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                bias=child.bias is not None,
            )
            # Copy pretrained weights
            with torch.no_grad():
                lora_layer.weight.copy_(child.weight)
                if child.bias is not None:
                    lora_layer.bias.copy_(child.bias)
            setattr(module, name, lora_layer)
            replaced += 1
        else:
            # Recurse
            replaced += replace_linear_with_lora(
                child, rank, target_modules, alpha, dropout
            )
    return replaced


def freeze_non_lora_params(model: nn.Module) -> None:
    """Freeze all parameters except LoRA A and B matrices.

    This should be called after LoRA injection to ensure only
    LoRA parameters are trainable.
    """
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only LoRA parameters from a model.

    Returns a state dict containing only lora_A and lora_B parameters.
    """
    return {
        name: param.clone()
        for name, param in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


def count_lora_params(model: nn.Module) -> Tuple[int, int]:
    """Count LoRA vs total parameters in a model.

    Returns
    -------
    tuple[int, int]
        (lora_params, total_params)
    """
    lora_params = 0
    total_params = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if "lora_A" in name or "lora_B" in name:
            lora_params += n
    return lora_params, total_params


# Default LoRA rank configurations for 4 tiers
# G_lora = 4, so ranks are multiples of 4
LORA_RANK_CONFIGS = {
    "tiny": 4,    # G_lora * 1
    "small": 8,   # G_lora * 2
    "base": 12,   # G_lora * 3
    "large": 16,  # G_lora * 4
}

# Alternative: smaller ranks for faster training
LORA_RANK_CONFIGS_SMALL = {
    "tiny": 2,
    "small": 4,
    "base": 8,
    "large": 16,
}

# LoRA target modules for different architectures
VITA_LORA_TARGETS = ["qkv", "proj"]  # ViT attention
BERT_LORA_TARGETS = ["query", "key", "value", "dense"]  # BERT attention + FFN


def get_lora_rank(variant: str, G_lora: int = 4) -> int:
    """Get LoRA rank for a variant name.

    Parameters
    ----------
    variant : str
        One of: tiny, small, base, large.
    G_lora : int
        Block granularity for LoRA rank. Default: 4.

    Returns
    -------
    int
        LoRA rank = n_r * G_lora where n_r varies by tier.
    """
    variant = variant.lower().strip()
    multiplier = {
        "tiny": 1,
        "small": 2,
        "base": 3,
        "large": 4,
    }.get(variant, 4)
    return multiplier * G_lora
