"""
Vision Transformer (ViT) — complete from-scratch implementation.

Variants: Tiny / Small / Medium / Base / Large.

Architecture follows "An Image is Worth 16x16 Words" (Dosovitskiy et al., ICLR 2021)
with the standard DeiT-style config table.  Every layer is plain PyTorch so that
downstream code (e.g. FMP module pool) can freely inspect / slice parameters.

Variant   | embed_dim | depth | heads | mlp_ratio | params (64×64, 1k cls)
----------+-----------+-------+-------+-----------+-----------------------
Tiny      |    192    |  12   |   3   |     4     |   ~5.5M
Small     |    384    |  12   |   6   |     4     |  ~21.7M
Medium    |    512    |  12   |   8   |     4     |  ~38.3M
Base      |    768    |  12   |  12   |     4     |  ~85.8M
Large     |   1024    |  24   |  16   |     4     | ~303.3M
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ViTConfig:
    """Hyper-parameters for a single ViT variant."""
    img_size: int = 64
    patch_size: int = 8
    in_channels: int = 3
    num_classes: int = 1000
    embed_dim: int = 192
    depth: int = 12
    num_heads: int = 3
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0

    @property
    def num_patches(self) -> int:
        return (self.img_size // self.patch_size) ** 2

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    @property
    def mlp_hidden_dim(self) -> int:
        return int(self.embed_dim * self.mlp_ratio)


# Pre-defined variant configs (img_size/patch_size/num_classes filled later)
VIT_VARIANTS = {
    "tiny":   dict(embed_dim=192,  depth=12, num_heads=3),
    "small":  dict(embed_dim=384,  depth=12, num_heads=6),
    "medium": dict(embed_dim=512,  depth=12, num_heads=8),
    "base":   dict(embed_dim=768,  depth=12, num_heads=12),
    "large":  dict(embed_dim=1024, depth=24, num_heads=16),
}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class PatchEmbedding(nn.Module):
    """Convert (B, C, H, W) image into (B, N, D) patch embeddings.

    Uses a single Conv2d with kernel_size=stride=patch_size.
    """

    def __init__(self, in_channels: int, embed_dim: int,
                 img_size: int, patch_size: int) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size, bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, D, H', W') -> (B, N, D)
        x = self.proj(x)                       # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)       # (B, N, D)
        return x


class Attention(nn.Module):
    """Multi-head self-attention with separate Q/K/V (compatible with HuggingFace)."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.query = nn.Linear(dim, dim, bias=qkv_bias)
        self.key = nn.Linear(dim, dim, bias=qkv_bias)
        self.value = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q = self.query(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """Two-layer MLP (GELU activation) used inside each Transformer block."""

    def __init__(self, in_features: int, hidden_features: int,
                 drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DropPath(nn.Module):
    """Stochastic depth (drop path) regularisation."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x / keep_prob * random_tensor


class TransformerBlock(nn.Module):
    """Single Transformer encoder block: LN → MHSA → residual → LN → MLP → residual."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Full ViT model
# ---------------------------------------------------------------------------
class VisionTransformer(nn.Module):
    """Vision Transformer (ViT).

    Parameters
    ----------
    cfg : ViTConfig
        All hyper-parameters bundled in a dataclass.
    """

    def __init__(self, cfg: ViTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_dim = cfg.embed_dim
        self.num_classes = cfg.num_classes
        self.depth = cfg.depth

        # ---------- Patch + positional embedding ----------
        self.patch_embed = PatchEmbedding(
            in_channels=cfg.in_channels,
            embed_dim=cfg.embed_dim,
            img_size=cfg.img_size,
            patch_size=cfg.patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 1 + cfg.num_patches, cfg.embed_dim)
        )
        self.pos_drop = nn.Dropout(p=cfg.drop_rate)

        # ---------- Transformer blocks ----------
        dpr = [x.item() for x in torch.linspace(0, cfg.drop_path_rate, cfg.depth)]
        blocks = OrderedDict()
        for i in range(cfg.depth):
            blocks[f"block_{i}"] = TransformerBlock(
                dim=cfg.embed_dim,
                num_heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                qkv_bias=cfg.qkv_bias,
                drop=cfg.drop_rate,
                attn_drop=cfg.attn_drop_rate,
                drop_path=dpr[i],
            )
        self.blocks = nn.Sequential(blocks)

        # ---------- Head ----------
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)

        # ---------- Init weights ----------
        self._init_weights()

    def _init_weights(self) -> None:
        # Positional & cls token
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        # Linear & LayerNorm
        self.apply(self._init_module)

    @staticmethod
    def _init_module(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Embed → blocks → norm.  Returns (B, D) CLS embedding."""
        B = x.shape[0]
        x = self.patch_embed(x)                                  # (B, N, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)            # (B, 1, D)
        x = torch.cat([cls_tokens, x], dim=1)                    # (B, 1+N, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.blocks(x)                                       # (B, 1+N, D)
        x = self.norm(x)
        return x[:, 0]                                            # CLS token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.forward_features(x)      # (B, D)
        logits = self.head(emb)             # (B, num_classes)
        return logits


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------
def _build_vit(variant: str, num_classes: int = 1000,
               img_size: int = 64, patch_size: int = 8,
               in_channels: int = 3, **overrides) -> VisionTransformer:
    """Internal helper: build a ViT with the named variant config."""
    variant = variant.lower().strip()
    if variant not in VIT_VARIANTS:
        raise ValueError(
            f"Unknown ViT variant {variant!r}. "
            f"Choose from {list(VIT_VARIANTS.keys())}"
        )
    kw = dict(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        **VIT_VARIANTS[variant],
        **overrides,
    )
    cfg = ViTConfig(**kw)
    return VisionTransformer(cfg)


def vit_tiny(num_classes: int = 1000, img_size: int = 64,
             patch_size: int = 8, **kw) -> VisionTransformer:
    """ViT-Tiny  (embed=192, depth=12, heads=3)."""
    return _build_vit("tiny", num_classes, img_size, patch_size, **kw)


def vit_small(num_classes: int = 1000, img_size: int = 64,
              patch_size: int = 8, **kw) -> VisionTransformer:
    """ViT-Small (embed=384, depth=12, heads=6)."""
    return _build_vit("small", num_classes, img_size, patch_size, **kw)


def vit_medium(num_classes: int = 1000, img_size: int = 64,
               patch_size: int = 8, **kw) -> VisionTransformer:
    """ViT-Medium (embed=512, depth=12, heads=8)."""
    return _build_vit("medium", num_classes, img_size, patch_size, **kw)


def vit_base(num_classes: int = 1000, img_size: int = 64,
             patch_size: int = 8, **kw) -> VisionTransformer:
    """ViT-Base  (embed=768, depth=12, heads=12)."""
    return _build_vit("base", num_classes, img_size, patch_size, **kw)


def vit_large(num_classes: int = 1000, img_size: int = 64,
              patch_size: int = 8, **kw) -> VisionTransformer:
    """ViT-Large (embed=1024, depth=24, heads=16)."""
    return _build_vit("large", num_classes, img_size, patch_size, **kw)
