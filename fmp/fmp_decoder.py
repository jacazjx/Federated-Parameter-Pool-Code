"""FMP Decoder-only Transformer builder.

Architecture: GPT-style causal decoder (single stage, no cross-stage).
  - Learned token embeddings + learned position embeddings
  - Pre-norm transformer blocks (LayerNorm → Causal MHA → SwiGLU MLP)
  - Final LayerNorm + classification head

Width scaling: hidden_dim = n_h * G_H (G_H=64)
Intermediate:  inter_dim  = n_i * G_I (G_I=128)
Depth scaling: prefix selection of n_layers from backbone (12 layers total)

Variants (backbone = large):
  tiny:   hidden=64,  n_heads=4,  inter=128, layers=3   n_h=1, n_i=1
  small:  hidden=128, n_heads=8,  inter=256, layers=6   n_h=2, n_i=2
  base:   hidden=192, n_heads=12, inter=384, layers=9   n_h=3, n_i=3
  large:  hidden=256, n_heads=16, inter=512, layers=12  n_h=4, n_i=4 (backbone)

Single stage (scale=1 everywhere):
  G_H = 64   → LARGE_N_H = 256/64 = 4 pool blocks (hidden dim)
  G_I = 128  → LARGE_N_I = 512/128 = 4 pool blocks (intermediate dim)

Pool types (all layered, one entry per transformer block):
  attn_q_w, attn_k_w, attn_v_w, attn_o_w  — [hidden, hidden]
  norm1_w, norm1_b, norm2_w, norm2_b        — [hidden]
  mlp_gate_w, mlp_up_w                      — [inter, hidden]
  mlp_down_w                                — [hidden, inter]

Non-layered pool types:
  embed_w       — [vocab_size, hidden]   (FIXED × HIDDEN)
  pos_embed_w   — [max_seq_len, hidden]  (FIXED × HIDDEN)
  final_norm_w, final_norm_b             — [hidden]   (HIDDEN)
  head_w        — [num_classes, hidden]  (FIXED × HIDDEN)
  head_b        — [num_classes]          (FIXED)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fmp.module_pool import (
    BlockPool,
    BlockSelector,
    ClientSpec,
    DimSpec,
    LayerSelector,
    ParamDim,
    ParamMapping,
    PoolSchema,
    PoolTypeSpec,
    PrefixSelector,
    PrefixLayerSelector,
    _assemble_blocks,
    _submit_blocks,
    _remap_layer_in_name,
)


# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════

G_H = 64  # block granularity for hidden dim
G_I = 128  # block granularity for intermediate dim

HEAD_DIM = 16  # per-head dimension (fixed; n_heads = hidden // HEAD_DIM)

LARGE_HIDDEN = 256
LARGE_INTER = 512
LARGE_LAYERS = 12
LARGE_N_H = LARGE_HIDDEN // G_H  # 4
LARGE_N_I = LARGE_INTER // G_I  # 4

MAX_SEQ_LEN = 64  # maximum sequence length

# Variant definitions: (n_h, n_i, n_layers)
DECODER_VARIANT_BLOCKS = {
    "tiny": (1, 1, 3),
    "small": (2, 2, 6),
    "base": (3, 3, 9),
    "large": (4, 4, 12),
}


# ═══════════════════════════════════════════════════════════════════════════
# CausalSelfAttention
# ═══════════════════════════════════════════════════════════════════════════


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (no bias in projections)."""

    def __init__(self, hidden: int, n_heads: int) -> None:
        super().__init__()
        assert hidden % n_heads == 0, (
            f"hidden={hidden} not divisible by n_heads={n_heads}"
        )
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads

        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        scale = math.sqrt(D)
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, H, T, T)

        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        attn = attn.masked_fill(mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


# ═══════════════════════════════════════════════════════════════════════════
# SwiGLU MLP
# ═══════════════════════════════════════════════════════════════════════════


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward: gate_proj ⊙ silu(up_proj) → down_proj."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ═══════════════════════════════════════════════════════════════════════════
# DecoderBlock
# ═══════════════════════════════════════════════════════════════════════════


class DecoderBlock(nn.Module):
    """Pre-norm transformer decoder block."""

    def __init__(self, hidden: int, n_heads: int, intermediate: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = CausalSelfAttention(hidden, n_heads)
        self.norm2 = nn.LayerNorm(hidden)
        self.mlp = SwiGLUMLP(hidden, intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ═══════════════════════════════════════════════════════════════════════════
# FMPDecoder Model
# ═══════════════════════════════════════════════════════════════════════════


class FMPDecoder(nn.Module):
    """Decoder-only transformer for FMP (classification task).

    Takes integer token sequences, predicts a class from the last position.

    State dict keys (standard PyTorch naming):
      embed.weight              — token embedding [vocab_size, hidden]
      pos_embed.weight          — position embedding [max_seq_len, hidden]
      blocks.{i}.norm1.weight   — LayerNorm weight [hidden]
      blocks.{i}.norm1.bias
      blocks.{i}.attn.q_proj.weight  — [hidden, hidden]
      blocks.{i}.attn.k_proj.weight
      blocks.{i}.attn.v_proj.weight
      blocks.{i}.attn.o_proj.weight
      blocks.{i}.norm2.weight
      blocks.{i}.norm2.bias
      blocks.{i}.mlp.gate_proj.weight  — [inter, hidden]
      blocks.{i}.mlp.up_proj.weight
      blocks.{i}.mlp.down_proj.weight  — [hidden, inter]
      final_norm.weight
      final_norm.bias
      head.weight               — [num_classes, hidden]
      head.bias                 — [num_classes]
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        hidden: int,
        n_heads: int,
        intermediate: int,
        n_layers: int,
        max_seq_len: int = MAX_SEQ_LEN,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers

        self.embed = nn.Embedding(vocab_size, hidden)
        self.pos_embed = nn.Embedding(max_seq_len, hidden)

        self.blocks = nn.ModuleList(
            [DecoderBlock(hidden, n_heads, intermediate) for _ in range(n_layers)]
        )

        self.final_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T) integer token IDs → logits (B, num_classes)."""
        B, T = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.embed(x) + self.pos_embed(positions)

        for block in self.blocks:
            h = block(h)

        h = self.final_norm(h[:, -1, :])  # take last position
        return self.head(h)


# ═══════════════════════════════════════════════════════════════════════════
# Variant Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _n_heads(n_h: int) -> int:
    """Number of attention heads for a given n_h."""
    return max(1, n_h * G_H // HEAD_DIM)


def build_decoder_backbone(
    vocab_size: int = 100,
    num_classes: int = 97,
    max_seq_len: int = MAX_SEQ_LEN,
) -> FMPDecoder:
    """Build the backbone (large variant) decoder."""
    return FMPDecoder(
        vocab_size=vocab_size,
        num_classes=num_classes,
        hidden=LARGE_HIDDEN,
        n_heads=_n_heads(LARGE_N_H),
        intermediate=LARGE_INTER,
        n_layers=LARGE_LAYERS,
        max_seq_len=max_seq_len,
    )


def build_decoder_submodel(
    vocab_size: int,
    num_classes: int,
    spec: ClientSpec,
    max_seq_len: int = MAX_SEQ_LEN,
) -> FMPDecoder:
    """Build a sub-decoder matching a ClientSpec."""
    hidden = spec.n_h * G_H
    intermediate = spec.n_i * G_I
    n_heads = _n_heads(spec.n_h)
    return FMPDecoder(
        vocab_size=vocab_size,
        num_classes=num_classes,
        hidden=hidden,
        n_heads=n_heads,
        intermediate=intermediate,
        n_layers=spec.n_layers,
        max_seq_len=max_seq_len,
    )


def decoder_variant_spec(
    variant: str,
    num_classes: int = 97,
) -> ClientSpec:
    """Return a ClientSpec for a named decoder variant."""
    variant = variant.lower().strip()
    if variant not in DECODER_VARIANT_BLOCKS:
        raise ValueError(
            f"Unknown decoder variant {variant!r}. "
            f"Choose from {list(DECODER_VARIANT_BLOCKS.keys())}"
        )
    n_h, n_i, n_layers = DECODER_VARIANT_BLOCKS[variant]
    return ClientSpec(
        n_h=n_h,
        n_i=n_i,
        n_layers=n_layers,
        width_ratio=n_h * G_H / LARGE_HIDDEN,
        depth=n_layers,
        num_labels=num_classes,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Schema Builder
# ═══════════════════════════════════════════════════════════════════════════


def build_decoder_schema(
    vocab_size: int = 100,
    num_classes: int = 97,
    max_seq_len: int = MAX_SEQ_LEN,
    backbone_hidden: int = LARGE_HIDDEN,
    backbone_inter: int = LARGE_INTER,
    backbone_layers: int = LARGE_LAYERS,
) -> PoolSchema:
    """Build the PoolSchema for the decoder-only transformer.

    Single stage: scale=1 for all dims.
    Every transformer block is one pool "layer" (flat index = block index).
    """
    pool_types: Dict[str, PoolTypeSpec] = {}
    param_map: Dict[str, ParamMapping] = {}

    H = backbone_hidden
    I = backbone_inter
    L = backbone_layers

    def _hdim() -> DimSpec:
        return DimSpec(ParamDim.HIDDEN, H, G_H, scale=1)

    def _idim() -> DimSpec:
        return DimSpec(ParamDim.INTERMEDIATE, I, G_I, scale=1)

    # ---- Layered pool types (one entry per transformer block) ----

    # Attention projections: [hidden, hidden]
    for proj in ["q", "k", "v", "o"]:
        name = f"attn_{proj}_w"
        pool_types[name] = PoolTypeSpec(
            name=name,
            dims=[_hdim(), _hdim()],
            is_layered=True,
        )

    # Norm params: [hidden]
    for norm in ["norm1", "norm2"]:
        for suffix in ["w", "b"]:
            name = f"{norm}_{suffix}"
            pool_types[name] = PoolTypeSpec(
                name=name,
                dims=[_hdim()],
                is_layered=True,
            )

    # MLP projections
    # gate_proj, up_proj: [inter, hidden]
    for proj in ["gate", "up"]:
        name = f"mlp_{proj}_w"
        pool_types[name] = PoolTypeSpec(
            name=name,
            dims=[_idim(), _hdim()],
            is_layered=True,
        )

    # down_proj: [hidden, inter]
    pool_types["mlp_down_w"] = PoolTypeSpec(
        name="mlp_down_w",
        dims=[_hdim(), _idim()],
        is_layered=True,
    )

    # ---- Build param_map for each transformer block ----
    for layer_idx in range(L):
        prefix = f"blocks.{layer_idx}"

        param_map[f"{prefix}.norm1.weight"] = ParamMapping("norm1_w", layer_idx)
        param_map[f"{prefix}.norm1.bias"] = ParamMapping("norm1_b", layer_idx)
        param_map[f"{prefix}.norm2.weight"] = ParamMapping("norm2_w", layer_idx)
        param_map[f"{prefix}.norm2.bias"] = ParamMapping("norm2_b", layer_idx)

        for proj in ["q", "k", "v", "o"]:
            param_map[f"{prefix}.attn.{proj}_proj.weight"] = ParamMapping(
                f"attn_{proj}_w", layer_idx
            )

        param_map[f"{prefix}.mlp.gate_proj.weight"] = ParamMapping(
            "mlp_gate_w", layer_idx
        )
        param_map[f"{prefix}.mlp.up_proj.weight"] = ParamMapping("mlp_up_w", layer_idx)
        param_map[f"{prefix}.mlp.down_proj.weight"] = ParamMapping(
            "mlp_down_w", layer_idx
        )

    # ---- Non-layered pool types ----

    # Token embedding: [vocab_size, hidden]
    pool_types["embed_w"] = PoolTypeSpec(
        name="embed_w",
        dims=[
            DimSpec(ParamDim.FIXED, vocab_size, None),
            _hdim(),
        ],
        is_layered=False,
    )

    # Position embedding: [max_seq_len, hidden]
    pool_types["pos_embed_w"] = PoolTypeSpec(
        name="pos_embed_w",
        dims=[
            DimSpec(ParamDim.FIXED, max_seq_len, None),
            _hdim(),
        ],
        is_layered=False,
    )

    # Final norm: [hidden]
    for suffix in ["w", "b"]:
        name = f"final_norm_{suffix}"
        pool_types[name] = PoolTypeSpec(
            name=name,
            dims=[_hdim()],
            is_layered=False,
        )

    # LM/classification head: [num_classes, hidden]
    pool_types["head_w"] = PoolTypeSpec(
        name="head_w",
        dims=[
            DimSpec(ParamDim.FIXED, num_classes, None),
            _hdim(),
        ],
        is_layered=False,
    )
    pool_types["head_b"] = PoolTypeSpec(
        name="head_b",
        dims=[DimSpec(ParamDim.FIXED, num_classes, None)],
        is_layered=False,
    )

    # Non-layered param_map entries
    param_map["embed.weight"] = ParamMapping("embed_w", None)
    param_map["pos_embed.weight"] = ParamMapping("pos_embed_w", None)
    param_map["final_norm.weight"] = ParamMapping("final_norm_w", None)
    param_map["final_norm.bias"] = ParamMapping("final_norm_b", None)
    param_map["head.weight"] = ParamMapping("head_w", None)
    param_map["head.bias"] = ParamMapping("head_b", None)

    return PoolSchema(
        pool_types=pool_types,
        param_map=param_map,
        n_layers=L,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Decoder Block Pool Wrapper
# ═══════════════════════════════════════════════════════════════════════════


class DecoderBlockPoolWrapper:
    """Wrapper around BlockPool for the decoder-only transformer."""

    def __init__(self, pool: BlockPool) -> None:
        self.pool = pool

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        schema: PoolSchema,
    ) -> "DecoderBlockPoolWrapper":
        """Decompose a FMPDecoder model into the block pool."""
        from fmp.module_pool import _decompose_param

        sd = model.state_dict()
        pools: Dict[str, Dict] = {}

        for param_name, mapping in schema.param_map.items():
            if param_name not in sd:
                raise KeyError(
                    f"Parameter {param_name!r} not found in model. "
                    f"Available (first 10): {list(sd.keys())[:10]}"
                )
            param = sd[param_name]
            pt_spec = schema.get_pool_type(mapping.pool_type)

            if mapping.pool_type not in pools:
                pools[mapping.pool_type] = {}

            _decompose_param(
                param=param,
                pt_spec=pt_spec,
                layer_idx=mapping.layer_idx,
                out=pools[mapping.pool_type],
            )

        pool = BlockPool(schema=schema, pools=pools)
        # Also build full param storage directly from model state dict
        pool._build_full_params_from_model(sd)
        return cls(pool)

    def assemble(
        self,
        spec: ClientSpec,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
    ) -> Dict[str, torch.Tensor]:
        """Assemble a sub-model state_dict using prefix layer selection."""
        if layer_selector is None:
            layer_selector = PrefixLayerSelector()
        return self.pool.assemble(spec, block_selector, layer_selector)

    def submit(
        self,
        updated_sd: Dict[str, torch.Tensor],
        spec: ClientSpec,
        weight: float = 1.0,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
        current_round: int = 0,
        agg_mode: str = "sync",
    ) -> None:
        """Submit updated params back to the pool."""
        if layer_selector is None:
            layer_selector = PrefixLayerSelector()
        self.pool.submit(
            updated_sd,
            spec,
            weight,
            block_selector,
            layer_selector,
            current_round=current_round,
            agg_mode=agg_mode,
        )

    def aggregate(self, mode: str = "sync", **kwargs) -> None:
        self.pool.aggregate(mode, **kwargs)

    def to(self, device) -> "DecoderBlockPoolWrapper":
        self.pool.to(device)
        return self

    def state_dict(self):
        return self.pool.state_dict()

    def load_state_dict(self, sd):
        self.pool.load_state_dict(sd)

    def total_params(self) -> int:
        return self.pool.total_params()
