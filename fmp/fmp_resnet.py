"""FMP ResNet builder v2 — type-separated block pool integration.

This module provides:
- ``build_resnet_schema()``    — PoolSchema mapping ResNet params to pool types
- ``build_resnet_backbone()``  — always builds the largest ResNet variant
- ``build_resnet_submodel()``  — builds a sub-ResNet matching a ClientSpec
- ``resnet_variant_spec()``    — returns a ClientSpec for a named variant

ResNet Architecture (CIFAR stem):
  conv1 (3 -> C0, 3x3, stride=1, no bias) + in1 + ReLU
  stage1: D1 BasicBlocks, channels C0
  stage2: D2 BasicBlocks, channels C0 -> C1, first block stride=2
  stage3: D3 BasicBlocks, channels C1 -> C2, first block stride=2
  stage4: D4 BasicBlocks, channels C2 -> C3, first block stride=2
  avgpool + fc (C3 -> num_classes)

Width scaling: stage channels follow 1:2:4:8 ratio.
  Stage s (1-indexed): C_s = n_h * G * 2^(s-1)

Block granularity: Multi-stage G — stage s uses block_size = G * STAGE_SCALES[s].
  All stages have exactly LARGE_N_H = LARGE_WIDTHS[0] // G = 4 blocks per dim.
  DimSpec.scale = 1 for all stages; n_blocks = C_s / (G * sc_s) = LARGE_N_H.

Backbone = ResNet-18: C=[64,128,256,512], D=[2,2,2,2], n_h=4.
Tiers correspond to HeteroFL width ratios {1/4, 1/2, 3/4, 1}:

Variants (backbone = Large = ResNet-18):
  tiny:   C=[16, 32, 64,128],   D=[1,1,1,1],   n_h=1  (ratio=1/4)
  small:  C=[32, 64,128,256],   D=[2,2,2,2],   n_h=2  (ratio=1/2)
  base:   C=[48, 96,192,384],   D=[2,2,2,2],   n_h=3  (ratio=3/4)
  large:  C=[64,128,256,512],   D=[2,2,2,2],   n_h=4  (ratio=1, = ResNet-18)

Normalization: BatchNorm2d (affine=True, track_running_stats=False).

Pool design:
- Each BasicBlock is treated as a "layer" in the pool (flat indexing).
- Pool types are per-stage since channel widths differ between stages.
- Cross-stage transitions (first block of stages 2/3/4) have separate pool types.
- BatchNorm2d with track_running_stats=False has only weight + bias.
- Stage naming: ``layer{s+1}.{b}.*`` in state_dict (s=0..3, b=0..D_s-1).

Device heterogeneity groups (used in experiments/):
  W-only  (≈HeteroFL, width only):
    w1: C=[16, 32, 64,128], stage_depths=[2,2,2,2]
    w2: C=[32, 64,128,256], stage_depths=[2,2,2,2]
    w3: C=[48, 96,192,384], stage_depths=[2,2,2,2]
    w4: C=[64,128,256,512], stage_depths=[2,2,2,2]

  D-only  (≈DepthFL, depth only):
    d1: C=[64,128,256,512], stage_depths=[1,1,1,1]
    d2: C=[64,128,256,512], stage_depths=[2,2,1,1]
    d3: C=[64,128,256,512], stage_depths=[1,1,2,2]
    d4: C=[64,128,256,512], stage_depths=[2,2,2,2]

  WD (combined width + depth):
    wd1: C=[16, 32, 64,128], stage_depths=[1,1,1,1]
    wd2: C=[32, 64,128,256], stage_depths=[2,2,1,1]
    wd3: C=[48, 96,192,384], stage_depths=[1,1,2,2]
    wd4: C=[64,128,256,512], stage_depths=[2,2,2,2]

Legacy API: ``build_fmp_resnet()`` / ``build_full_resnet()`` preserved.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from fmp.module_pool import (
    AdaptiveGNormSelectorS1,
    BlockPool,
    BlockSelector,
    ClientSpec,
    DimSpec,
    FixedImportanceSelector,
    LayerSelector,
    ParamDim,
    ParamMapping,
    PoolConfig,
    PoolSchema,
    PoolTypeSpec,
    PrefixSelector,
    _assemble_blocks,
    _full_assemble,
    _full_submit,
    _submit_blocks,
    _submit_blocks_importance,
    _tensor_assemble,
    _tensor_submit,
    _remap_layer_in_name,
)


# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════

G = 16  # block size for channel dims in stage 0 (base granularity)

# Number of stages (always 4 for ResNet)
NUM_STAGES = 4

# Multi-stage G scaling: block_size[s] = G * STAGE_SCALES[s].
# All stages have EXACTLY the same number of blocks = LARGE_WIDTHS[0] // G.
STAGE_SCALES = [2**s for s in range(NUM_STAGES)]  # [1, 2, 4, 8]

# Backbone (largest variant) config — ResNet-18 (matches comparison baselines)
LARGE_WIDTHS = [64, 128, 256, 512]  # per-stage channels
LARGE_DEPTHS = [2, 2, 2, 2]  # per-stage BasicBlock count (ResNet-18)
LARGE_N_H = LARGE_WIDTHS[0] // G  # 4 — constant across ALL stages with multi-stage G

# Per-stage base slot counts = large variant channel counts.
# With multi-stage G, each stage has the SAME number of pool blocks:
#   Stage 0: 64  slots, effective_g=16  → 4 blocks
#   Stage 1: 128 slots, effective_g=32  → 4 blocks
#   Stage 2: 256 slots, effective_g=64  → 4 blocks
#   Stage 3: 512 slots, effective_g=128 → 4 blocks
RESNET_STAGE_BASE_SLOTS: List[int] = LARGE_WIDTHS  # [64, 128, 256, 512]
LEGAL_RESNET_MAPPING_G = (1, 2, 4, 8, 16)

IN_CHANNELS = 3

# Total layers (BasicBlocks) in backbone
TOTAL_LAYERS = sum(LARGE_DEPTHS)  # 16

# Variant definitions: width_ratio + per-stage depths.
# n_h remains a derived compatibility field on ClientSpec only.
RESNET_VARIANT_SPECS = {
    "tiny": (0.25, [2, 2, 2, 2]),
    "small": (0.5, [2, 2, 2, 2]),
    "base": (0.75, [2, 2, 2, 2]),
    "large": (1.0, [2, 2, 2, 2]),
    "w1": (0.25, [2, 2, 2, 2]),
    "w2": (0.5, [2, 2, 2, 2]),
    "w3": (0.75, [2, 2, 2, 2]),
    "w4": (1.0, [2, 2, 2, 2]),
    "d1": (1.0, [1, 1, 1, 1]),
    "d2": (1.0, [2, 2, 1, 1]),
    "d3": (1.0, [1, 1, 2, 2]),
    "d4": (1.0, [2, 2, 2, 2]),
    "wd1": (0.25, [1, 1, 1, 1]),
    "wd2": (0.5, [2, 2, 1, 1]),
    "wd3": (0.75, [1, 1, 2, 2]),
    "wd4": (1.0, [2, 2, 2, 2]),
}


# ═══════════════════════════════════════════════════════════════════════════
# BasicBlock and FMPResNet model (configurable normalization)
# ═══════════════════════════════════════════════════════════════════════════


def _make_norm(norm_type: str, num_features: int) -> nn.Module:
    """Create a normalization layer by type.

    Parameters
    ----------
    norm_type : str
        ``"bn"`` (BatchNorm2d), ``"gn"`` (GroupNorm), or ``"in"`` (InstanceNorm2d).
    num_features : int
        Number of channels / features.
    """
    if norm_type == "gn":
        num_groups = min(32, num_features)
        while num_features % num_groups != 0:
            num_groups //= 2
        return nn.GroupNorm(num_groups, num_features, affine=True)
    elif norm_type == "in":
        return nn.InstanceNorm2d(num_features, affine=True, track_running_stats=False)
    else:  # "bn" default
        return nn.BatchNorm2d(num_features, affine=True, track_running_stats=False)


class Scaler(nn.Module):
    """Width-compensation scaler (inspired by HeteroFL).

    Multiplies activations by ``1 / rate`` to restore the expected magnitude
    when a sub-model uses only a fraction *rate* of the full model's channels.
    Unlike HeteroFL's training-only variant, this scaler is always active
    because FMP deploys genuine sub-models at inference time.
    """

    def __init__(self, rate: float) -> None:
        super().__init__()
        self.rate = rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rate == 1.0:
            return x
        return x / self.rate

    def extra_repr(self) -> str:
        return f"rate={self.rate}"


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1,
                 scaler_rate: float = 1.0, norm_type: str = "bn") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, 3, stride=stride, padding=1, bias=False
        )
        self.in1 = _make_norm(norm_type, planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.in2 = _make_norm(norm_type, planes)
        self.scaler = Scaler(scaler_rate)

        self.downsample = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes * self.expansion, 1, stride=stride, bias=False
                ),
                _make_norm(norm_type, planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.in1(self.scaler(self.conv1(x))))
        out = self.in2(self.scaler(self.conv2(out)))
        out = out + self.downsample(x)
        return F.relu(out)


class FMPResNet(nn.Module):
    """ResNet variant with configurable per-stage width and depth."""

    def __init__(
        self,
        num_classes: int,
        stage_channels: List[int],
        stage_depths: List[int],
        strides: List[int] | None = None,
        in_channels: int = 3,
        scaler_rate: float = 1.0,
        norm_type: str = "bn",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.stage_channels = stage_channels
        self.stage_depths = stage_depths
        self.num_stages = len(stage_channels)
        self.scaler_rate = scaler_rate
        self.norm_type = norm_type
        if strides is None:
            strides = [1] + [2] * (self.num_stages - 1)
        self.strides = strides

        # Stem
        self.conv1 = nn.Conv2d(
            in_channels, stage_channels[0], 3, stride=1, padding=1, bias=False
        )
        self.in1 = _make_norm(norm_type, stage_channels[0])
        self.stem_scaler = Scaler(scaler_rate)

        # Build stages
        in_planes = stage_channels[0]
        for i in range(self.num_stages):
            layer = self._make_layer(
                in_planes, stage_channels[i], stage_depths[i], strides[i],
                scaler_rate=scaler_rate, norm_type=norm_type,
            )
            setattr(self, f"layer{i + 1}", layer)
            in_planes = stage_channels[i]

        # Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stage_channels[-1], num_classes)

    def _make_layer(
        self, in_planes: int, planes: int, num_blocks: int, stride: int,
        scaler_rate: float = 1.0, norm_type: str = "bn",
    ) -> nn.Sequential:
        layers = []
        layers.append(BasicBlock(in_planes, planes, stride, scaler_rate=scaler_rate, norm_type=norm_type))
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(planes, planes, 1, scaler_rate=scaler_rate, norm_type=norm_type))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.in1(self.stem_scaler(self.conv1(x))))
        for i in range(self.num_stages):
            stage = getattr(self, f"layer{i + 1}")
            for block in stage:
                out = block(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


# ═══════════════════════════════════════════════════════════════════════════
# Helpers: Flat layer indexing
# ═══════════════════════════════════════════════════════════════════════════


def _flat_layer_offset(stage_depths: List[int]) -> List[int]:
    """Return cumulative offset for each stage.

    E.g. depths=[3,4,6,3] → offsets=[0,3,7,13].
    Stage s layer b → flat_idx = offsets[s] + b.
    """
    offsets = [0]
    for d in stage_depths[:-1]:
        offsets.append(offsets[-1] + d)
    return offsets


def _has_downsample(stage_idx: int) -> bool:
    """Whether the first block of this stage needs a downsample shortcut.

    Stage 0 (layer1): stride=1, same channels → NO downsample
    Stages 1,2,3 (layer2,3,4): stride=2, channels change → YES
    """
    return stage_idx > 0


def _validate_resnet_mapping_g(block_size_G: int) -> None:
    if block_size_G not in LEGAL_RESNET_MAPPING_G:
        raise ValueError(
            f"Unsupported ResNet mapping G={block_size_G}. "
            f"Expected one of {LEGAL_RESNET_MAPPING_G}."
        )


def _validate_resnet_stage_idx(stage_idx: int) -> None:
    if not 0 <= stage_idx < NUM_STAGES:
        raise ValueError(
            f"stage_idx must be in [0, {NUM_STAGES - 1}], got {stage_idx}."
        )


def _expand_indices(indices: List[int], factor: int) -> List[int]:
    """Expand block indices by an integer factor and return them sorted."""
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}.")
    expanded: List[int] = []
    for idx in indices:
        start = idx * factor
        expanded.extend(range(start, start + factor))
    return sorted(expanded)


def _resnet_stage_idx_from_layer_idx(
    layer_idx: int,
    backbone_depths: Optional[List[int]] = None,
) -> int:
    """Map flat BasicBlock layer index back to stage index."""
    if layer_idx < 0:
        raise ValueError(f"layer_idx must be >= 0, got {layer_idx}.")
    depths = list(backbone_depths or LARGE_DEPTHS)
    offsets = _flat_layer_offset(depths)
    for stage_idx, start in enumerate(offsets):
        end = start + depths[stage_idx]
        if start <= layer_idx < end:
            return stage_idx
    raise ValueError(f"layer_idx {layer_idx} is out of range for ResNet-18.")


def _resnet_current_g_from_schema(schema: PoolSchema) -> int:
    """Infer the active ResNet G from the schema."""
    current_g = schema.get_pool_type("s0_conv1_same_w").dims[0].block_size
    if current_g is None:
        raise ValueError("ResNet schema must use blocked stage-0 channels.")
    return current_g


def _resnet_stage_base_slots_from_schema(schema: PoolSchema, stage_idx: int) -> int:
    """Return the stage-local channel budget encoded in the schema."""
    _validate_resnet_stage_idx(stage_idx)
    return int(schema.get_pool_type(f"s{stage_idx}_in1_w").dims[0].full_size)


def _resnet_backbone_depths_from_schema(schema: PoolSchema) -> List[int]:
    """Infer per-stage backbone depths from schema parameter names."""
    depths: List[int] = []
    for stage_idx in range(NUM_STAGES):
        prefix = f"layer{stage_idx + 1}."
        block_ids = set()
        for param_name in schema.param_map:
            if not param_name.startswith(prefix):
                continue
            parts = param_name.split(".", 2)
            if len(parts) >= 2 and parts[1].isdigit():
                block_ids.add(int(parts[1]))
        depths.append((max(block_ids) + 1) if block_ids else 0)
    return depths


def resnet_g_block_base_slot_range(
    block_idx: int,
    block_size_G: int,
    stage_base_slots: int = LARGE_WIDTHS[0],
) -> Tuple[int, int]:
    """Map a G-sized block index to its BASE_G=1 slot range within a stage.

    With multi-stage G the effective block size is derived from the stage:
      large_n_h = LARGE_WIDTHS[0] // block_size_G   (constant across stages)
      effective_g = stage_base_slots // large_n_h

    This keeps the function signature backward-compatible — callers do NOT
    need to pass a stage_idx.

    Parameters
    ----------
    block_idx : int
        Index of the block (0-based).
    block_size_G : int
        Base block granularity (stage 0 block size).
    stage_base_slots : int, optional
        Total number of base slots (channels) in the large variant for this stage.
        Default: LARGE_WIDTHS[0] = 64 (stage 0 / backward-compat).
        For stage s, pass RESNET_STAGE_BASE_SLOTS[s] = LARGE_WIDTHS[s].
    """
    _validate_resnet_mapping_g(block_size_G)
    large_n_h = LARGE_WIDTHS[0] // block_size_G
    effective_g = stage_base_slots // large_n_h
    n_g_blocks_total = large_n_h  # constant across all stages
    if not 0 <= block_idx < n_g_blocks_total:
        raise ValueError(
            f"block_idx must be in [0, {n_g_blocks_total - 1}], got {block_idx}."
        )
    start = block_idx * effective_g
    return start, start + effective_g


def resnet_stage_mapping_table(
    stage_idx: int,
    block_size_G: int,
    width_ratio: Optional[float] = None,
    *,
    stage_base_slots: Optional[int] = None,
    target_stage_channels: Optional[int] = None,
) -> Dict[str, Any]:
    """Return stage-local BASE_G=1 mapping primitives for ResNet.

    With multi-stage G, effective_g = stage_base_slots // LARGE_N_H, and all
    stages have the same number of pool blocks = LARGE_N_H.
    E.g. G=16, stage 1: effective_g=32, n_blocks=4; tiny (ratio=0.25) uses 1.
    """
    _validate_resnet_stage_idx(stage_idx)
    _validate_resnet_mapping_g(block_size_G)
    if stage_base_slots is None:
        stage_base_slots = RESNET_STAGE_BASE_SLOTS[stage_idx]
    stage_base_slots = int(stage_base_slots)
    if target_stage_channels is None:
        if width_ratio is None:
            raise ValueError("Either width_ratio or target_stage_channels must be set.")
        if width_ratio not in {0.25, 0.5, 0.75, 1.0}:
            raise ValueError(f"Unsupported width_ratio={width_ratio}.")
        target_stage_channels = int(round(float(width_ratio) * stage_base_slots))
    target_stage_channels = int(target_stage_channels)
    if target_stage_channels < 0 or target_stage_channels > stage_base_slots:
        raise ValueError(
            f"target_stage_channels must be in [0, {stage_base_slots}], got {target_stage_channels}."
        )

    large_n_h = LARGE_WIDTHS[0] // block_size_G
    effective_g = stage_base_slots // large_n_h
    if target_stage_channels % effective_g != 0:
        raise ValueError(
            f"target_stage_channels={target_stage_channels} must be divisible by "
            f"effective_g={effective_g} (block_size_G={block_size_G}, stage {stage_idx})."
        )

    n_g_blocks_total = large_n_h  # constant across all stages
    n_g_blocks_used = target_stage_channels // effective_g
    return {
        "stage_idx": stage_idx,
        "base_slot_count": stage_base_slots,
        "block_size_G": block_size_G,
        "width_ratio": width_ratio,
        "target_stage_channels": target_stage_channels,
        "n_g_blocks_total": n_g_blocks_total,
        "n_g_blocks_used": n_g_blocks_used,
        "channels_per_block": effective_g,  # varies per stage with multi-stage G
        "block_to_base_slot_range": {
            block_idx: resnet_g_block_base_slot_range(
                block_idx, block_size_G, stage_base_slots
            )
            for block_idx in range(n_g_blocks_total)
        },
    }


def _resnet_plan_blocks_to_schema_indices(
    block_indices: List[int],
    stage_meta: Dict[str, Any],
    schema_block_size_g: int,
) -> List[int]:
    """Translate selection-plan block indices into schema-local pool indices.

    With multi-stage G, the effective_g per stage may differ from
    schema_block_size_g. We derive the schema-level block size from the stage
    metadata to correctly map base-slot ranges to schema indices.
    """
    large_n_h = LARGE_WIDTHS[0] // schema_block_size_g
    stage_base_slots = stage_meta["base_slot_count"]
    # Schema-level block size for this stage = stage_base_slots / large_n_h
    schema_stage_block_size = stage_base_slots // large_n_h
    selected: List[int] = []
    for block_idx in block_indices:
        start, end = stage_meta["block_to_base_slot_range"][block_idx]
        selected.extend(range(start // schema_stage_block_size, end // schema_stage_block_size))
    return selected


# ═══════════════════════════════════════════════════════════════════════════
# Schema Builder
# ═══════════════════════════════════════════════════════════════════════════


def build_resnet_schema(
    num_classes: int = 10,
    backbone_widths: List[int] | None = None,
    backbone_depths: List[int] | None = None,
    block_size_G: int = G,
) -> PoolSchema:
    """Build the PoolSchema for ResNet.

    Creates pool types per stage (since channel widths differ).
    Each BasicBlock is a "layer" in the pool (flat indexing).

    Parameters
    ----------
    num_classes : int
        Number of classification classes.
    backbone_widths : list[int], optional
        Per-stage channel widths for the backbone. Default: LARGE_WIDTHS.
    backbone_depths : list[int], optional
        Per-stage depths for the backbone. Default: LARGE_DEPTHS.
    block_size_G : int, optional
        Block granularity (channels per block) in stage 0. Default: G (=16).
        Ablation values: 2, 4, 8, 16.

    Returns
    -------
    PoolSchema
    """
    _validate_resnet_mapping_g(block_size_G)
    if backbone_widths is None:
        backbone_widths = LARGE_WIDTHS
    if backbone_depths is None:
        backbone_depths = LARGE_DEPTHS

    total_layers = sum(backbone_depths)
    offsets = _flat_layer_offset(backbone_depths)

    pool_types: Dict[str, PoolTypeSpec] = {}
    param_map: Dict[str, ParamMapping] = {}

    # ---- Helpers for DimSpec ----
    # Multi-stage G: block_size = block_size_G * STAGE_SCALES[s].
    # n_blocks[s] = C_s / (block_size_G * sc_s) = LARGE_N_H = constant.
    # DimSpec.scale = 1; _client_blocks_per_dim is NOT used in the coupled path
    # (coupled assemble uses per-stage resnet_stage_mapping_table instead).
    def _ch_dim(stage_idx: int) -> DimSpec:
        """Channel dim for stage s (output channels). Multi-stage G scaling."""
        return DimSpec(
            ParamDim.HIDDEN,
            backbone_widths[stage_idx],
            block_size_G * STAGE_SCALES[stage_idx],
            scale=1,
        )

    def _prev_ch_dim(stage_idx: int) -> DimSpec:
        """Channel dim for the PREVIOUS stage (input channels for cross-stage conv)."""
        return DimSpec(
            ParamDim.HIDDEN,
            backbone_widths[stage_idx - 1],
            block_size_G * STAGE_SCALES[stage_idx - 1],
            scale=1,
        )

    # ---- Stem pool types (non-layered) ----
    # conv1: [C0, 3, 3, 3]
    pool_types["stem_conv_w"] = PoolTypeSpec(
        name="stem_conv_w",
        dims=[
            _ch_dim(0),
            DimSpec(ParamDim.FIXED, IN_CHANNELS, None),
            DimSpec(ParamDim.FIXED, 3, None),
            DimSpec(ParamDim.FIXED, 3, None),
        ],
        is_layered=False,
    )
    # in1 (BatchNorm2d, no running stats): weight and bias — both [C0]
    for suffix in ["w", "b"]:
        name = f"stem_in_{suffix}"
        pool_types[name] = PoolTypeSpec(
            name=name,
            dims=[_ch_dim(0)],
            is_layered=False,
        )

    param_map["conv1.weight"] = ParamMapping("stem_conv_w", None)
    param_map["in1.weight"] = ParamMapping("stem_in_w", None)
    param_map["in1.bias"] = ParamMapping("stem_in_b", None)

    # ---- Per-stage, per-block pool types ----
    for s in range(NUM_STAGES):
        # Intra-stage conv1/conv2: [C_s, C_s, 3, 3]
        # Multi-stage G: block_size = block_size_G * STAGE_SCALES[s], n_blocks = LARGE_N_H.
        for sub in ["conv1", "conv2"]:
            pt_name = f"s{s}_{sub}_same_w"
            pool_types[pt_name] = PoolTypeSpec(
                name=pt_name,
                dims=[
                    _ch_dim(s),
                    _ch_dim(s),
                    DimSpec(ParamDim.FIXED, 3, None),
                    DimSpec(ParamDim.FIXED, 3, None),
                ],
                is_layered=True,
            )

        # BN (no running stats) params: [C_s]  (separate pool types for in1 and in2)
        for norm in ["in1", "in2"]:
            for suffix in ["w", "b"]:
                pt_name = f"s{s}_{norm}_{suffix}"
                pool_types[pt_name] = PoolTypeSpec(
                    name=pt_name,
                    dims=[_ch_dim(s)],
                    is_layered=True,
                )

        # Cross-stage types (stages 1,2,3 — first block only)
        if _has_downsample(s):
            # First block conv1: [C_s, C_{s-1}, 3, 3]
            pt_name = f"s{s}_cross_conv1_w"
            pool_types[pt_name] = PoolTypeSpec(
                name=pt_name,
                dims=[
                    _ch_dim(s),
                    _prev_ch_dim(s),
                    DimSpec(ParamDim.FIXED, 3, None),
                    DimSpec(ParamDim.FIXED, 3, None),
                ],
                is_layered=True,
            )

            # Downsample conv: [C_s, C_{s-1}, 1, 1]
            pt_name = f"s{s}_ds_conv_w"
            pool_types[pt_name] = PoolTypeSpec(
                name=pt_name,
                dims=[
                    _ch_dim(s),
                    _prev_ch_dim(s),
                    DimSpec(ParamDim.FIXED, 1, None),
                    DimSpec(ParamDim.FIXED, 1, None),
                ],
                is_layered=True,
            )

            # Downsample BN (no running stats): [C_s]
            for suffix in ["w", "b"]:
                pt_name = f"s{s}_ds_in_{suffix}"
                pool_types[pt_name] = PoolTypeSpec(
                    name=pt_name,
                    dims=[_ch_dim(s)],
                    is_layered=True,
                )

        # ---- Build param_map for each BasicBlock in this stage ----
        for b in range(backbone_depths[s]):
            flat_idx = offsets[s] + b
            prefix = f"layer{s + 1}.{b}"

            is_first_block = b == 0
            has_ds = is_first_block and _has_downsample(s)

            # conv1: first block of stages 1+ uses cross-stage, others same-stage
            if is_first_block and _has_downsample(s):
                param_map[f"{prefix}.conv1.weight"] = ParamMapping(
                    f"s{s}_cross_conv1_w", flat_idx
                )
            else:
                param_map[f"{prefix}.conv1.weight"] = ParamMapping(
                    f"s{s}_conv1_same_w", flat_idx
                )

            # in1 (BatchNorm2d, no running stats): [C_s]
            param_map[f"{prefix}.in1.weight"] = ParamMapping(f"s{s}_in1_w", flat_idx)
            param_map[f"{prefix}.in1.bias"] = ParamMapping(f"s{s}_in1_b", flat_idx)

            # conv2: always same-stage [C_s, C_s, 3, 3]
            param_map[f"{prefix}.conv2.weight"] = ParamMapping(
                f"s{s}_conv2_same_w", flat_idx
            )

            # in2 (BatchNorm2d, no running stats): [C_s]
            param_map[f"{prefix}.in2.weight"] = ParamMapping(f"s{s}_in2_w", flat_idx)
            param_map[f"{prefix}.in2.bias"] = ParamMapping(f"s{s}_in2_b", flat_idx)

            # Downsample (only first block of stages 1,2,3)
            if has_ds:
                param_map[f"{prefix}.downsample.0.weight"] = ParamMapping(
                    f"s{s}_ds_conv_w", flat_idx
                )
                param_map[f"{prefix}.downsample.1.weight"] = ParamMapping(
                    f"s{s}_ds_in_w", flat_idx
                )
                param_map[f"{prefix}.downsample.1.bias"] = ParamMapping(
                    f"s{s}_ds_in_b", flat_idx
                )

    # ---- Head (non-layered) ----
    pool_types["head_w"] = PoolTypeSpec(
        name="head_w",
        dims=[
            DimSpec(ParamDim.FIXED, num_classes, None),
            _ch_dim(NUM_STAGES - 1),
        ],
        is_layered=False,
    )
    pool_types["head_b"] = PoolTypeSpec(
        name="head_b",
        dims=[DimSpec(ParamDim.FIXED, num_classes, None)],
        is_layered=False,
    )
    param_map["fc.weight"] = ParamMapping("head_w", None)
    param_map["fc.bias"] = ParamMapping("head_b", None)

    return PoolSchema(
        pool_types=pool_types,
        param_map=param_map,
        n_layers=total_layers,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Backbone & Sub-model Builders
# ═══════════════════════════════════════════════════════════════════════════


def build_resnet_backbone(
    num_classes: int = 10,
    in_channels: int = IN_CHANNELS,
    norm_type: str = "bn",
) -> FMPResNet:
    """Build the backbone ResNet (largest variant).

    Always uses LARGE_WIDTHS and LARGE_DEPTHS.
    """
    return FMPResNet(
        num_classes=num_classes,
        stage_channels=LARGE_WIDTHS,
        stage_depths=LARGE_DEPTHS,
        in_channels=in_channels,
        norm_type=norm_type,
    )


def build_resnet_submodel(
    num_classes: int,
    spec: ClientSpec,
    in_channels: int = IN_CHANNELS,
    block_size_G: int = G,
    scaler_rate: float = 1.0,
    norm_type: str = "bn",
) -> FMPResNet:
    """Build a sub-ResNet matching a ClientSpec.

    Parameters
    ----------
    num_classes : int
        Number of classes.
    spec : ClientSpec
        Client requirements. n_h = number of channel blocks in stage 1.
        n_layers is not used directly; instead, ``resnet_stage_depths``
        on the spec determines per-stage depths.
    block_size_G : int, optional
        Block granularity used when building the pool schema. Default: G (=16).
        Must match the value used in ``build_resnet_schema``.
    scaler_rate : float, optional
        Width-compensation scaler rate. Activations are divided by this value
        to restore magnitude when using narrower sub-models. Typically set to
        ``spec.width_ratio``. Default: 1.0 (no scaling).

    Returns
    -------
    FMPResNet
    """
    _validate_resnet_mapping_g(block_size_G)
    stage_channels = [int(round(spec.width_ratio * width)) for width in LARGE_WIDTHS]
    stage_depths = spec.resnet_stage_depths
    return FMPResNet(
        num_classes=num_classes,
        stage_channels=stage_channels,
        stage_depths=stage_depths,
        in_channels=in_channels,
        scaler_rate=scaler_rate,
        norm_type=norm_type,
    )


def resnet_variant_spec(
    variant: str,
    num_classes: int = 10,
    block_size_G: int = G,
) -> ClientSpec:
    """Return a ClientSpec for a named ResNet variant.

    Parameters
    ----------
    variant : str
        One of: tiny, small, base, large.
    block_size_G : int, optional
        Block granularity (channels per block) used in the pool schema.
        Default: G (=16). The tier width ratios {1/4, 1/2, 3/4, 1} are
        preserved regardless of block_size_G; only n_h changes accordingly.

    Returns
    -------
    ClientSpec
    """
    _validate_resnet_mapping_g(block_size_G)
    variant = variant.lower().strip()
    if variant not in RESNET_VARIANT_SPECS:
        raise ValueError(
            f"Unknown ResNet variant {variant!r}. "
            f"Choose from {list(RESNET_VARIANT_SPECS.keys())}"
        )
    width_ratio, stage_depths = RESNET_VARIANT_SPECS[variant]
    n_h = math.floor(width_ratio * LARGE_WIDTHS[0] / block_size_G)
    n_layers = sum(stage_depths)
    stage_channels = [int(round(width_ratio * w)) for w in LARGE_WIDTHS]

    return ClientSpec(
        n_h=n_h,
        n_i=n_h,  # not used for ResNet, set to n_h for compatibility
        n_layers=n_layers,
        width_ratio=width_ratio,
        depth=n_layers,
        num_labels=num_classes,
        resnet_stage_depths=stage_depths,
        resnet_stage_channels=stage_channels,
    )


def _vectorized_normalized_block_l2_scores(
    blocks: List[torch.Tensor],
    norm_ord: int = 2,
) -> torch.Tensor:
    """Compute per-block saliency: ||block||_p / sqrt(numel).

    Parameters
    ----------
    norm_ord : int
        Norm order: 1 for L1, 2 for L2. Default: 2.

    When G=1 each block is a scalar, so saliency = |value| (Eq.1 special case,
    identical for L1 and L2).
    """
    if not blocks:
        return torch.empty(0, dtype=torch.float32)

    numel = blocks[0].numel()

    # --- G=1 fast path: each block is a single scalar -------------------
    if numel == 1:
        if blocks[0].is_cuda:
            return torch.stack(blocks).float().abs().flatten()
        return torch.tensor(
            [b.item() for b in blocks], dtype=torch.float32
        ).abs()

    first_shape = blocks[0].shape
    if any(block.shape != first_shape for block in blocks[1:]):
        raise ValueError("All blocks must share the same shape for vectorized scoring.")

    stacked = torch.stack(blocks, dim=0).float()

    use_cuda = torch.cuda.is_available() and len(blocks) * numel > 4096
    if use_cuda:
        stacked = stacked.cuda()

    flat = stacked.reshape(stacked.shape[0], -1)
    denom = math.sqrt(float(max(numel, 1)))
    scores = torch.linalg.vector_norm(flat, ord=norm_ord, dim=1) / denom

    if use_cuda:
        scores = scores.cpu()
    return scores


def set_resnet_block_importance(
    pool_wrapper: "ResNetBlockPoolWrapper",
    selector: BlockSelector,
    context_prefix: str = "resnet_coupled",
    norm_ord: int = 2,
) -> None:
    """Register fixed-schema block importance with a selector if supported.

    Parameters
    ----------
    norm_ord : int
        Norm order for block saliency: 1 (L1) or 2 (L2). Default: 2.
    """
    set_scores = getattr(selector, "set_block_importance", None)
    if not callable(set_scores):
        return

    pool = pool_wrapper.pool
    schema_current_g = _resnet_current_g_from_schema(pool.schema)
    use_fixed_g_blocks = isinstance(selector, FixedImportanceSelector)

    def _selector_scores(base_scores: List[float], stage_idx: int) -> List[float]:
        if not use_fixed_g_blocks:
            return list(base_scores)
        channels_per_block = schema_current_g * STAGE_SCALES[stage_idx]
        grouped: List[float] = []
        for start in range(0, len(base_scores), channels_per_block):
            chunk = base_scores[start : start + channels_per_block]
            grouped.append(sum(chunk) / len(chunk))
        return grouped

    def _collect_layered_1d(
        pt_name: str, stage_base_slots: int
    ) -> Dict[int, List[float]]:
        """Collect per-(layer, base_slot) scores for a 1D layered pool type.

        Keys: (layer_idx, slot_idx).

        Uses tensor fast path when available: computes block L2 norms
        directly on the contiguous tensor without Python loops.
        """
        if pt_name not in pool.pools:
            return {}

        # --- Tensor fast path ---
        if pool._tensor_pools_built and pt_name in pool._tensor_pools:
            tensor = pool._tensor_pools[pt_name]  # (n_layers, n_blocks, block_size)
            # Compute L2 norm per block / sqrt(numel)
            numel = tensor.shape[-1]  # block_size
            flat = tensor.float().reshape(tensor.shape[0], tensor.shape[1], -1)
            denom = math.sqrt(float(max(numel, 1)))
            scores = torch.linalg.vector_norm(flat, ord=norm_ord, dim=-1) / denom
            # scores shape: (n_layers, n_blocks)

            result: Dict[int, List[float]] = {}
            n_layers_t = scores.shape[0]
            n_blocks = scores.shape[1]
            for layer_idx in range(n_layers_t):
                raw_dict: Dict[int, List[float]] = {}
                for slot_idx in range(n_blocks):
                    score_val = scores[layer_idx, slot_idx].item()
                    start, end = resnet_g_block_base_slot_range(
                        slot_idx, schema_current_g, stage_base_slots
                    )
                    for base_slot in range(start, end):
                        raw_dict.setdefault(base_slot, []).append(score_val)
                base_scores: List[float] = []
                for base_slot in range(stage_base_slots):
                    vals = raw_dict.get(base_slot, [])
                    base_scores.append(sum(vals) / len(vals) if vals else 0.0)
                result[layer_idx] = base_scores
            return result

        # --- Legacy dict path ---
        raw: Dict[int, Dict[int, List[float]]] = {}
        items = list(pool.pools[pt_name].items())
        scores_t = (
            _vectorized_normalized_block_l2_scores([block for _, block in items], norm_ord=norm_ord)
            .detach()
            .cpu()
        )
        for idx, (key, _) in enumerate(items):
            layer_idx = int(key[0])
            slot_idx = int(key[1])
            score = scores_t[idx].item()
            start, end = resnet_g_block_base_slot_range(
                slot_idx, schema_current_g, stage_base_slots
            )
            slot_scores = raw.setdefault(layer_idx, {})
            for base_slot in range(start, end):
                slot_scores.setdefault(base_slot, []).append(score)

        result_legacy: Dict[int, List[float]] = {}
        for layer_idx, slot_scores in raw.items():
            base_scores_l: List[float] = []
            for base_slot in range(stage_base_slots):
                vals = slot_scores.get(base_slot, [])
                base_scores_l.append(sum(vals) / len(vals) if vals else 0.0)
            result_legacy[layer_idx] = base_scores_l
        return result_legacy

    def _collect_layered_2d(
        pt_name: str, out_base_slots: int
    ) -> Dict[int, List[float]]:
        """Collect per-(layer, output_base_slot) scores for a 2D layered pool type.

        Keys: (layer_idx, out_idx, in_idx, ...) — the first HIDDEN dim (out_idx)
        is the output channel dimension used for block selection. Scores are
        aggregated (averaged) across the input dimension (in_idx) for each
        (layer_idx, out_idx) pair.

        Uses tensor fast path when available.
        """
        if pt_name not in pool.pools:
            return {}

        # --- Tensor fast path ---
        if pool._tensor_pools_built and pt_name in pool._tensor_pools:
            tensor = pool._tensor_pools[pt_name]
            # Shape: (n_layers, n_out, n_in, ..., bs_out, bs_in, ...)
            # Grid dims: [0]=layers, [1]=out_blocks, [2]=in_blocks, ...
            # Block dims: following grid dims
            pt_spec = pool.schema.pool_types[pt_name]
            ndim_grid = 1 + len(pt_spec.n_blocks_per_dim)  # layered
            n_layers_t = tensor.shape[0]
            n_out = tensor.shape[1]

            # Flatten block dims and compute L2 norm per block
            grid_shape = tensor.shape[:ndim_grid]
            block_numel = tensor[tuple([0] * ndim_grid)].numel()
            flat = tensor.float().reshape(*grid_shape, -1)
            denom = math.sqrt(float(max(block_numel, 1)))
            # scores shape: (*grid_shape) = (n_layers, n_out, n_in, ...)
            scores = torch.linalg.vector_norm(flat, ord=norm_ord, dim=-1) / denom

            # Average across all dims except layers and out (dim 0 and 1)
            # Reduce dims 2, 3, ... by averaging
            while scores.dim() > 2:
                scores = scores.mean(dim=2)
            # scores shape: (n_layers, n_out)

            result: Dict[int, List[float]] = {}
            for layer_idx in range(n_layers_t):
                raw_dict: Dict[int, List[float]] = {}
                for out_idx in range(n_out):
                    score_val = scores[layer_idx, out_idx].item()
                    start, end = resnet_g_block_base_slot_range(
                        out_idx, schema_current_g, out_base_slots
                    )
                    for base_slot in range(start, end):
                        raw_dict.setdefault(base_slot, []).append(score_val)
                base_scores: List[float] = []
                for base_slot in range(out_base_slots):
                    vals = raw_dict.get(base_slot, [])
                    base_scores.append(sum(vals) / len(vals) if vals else 0.0)
                result[layer_idx] = base_scores
            return result

        # --- Legacy dict path ---
        raw: Dict[int, Dict[int, List[float]]] = {}
        items = list(pool.pools[pt_name].items())
        scores_t = (
            _vectorized_normalized_block_l2_scores([block for _, block in items], norm_ord=norm_ord)
            .detach()
            .cpu()
        )
        for idx, (key, _) in enumerate(items):
            layer_idx = int(key[0])
            out_idx = int(key[1])
            score = scores_t[idx].item()
            start, end = resnet_g_block_base_slot_range(
                out_idx, schema_current_g, out_base_slots
            )
            slot_scores = raw.setdefault(layer_idx, {})
            for base_slot in range(start, end):
                slot_scores.setdefault(base_slot, []).append(score)

        result_legacy: Dict[int, List[float]] = {}
        for layer_idx, slot_scores in raw.items():
            base_scores_l: List[float] = []
            for base_slot in range(out_base_slots):
                vals = slot_scores.get(base_slot, [])
                base_scores_l.append(sum(vals) / len(vals) if vals else 0.0)
            result_legacy[layer_idx] = base_scores_l
        return result_legacy

    def _collect_nonlayered_1d(pt_name: str, base_slots: int) -> List[float]:
        """Collect per-base_slot scores for a non-layered 1D pool type.

        Keys: (slot_idx,). Uses tensor fast path when available.
        """
        if pt_name not in pool.pools:
            return []

        # --- Tensor fast path ---
        if pool._tensor_pools_built and pt_name in pool._tensor_pools:
            tensor = pool._tensor_pools[pt_name]  # (n_blocks, block_size)
            numel = tensor.shape[-1]
            flat = tensor.float().reshape(tensor.shape[0], -1)
            denom = math.sqrt(float(max(numel, 1)))
            scores = torch.linalg.vector_norm(flat, ord=norm_ord, dim=-1) / denom
            n_blocks = scores.shape[0]
            raw: Dict[int, List[float]] = {}
            for slot_idx in range(n_blocks):
                score_val = scores[slot_idx].item()
                start, end = resnet_g_block_base_slot_range(
                    slot_idx, schema_current_g, base_slots
                )
                for base_slot in range(start, end):
                    raw.setdefault(base_slot, []).append(score_val)
            result: List[float] = []
            for base_slot in range(base_slots):
                vals = raw.get(base_slot, [])
                result.append(sum(vals) / len(vals) if vals else 0.0)
            return result

        # --- Legacy dict path ---
        raw_l: Dict[int, List[float]] = {}
        items = list(pool.pools[pt_name].items())
        scores_t = (
            _vectorized_normalized_block_l2_scores([block for _, block in items], norm_ord=norm_ord)
            .detach()
            .cpu()
        )
        for idx, (key, _) in enumerate(items):
            slot_idx = int(key[0])
            score = scores_t[idx].item()
            start, end = resnet_g_block_base_slot_range(
                slot_idx, schema_current_g, base_slots
            )
            for base_slot in range(start, end):
                raw_l.setdefault(base_slot, []).append(score)
        result_l: List[float] = []
        for base_slot in range(base_slots):
            vals = raw_l.get(base_slot, [])
            result_l.append(sum(vals) / len(vals) if vals else 0.0)
        return result_l

    def _collect_nonlayered_2d(pt_name: str, out_base_slots: int) -> List[float]:
        """Collect per-output_base_slot scores for a non-layered 2D pool type.

        Keys: (out_idx, in_idx, ...) — scores averaged across input dim.
        Uses tensor fast path when available.
        """
        if pt_name not in pool.pools:
            return []

        # --- Tensor fast path ---
        if pool._tensor_pools_built and pt_name in pool._tensor_pools:
            tensor = pool._tensor_pools[pt_name]
            pt_spec = pool.schema.pool_types[pt_name]
            ndim_grid = len(pt_spec.n_blocks_per_dim)
            n_out = tensor.shape[0]
            block_numel = tensor[tuple([0] * ndim_grid)].numel()
            flat = tensor.float().reshape(*tensor.shape[:ndim_grid], -1)
            denom = math.sqrt(float(max(block_numel, 1)))
            scores = torch.linalg.vector_norm(flat, ord=norm_ord, dim=-1) / denom
            # Average across all dims except out (dim 0)
            while scores.dim() > 1:
                scores = scores.mean(dim=1)
            raw: Dict[int, List[float]] = {}
            for out_idx in range(n_out):
                score_val = scores[out_idx].item()
                start, end = resnet_g_block_base_slot_range(
                    out_idx, schema_current_g, out_base_slots
                )
                for base_slot in range(start, end):
                    raw.setdefault(base_slot, []).append(score_val)
            result: List[float] = []
            for base_slot in range(out_base_slots):
                vals = raw.get(base_slot, [])
                result.append(sum(vals) / len(vals) if vals else 0.0)
            return result

        # --- Legacy dict path ---
        raw_l: Dict[int, List[float]] = {}
        items = list(pool.pools[pt_name].items())
        scores_t = (
            _vectorized_normalized_block_l2_scores([block for _, block in items], norm_ord=norm_ord)
            .detach()
            .cpu()
        )
        for idx, (key, _) in enumerate(items):
            out_idx = int(key[0])
            score = scores_t[idx].item()
            start, end = resnet_g_block_base_slot_range(
                out_idx, schema_current_g, out_base_slots
            )
            for base_slot in range(start, end):
                raw_l.setdefault(base_slot, []).append(score)
        result_l: List[float] = []
        for base_slot in range(out_base_slots):
            vals = raw_l.get(base_slot, [])
            result_l.append(sum(vals) / len(vals) if vals else 0.0)
        return result_l

    def _is_2d_pool_type(pt_name: str) -> bool:
        """Check if a pool type has 2+ blocked HIDDEN dims (i.e. is a conv weight)."""
        if pt_name not in pool.schema.pool_types:
            return False
        pt_spec = pool.schema.get_pool_type(pt_name)
        blocked_hidden = sum(
            1
            for d in pt_spec.dims
            if d.role == ParamDim.HIDDEN and d.block_size is not None
        )
        return blocked_hidden >= 2

    def _average_score_dicts(
        score_dicts: List[Dict[int, List[float]]], n_base_slots: int
    ) -> Dict[int, List[float]]:
        """Average per-(layer, base_slot) scores across multiple pool types.

        Each input dict maps layer_idx -> list of base_slot scores.
        Returns the element-wise average across all input dicts.
        """
        if not score_dicts:
            return {}
        # Collect all layer indices
        all_layers: set = set()
        for sd in score_dicts:
            all_layers.update(sd.keys())
        result: Dict[int, List[float]] = {}
        for layer_idx in sorted(all_layers):
            present = [sd[layer_idx] for sd in score_dicts if layer_idx in sd]
            if present:
                t = torch.tensor(present, dtype=torch.float32)
                result[layer_idx] = t.mean(dim=0).tolist()
        return result

    def _average_score_lists(
        score_lists: List[List[float]], n_base_slots: int
    ) -> List[float]:
        """Average per-base_slot scores across multiple pool types (non-layered)."""
        if not score_lists:
            return [0.0] * n_base_slots
        t = torch.tensor(score_lists, dtype=torch.float32)  # (n_lists, n_base_slots)
        return t.mean(dim=0).tolist()

    # ------------------------------------------------------------------
    # Stage-level block importance (all coupled types per BasicBlock)
    # ------------------------------------------------------------------
    backbone_depths = _resnet_backbone_depths_from_schema(pool.schema)
    offsets = _flat_layer_offset(backbone_depths)

    for stage_idx in range(NUM_STAGES):
        stage_base_slots = _resnet_stage_base_slots_from_schema(pool.schema, stage_idx)

        # 1D pool types in this stage (norm weight/bias)
        stage_1d_types = [
            f"s{stage_idx}_in1_w",
            f"s{stage_idx}_in1_b",
            f"s{stage_idx}_in2_w",
            f"s{stage_idx}_in2_b",
        ]
        # 2D pool types in this stage (conv weights)
        stage_2d_types = [
            f"s{stage_idx}_conv1_same_w",
            f"s{stage_idx}_conv2_same_w",
        ]
        # Cross-stage and downsample types (stages 1-3, first layer only)
        cross_2d_types: List[str] = []
        ds_1d_types: List[str] = []
        ds_2d_types: List[str] = []
        if _has_downsample(stage_idx):
            cross_2d_types.append(f"s{stage_idx}_cross_conv1_w")
            ds_2d_types.append(f"s{stage_idx}_ds_conv_w")
            ds_1d_types.extend(
                [
                    f"s{stage_idx}_ds_in_w",
                    f"s{stage_idx}_ds_in_b",
                ]
            )

        # Collect scores from all regular types (present in all layers)
        all_regular_scores: List[Dict[int, List[float]]] = []
        for pt_name in stage_1d_types:
            scores_dict = _collect_layered_1d(pt_name, stage_base_slots)
            if scores_dict:
                all_regular_scores.append(scores_dict)
        for pt_name in stage_2d_types:
            scores_dict = _collect_layered_2d(pt_name, stage_base_slots)
            if scores_dict:
                all_regular_scores.append(scores_dict)

        # Collect scores from cross-stage/downsample types (first layer only)
        first_layer_extra: List[Dict[int, List[float]]] = []
        for pt_name in cross_2d_types:
            scores_dict = _collect_layered_2d(pt_name, stage_base_slots)
            if scores_dict:
                first_layer_extra.append(scores_dict)
        for pt_name in ds_2d_types:
            scores_dict = _collect_layered_2d(pt_name, stage_base_slots)
            if scores_dict:
                first_layer_extra.append(scores_dict)
        for pt_name in ds_1d_types:
            scores_dict = _collect_layered_1d(pt_name, stage_base_slots)
            if scores_dict:
                first_layer_extra.append(scores_dict)

        # Merge: for each layer, average across all applicable pool types
        first_flat_idx = offsets[stage_idx]  # flat index of first layer in stage
        last_flat_idx = first_flat_idx + backbone_depths[stage_idx] - 1
        all_layers_in_stage = set()
        for sd in all_regular_scores:
            all_layers_in_stage.update(sd.keys())
        for sd in first_layer_extra:
            all_layers_in_stage.update(sd.keys())
        # Filter to only layers that belong to this stage (tensor pools
        # have slots for ALL layers, but only this stage's layers have
        # meaningful parameter values).
        all_layers_in_stage = {
            l for l in all_layers_in_stage
            if first_flat_idx <= l <= last_flat_idx
        }

        for layer_idx in sorted(all_layers_in_stage):
            # Gather all score lists for this layer
            layer_score_lists: List[List[float]] = []
            for sd in all_regular_scores:
                if layer_idx in sd:
                    layer_score_lists.append(sd[layer_idx])
            # Add cross-stage/ds scores only for the first layer of the stage
            if layer_idx == first_flat_idx:
                for sd in first_layer_extra:
                    if layer_idx in sd:
                        layer_score_lists.append(sd[layer_idx])
            if layer_score_lists:
                avg = _average_score_lists(layer_score_lists, stage_base_slots)
                set_scores(
                    f"{context_prefix}:layer{layer_idx}",
                    _selector_scores(avg, stage_idx),
                )

    # ------------------------------------------------------------------
    # Stem importance (average across stem_conv_w, stem_in_w, stem_in_b)
    # ------------------------------------------------------------------
    stem_base_slots = int(pool.schema.get_pool_type("stem_in_w").dims[0].full_size)
    stem_type_scores: List[List[float]] = []
    for pt_name in ["stem_conv_w", "stem_in_w", "stem_in_b"]:
        if pt_name not in pool.pools:
            continue
        if _is_2d_pool_type(pt_name):
            sl = _collect_nonlayered_2d(pt_name, stem_base_slots)
        else:
            sl = _collect_nonlayered_1d(pt_name, stem_base_slots)
        if sl:
            stem_type_scores.append(sl)
    if stem_type_scores:
        stem_avg = _average_score_lists(stem_type_scores, stem_base_slots)
        set_scores(f"{context_prefix}:stem", _selector_scores(stem_avg, 0))

    # ------------------------------------------------------------------
    # Head importance (average all last-stage types across layers, then
    # average across pool types; also include head_w output-dim scores)
    # ------------------------------------------------------------------
    head_stage_idx = NUM_STAGES - 1
    head_base_slots = _resnet_stage_base_slots_from_schema(pool.schema, head_stage_idx)

    # Collect scores from all last-stage pool types (layered)
    head_1d_types = [
        f"s{head_stage_idx}_in1_w",
        f"s{head_stage_idx}_in1_b",
        f"s{head_stage_idx}_in2_w",
        f"s{head_stage_idx}_in2_b",
    ]
    head_2d_types = [
        f"s{head_stage_idx}_conv1_same_w",
        f"s{head_stage_idx}_conv2_same_w",
    ]
    if _has_downsample(head_stage_idx):
        head_2d_types.append(f"s{head_stage_idx}_cross_conv1_w")
        head_2d_types.append(f"s{head_stage_idx}_ds_conv_w")
        head_1d_types.extend(
            [
                f"s{head_stage_idx}_ds_in_w",
                f"s{head_stage_idx}_ds_in_b",
            ]
        )

    all_head_layered: List[Dict[int, List[float]]] = []
    for pt_name in head_1d_types:
        sd = _collect_layered_1d(pt_name, head_base_slots)
        if sd:
            all_head_layered.append(sd)
    for pt_name in head_2d_types:
        sd = _collect_layered_2d(pt_name, head_base_slots)
        if sd:
            all_head_layered.append(sd)

    # Average across pool types, then across layers
    head_merged = _average_score_dicts(all_head_layered, head_base_slots)
    if head_merged:
        avg_scores = [0.0] * head_base_slots
        for scores in head_merged.values():
            for idx, value in enumerate(scores):
                avg_scores[idx] += value
        n_layers_in_head = max(len(head_merged), 1)
        head_from_stages = [v / n_layers_in_head for v in avg_scores]

        # Also include the head_w (fc weight) output-dim contribution.
        # head_w dims: [FIXED(num_classes), HIDDEN(C_last)] — second dim
        # is the channel dim. Since first dim is FIXED (n_blocks=1), keys
        # are (0, col_idx) and col_idx IS the channel-slot index.
        # (head_b is [FIXED(num_classes)] — only 1 block, no channel info,
        # so it does not contribute to per-channel-slot importance.)
        head_w_channel_scores: List[float] = []
        if "head_w" in pool.pools:
            raw_hw: Dict[int, List[float]] = {}
            items = list(pool.pools["head_w"].items())
            scores_t = (
                _vectorized_normalized_block_l2_scores([block for _, block in items], norm_ord=norm_ord)
                .detach()
                .cpu()
            )
            for idx, (key, _) in enumerate(items):
                score = scores_t[idx].item()
                col_idx = int(key[-1])  # last blocked-HIDDEN dim
                start, end = resnet_g_block_base_slot_range(
                    col_idx, schema_current_g, head_base_slots
                )
                for bs in range(start, end):
                    raw_hw.setdefault(bs, []).append(score)
            for bs in range(head_base_slots):
                vals = raw_hw.get(bs, [])
                head_w_channel_scores.append(sum(vals) / len(vals) if vals else 0.0)

        # Combine stage-based and head_w scores
        parts: List[List[float]] = [head_from_stages]
        if head_w_channel_scores:
            parts.append(head_w_channel_scores)
        head_final = _average_score_lists(parts, head_base_slots)
        set_scores(
            f"{context_prefix}:head",
            _selector_scores(head_final, head_stage_idx),
        )


def set_resnet_block_importance_delta(
    pool_wrapper: "ResNetBlockPoolWrapper",
    selector: BlockSelector,
    prev_snapshot: Dict[str, torch.Tensor],
    context_prefix: str = "resnet_coupled",
    norm_ord: int = 2,
) -> None:
    """Delta-based importance: ||w_new - w_old||_p / sqrt(d).

    Same structure as set_resnet_block_importance, but computes importance
    from the aggregation delta rather than the absolute weight magnitude.
    Uses tensor fast path for performance.

    Parameters
    ----------
    prev_snapshot : dict
        Pool snapshot taken BEFORE aggregation.
        Format: {pool_type_name: Tensor} (contiguous tensor clones).
    norm_ord : int
        Norm order: 1 (L1) or 2 (L2). Default: 2.
    """
    set_scores = getattr(selector, "set_block_importance", None)
    if not callable(set_scores):
        return

    pool = pool_wrapper.pool

    if not pool._tensor_pools_built:
        set_resnet_block_importance(pool_wrapper, selector,
                                    context_prefix=context_prefix, norm_ord=norm_ord)
        return

    saved_tensors: Dict[str, torch.Tensor] = {}
    for pt_name, current_tensor in pool._tensor_pools.items():
        if pt_name in prev_snapshot:
            saved_tensors[pt_name] = current_tensor
            pool._tensor_pools[pt_name] = current_tensor.float() - prev_snapshot[pt_name].float()

    try:
        set_resnet_block_importance(pool_wrapper, selector,
                                    context_prefix=context_prefix, norm_ord=norm_ord)
    finally:
        for pt_name, orig_tensor in saved_tensors.items():
            pool._tensor_pools[pt_name] = orig_tensor


def snapshot_pool_state(
    pool_wrapper: "ResNetBlockPoolWrapper",
) -> Dict[str, torch.Tensor]:
    """Take a snapshot of current pool tensor values (for delta-based importance).

    Returns {pool_type_name: Tensor_clone} using the contiguous tensor pools
    for fast clone. Falls back to empty dict if tensor pools are not built.
    """
    pool = pool_wrapper.pool
    if not pool._tensor_pools_built:
        return {}
    return {
        pt_name: tensor.clone()
        for pt_name, tensor in pool._tensor_pools.items()
    }


def set_adaptive_g_importance(
    pool_wrapper: "ResNetBlockPoolWrapper",
    selector: AdaptiveGNormSelectorS1,
    context_prefix: str = "resnet_coupled",
) -> None:
    """Register base-slot importance with the adaptive current-G selector."""
    if not isinstance(selector, AdaptiveGNormSelectorS1):
        return
    set_resnet_block_importance(pool_wrapper, selector, context_prefix=context_prefix)


# NOTE: test-only helper, not used in main pipeline
def set_fixed_selector_importance(
    pool_wrapper: "ResNetBlockPoolWrapper",
    selector: FixedImportanceSelector,
    context_prefix: str = "resnet_coupled",
) -> None:
    """Register fixed-`G` importance with the non-adaptive selector."""
    if not isinstance(selector, FixedImportanceSelector):
        return
    set_resnet_block_importance(pool_wrapper, selector, context_prefix=context_prefix)


# ═══════════════════════════════════════════════════════════════════════════
# ResNet Block Pool Wrapper
# ═══════════════════════════════════════════════════════════════════════════


class ResNetBlockPoolWrapper:
    """Wrapper around BlockPool for ResNet.

    Handles:
    - Custom layer selection that respects per-stage structure

    Since we use BatchNorm2d(track_running_stats=False), there is no need to
    filter out num_batches_tracked or add it back during assembly.
    """

    def __init__(self, pool: BlockPool) -> None:
        self.pool = pool

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        schema: PoolSchema,
    ) -> "ResNetBlockPoolWrapper":
        """Decompose a ResNet model into the block pool."""
        sd = model.state_dict()

        from fmp.module_pool import _decompose_param

        pools: Dict[str, Dict] = {}
        for param_name, mapping in schema.param_map.items():
            if param_name not in sd:
                raise KeyError(
                    f"Parameter {param_name!r} from schema not found in model. "
                    f"Available keys (first 10): {list(sd.keys())[:10]}..."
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
        """Assemble a sub-model state_dict.

        Uses per-stage layer selection (ResNetLayerSelector) by default.
        """
        if layer_selector is None:
            layer_selector = ResNetLayerSelector(
                spec.resnet_stage_depths,
                backbone_depths=_resnet_backbone_depths_from_schema(self.pool.schema),
            )

        return self.pool.assemble(spec, block_selector, layer_selector)

    def assemble_with_plan(
        self,
        spec: ClientSpec,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
    ):
        if layer_selector is None:
            layer_selector = ResNetLayerSelector(
                spec.resnet_stage_depths,
                backbone_depths=_resnet_backbone_depths_from_schema(self.pool.schema),
            )
        return self.pool.assemble_with_plan(spec, block_selector, layer_selector)

    def submit(
        self,
        updated_sd: Dict[str, torch.Tensor],
        spec: ClientSpec,
        weight: float = 1.0,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
        selection_plan: Optional[Dict[str, Any]] = None,
        current_round: int = 0,
        agg_mode: str = "sync",
    ) -> None:
        """Submit updated params back to pool."""
        if layer_selector is None:
            layer_selector = ResNetLayerSelector(
                spec.resnet_stage_depths,
                backbone_depths=_resnet_backbone_depths_from_schema(self.pool.schema),
            )

        self.pool.submit(
            updated_sd,
            spec,
            weight,
            block_selector,
            layer_selector,
            selection_plan=selection_plan,
            current_round=current_round,
            agg_mode=agg_mode,
        )

    def aggregate(self, mode: str = "sync", **kwargs) -> None:
        """Delegate to BlockPool."""
        self.pool.aggregate(mode, **kwargs)

    # ------------------------------------------------------------------
    # Coupled block selection (resnet_coupled arch)
    # ------------------------------------------------------------------

    def assemble_with_plan_coupled(
        self,
        spec: ClientSpec,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """Assemble sub-model state dict with per-BasicBlock coupled block selection.

        With multi-stage G all stages have the same number of pool blocks per dim
        (large_n_h = LARGE_WIDTHS[0] // G). Each selected BasicBlock independently
        calls block_selector once; all pool types in that block share the result.

        Coupling rule:
          - For each selected layer (flat_idx): call block_selector once with
            context=f"resnet_coupled:layer{flat_idx}", apply the returned selection
            to ALL HIDDEN dims of every pool param belonging to that layer
            (conv1, in1, conv2, in2, ds_conv, ds_in).
          - Stem and head each call block_selector independently.
          - FIXED dims always use [0] (entire dimension, un-blocked).

        Parameters
        ----------
        spec : ClientSpec
            Client requirements; ``n_h`` controls how many blocks to select.
        block_selector : BlockSelector, optional
            Strategy for choosing blocks. Default: PrefixSelector.
        layer_selector : LayerSelector, optional
            Layer selection strategy. Default: ResNetLayerSelector(spec.resnet_stage_depths).

        Returns
        -------
        (state_dict, selection_plan)
            ``state_dict`` is loadable into a sub-model built with ``spec``.
            ``selection_plan["param_selections"]`` maps each pool param name to
            its ``sel_per_dim`` list.
            ``selection_plan["layer_map"]`` maps pool_layer_idx → sub_layer_idx.
            ``selection_plan["layer_selections"]`` maps pool_layer_idx → block indices.
        """
        if block_selector is None:
            block_selector = PrefixSelector()
        if layer_selector is None:
            layer_selector = ResNetLayerSelector(
                spec.resnet_stage_depths,
                backbone_depths=_resnet_backbone_depths_from_schema(self.pool.schema),
            )

        schema = self.pool.schema
        schema_current_g = _resnet_current_g_from_schema(schema)
        backbone_depths = _resnet_backbone_depths_from_schema(schema)
        is_adaptive_current_g = isinstance(block_selector, AdaptiveGNormSelectorS1)
        current_g_getter = getattr(block_selector, "get_current_G", None)

        # 1) Determine which pool layers are used
        selected_layers = layer_selector.select(spec.n_layers, schema.n_layers)
        layer_map = {pool_l: sub_l for sub_l, pool_l in enumerate(selected_layers)}

        # 2) Build mapping-table metadata from the active schema G.
        stage_metadata: Dict[int, Dict[str, Any]] = {}
        context_metadata: Dict[str, Dict[str, Any]] = {}
        for stage_idx in range(NUM_STAGES):
            stage_base_slots = _resnet_stage_base_slots_from_schema(schema, stage_idx)
            table = dict(
                resnet_stage_mapping_table(
                    stage_idx=stage_idx,
                    block_size_G=schema_current_g,
                    stage_base_slots=stage_base_slots,
                    target_stage_channels=spec.resnet_stage_channels[stage_idx],
                )
            )
            table["current_G"] = schema_current_g
            table["local_block_count"] = table["n_g_blocks_used"]
            stage_metadata[stage_idx] = table

        def _context_table(context: str, stage_idx: int) -> Dict[str, Any]:
            if context in context_metadata:
                return context_metadata[context]
            current_g = schema_current_g
            if is_adaptive_current_g and callable(current_g_getter):
                current_g = cast(int, current_g_getter(context))
            stage_base_slots = _resnet_stage_base_slots_from_schema(schema, stage_idx)
            table = dict(
                resnet_stage_mapping_table(
                    stage_idx=stage_idx,
                    block_size_G=current_g,
                    stage_base_slots=stage_base_slots,
                    target_stage_channels=spec.resnet_stage_channels[stage_idx],
                )
            )
            table["current_G"] = current_g
            table["local_block_count"] = table["n_g_blocks_used"]
            context_metadata[context] = table
            return table

        # 3) Per-BasicBlock independent block selection
        context_selections: Dict[str, List[int]] = {}
        layer_selections: Dict[int, List[int]] = {}
        layer_stage_map: Dict[int, int] = {}
        # last_stage_sel[s]   = last block-selection used for stage s output channels.
        # last_stage_table[s] = mapping-table used when that selection was made.
        # Both are used to resolve the INPUT dim of cross-stage (transition) convolutions.
        last_stage_sel: Dict[int, List[int]] = {}
        last_stage_table: Dict[int, Dict[str, Any]] = {}
        for pool_layer_idx in selected_layers:
            stage_idx = _resnet_stage_idx_from_layer_idx(
                pool_layer_idx, backbone_depths=backbone_depths
            )
            layer_stage_map[pool_layer_idx] = stage_idx
            context = f"resnet_coupled:layer{pool_layer_idx}"
            table = _context_table(context, stage_idx)
            sel = block_selector.select(
                table["local_block_count"],
                table["n_g_blocks_total"],
                context=context,
            )
            layer_selections[pool_layer_idx] = sel
            context_selections[context] = list(sel)
            last_stage_sel[stage_idx] = sel  # track last selection per stage
            last_stage_table[stage_idx] = table  # track last table per stage

        # Stem and head select independently
        stem_context = "resnet_coupled:stem"
        stem_table = _context_table(stem_context, 0)
        stem_sel = block_selector.select(
            stem_table["local_block_count"],
            stem_table["n_g_blocks_total"],
            context=stem_context,
        )
        context_selections[stem_context] = list(stem_sel)
        head_context = "resnet_coupled:head"
        head_table = _context_table(head_context, NUM_STAGES - 1)
        head_sel = block_selector.select(
            head_table["local_block_count"],
            head_table["n_g_blocks_total"],
            context=head_context,
        )
        context_selections[head_context] = list(head_sel)

        # Stem is the "output" of stage -1 for cross-stage input-dim resolution.
        last_stage_sel[-1] = stem_sel
        last_stage_table[-1] = stem_table

        # 4) Build state dict and selection plan
        result: Dict[str, torch.Tensor] = {}
        param_selections: Dict[str, List[List[int]]] = {}

        for param_name, mapping in schema.param_map.items():
            pt_spec = schema.get_pool_type(mapping.pool_type)

            # Skip layered params whose layer is not selected
            if pt_spec.is_layered:
                if mapping.layer_idx not in layer_map:
                    continue
                sub_layer_idx = layer_map[mapping.layer_idx]
                stage_idx = layer_stage_map[mapping.layer_idx]
                b_sel = layer_selections[mapping.layer_idx]
                context = f"resnet_coupled:layer{mapping.layer_idx}"
                context_table = _context_table(context, stage_idx)
                # For cross-stage transition params: input dim belongs to stage s-1.
                # Both s{s}_cross_conv1_w and s{s}_ds_conv_w are cross-stage convs;
                # detect by checking whether the two HIDDEN dims have different sizes.
                hidden_dims = [d for d in pt_spec.dims if d.role == ParamDim.HIDDEN]
                is_cross = (
                    len(hidden_dims) >= 2
                    and hidden_dims[0].full_size != hidden_dims[1].full_size
                )
                if is_cross:
                    prev_sel = last_stage_sel.get(stage_idx - 1, stem_sel)
                    # Use the ACTUAL table that was in effect when prev_sel was made —
                    # do NOT create a fake context (adaptive G may have different current_G).
                    prev_context_table = last_stage_table.get(stage_idx - 1, stem_table)
                else:
                    prev_sel = b_sel
                    prev_context_table = context_table
            else:
                sub_layer_idx = None
                stage_idx = (
                    NUM_STAGES - 1 if mapping.pool_type.startswith("head") else 0
                )
                is_cross = False
                if mapping.pool_type.startswith("head"):
                    b_sel = head_sel
                    context = head_context
                    context_table = head_table
                else:
                    b_sel = stem_sel
                    context = stem_context
                    context_table = stem_table
                prev_sel = b_sel
                prev_context_table = context_table

            # Build sel_per_dim for each tensor dimension.
            # HIDDEN dims: use b_sel for the output (current stage) dim.
            #              For cross-stage params, the INPUT dim belongs to stage s-1
            #              and must use prev_sel (last selection of previous stage).
            sel_per_dim: List[List[int]] = []
            for dspec in pt_spec.dims:
                if dspec.role == ParamDim.HIDDEN:
                    # Determine whether this dim is the cross-stage input dim.
                    # Cross-stage input dim has full_size == LARGE_WIDTHS[stage_idx-1].
                    if (
                        is_cross
                        and stage_idx > 0
                        and dspec.full_size
                        == _resnet_stage_base_slots_from_schema(schema, stage_idx - 1)
                    ):
                        dim_sel = prev_sel
                        dim_ctx_table = prev_context_table
                    else:
                        dim_sel = b_sel
                        dim_ctx_table = context_table
                    if is_adaptive_current_g:
                        sel_per_dim.append(
                            _resnet_plan_blocks_to_schema_indices(
                                dim_sel,
                                dim_ctx_table,
                                schema_current_g,
                            )
                        )
                    else:
                        sel_per_dim.append(dim_sel)
                elif dspec.role == ParamDim.INTERMEDIATE:
                    sel_per_dim.append(list(range(spec.n_i)))
                else:  # FIXED
                    sel_per_dim.append([0])

            param_selections[param_name] = sel_per_dim

            # Gather and concatenate blocks (full-param > tensor > dict path)
            if (self.pool._full_params_built
                    and mapping.pool_type in self.pool._full_params):
                assembled = _full_assemble(
                    self.pool._full_params[mapping.pool_type],
                    pt_spec,
                    mapping.layer_idx,
                    sel_per_dim,
                )
            elif (self.pool._tensor_pools_built
                    and mapping.pool_type in self.pool._tensor_pools):
                from fmp.module_pool import _tensor_assemble
                assembled = _tensor_assemble(
                    self.pool._tensor_pools[mapping.pool_type],
                    pt_spec,
                    mapping.layer_idx,
                    sel_per_dim,
                )
            else:
                assembled = _assemble_blocks(
                    pool=self.pool.pools[mapping.pool_type],
                    pt_spec=pt_spec,
                    layer_idx=mapping.layer_idx,
                    sel_per_dim=sel_per_dim,
                )

            # Remap layer index in param name for sub-model key
            sub_param_name = param_name
            if (
                pt_spec.is_layered
                and sub_layer_idx is not None
                and mapping.layer_idx is not None
            ):
                sub_param_name = _remap_layer_in_name(
                    param_name, mapping.layer_idx, sub_layer_idx
                )

            result[sub_param_name] = assembled

        selection_plan = {
            "current_G": schema_current_g,
            "stage_metadata": stage_metadata,
            "context_metadata": context_metadata,
            "context_selections": context_selections,
            "param_selections": param_selections,
            "layer_map": layer_map,
            "layer_stage_map": layer_stage_map,
            "layer_selections": layer_selections,
        }
        return result, selection_plan

    def submit_with_plan(
        self,
        updated_sd: Dict[str, torch.Tensor],
        spec: ClientSpec,
        selection_plan: Dict,
        weight: float = 1.0,
        current_round: int = 0,
        agg_mode: str = "sync",
        width_scaling_alpha: float = 0.0,
        block_isolation_threshold: int = -1,
        variant_name: str = "",
    ) -> None:
        """Decompose updated sub-model params into pool using the coupled plan.

        Uses the same ``sel_per_dim`` from ``assemble_with_plan_coupled()`` to
        map sub-model tensor slices back to the correct pool block indices.

        Parameters
        ----------
        updated_sd : dict[str, Tensor]
            Updated state dict from a client (uses sub-model layer naming).
        spec : ClientSpec
            Same spec used during assemble_with_plan_coupled.
        selection_plan : dict
            Returned by assemble_with_plan_coupled; must contain
            ``"param_selections"`` and ``"layer_map"``.
        weight : float
            Client weight (e.g. number of training samples).
        current_round : int
            Current training round (for async staleness tracking).
        width_scaling_alpha : float
            Width-aware aggregation scaling exponent.  When non-zero, each
            submitted block delta is scaled by ``width_ratio ** alpha`` so
            that narrow-model updates are down-weighted to match the
            optimization geometry of wider models.  0 = disabled (default).
        block_isolation_threshold : int
            RQ1 Strategy C — partial block isolation.  When >= 0, blocks
            with context-local index >= threshold are "tier-private": only
            the *smallest tier that selects a given block* may submit
            updates for it.  For prefix selection with 4 tiers, block i is
            owned by the tier with n_h == i + 1 (tiny owns 0, small owns 1,
            base owns 2, large owns 3).  -1 disables isolation (default).
        variant_name : str
            Client variant/tier name (e.g. "tiny", "small", "base",
            "large").  Required when ``block_isolation_threshold >= 0``.
        """
        if not math.isfinite(width_scaling_alpha):
            raise ValueError("width_scaling_alpha must be finite")

        # --- RQ1 Strategy C: block isolation pre-computation ---------------
        # Determine which context-level block index this tier "owns"
        # (only relevant when isolation is active).
        _iso_active = block_isolation_threshold >= 0
        # For each context, cache the set of *context-level* block indices
        # that this tier is allowed to submit (shared + owned private).
        _iso_allowed_blocks: Dict[str, Optional[set]] = {}  # context -> allowed set

        schema = self.pool.schema
        layer_map = selection_plan["layer_map"]
        param_selections = selection_plan.get("param_selections", {})
        layer_stage_map = selection_plan.get("layer_stage_map", {})
        layer_selections = selection_plan.get("layer_selections", {})
        stage_metadata = selection_plan.get("stage_metadata", {})
        context_metadata = selection_plan.get("context_metadata", {})
        schema_current_g = _resnet_current_g_from_schema(schema)

        if _iso_active:
            # For each context in the plan, determine which blocks are allowed.
            ctx_selections = selection_plan.get("context_selections", {})
            for ctx, sel_blocks in ctx_selections.items():
                n_local = len(sel_blocks)  # how many blocks this tier selects
                # Owner of context-level block i (private) is the tier with
                # local_block_count == i + 1.  This tier owns block n_local - 1.
                allowed = set()
                for blk_idx in sel_blocks:
                    if blk_idx < block_isolation_threshold:
                        # Shared block: everyone submits
                        allowed.add(blk_idx)
                    elif blk_idx == n_local - 1:
                        # Private block owned by this tier
                        allowed.add(blk_idx)
                    # else: private block owned by a different (smaller) tier — skip
                _iso_allowed_blocks[ctx] = allowed if len(allowed) < len(sel_blocks) else None

        importance_contributed = False

        for param_name, mapping in schema.param_map.items():
            pt_spec = schema.get_pool_type(mapping.pool_type)

            # Skip layered params not in the selection
            if pt_spec.is_layered:
                if mapping.layer_idx not in layer_map:
                    continue
                sub_layer_idx = layer_map[mapping.layer_idx]
            else:
                sub_layer_idx = None

            # Determine sub-model param name
            sub_param_name = param_name
            if (
                pt_spec.is_layered
                and sub_layer_idx is not None
                and mapping.layer_idx is not None
            ):
                sub_param_name = _remap_layer_in_name(
                    param_name, mapping.layer_idx, sub_layer_idx
                )

            if sub_param_name not in updated_sd:
                continue

            sel_per_dim = param_selections.get(param_name)
            if pt_spec.is_layered and mapping.layer_idx is not None:
                context = f"resnet_coupled:layer{mapping.layer_idx}"
                stage_idx = layer_stage_map[mapping.layer_idx]
                stage_meta = context_metadata.get(context, stage_metadata[stage_idx])
                hidden_sel = _resnet_plan_blocks_to_schema_indices(
                    layer_selections[mapping.layer_idx],
                    stage_meta,
                    schema_current_g,
                )
                # For cross-stage convs, the input dim belongs to stage s-1 and
                # must use the last selection of that previous stage.
                hidden_dims = [d for d in pt_spec.dims if d.role == ParamDim.HIDDEN]
                is_cross_submit = (
                    len(hidden_dims) >= 2
                    and hidden_dims[0].full_size != hidden_dims[1].full_size
                )
                if is_cross_submit and stage_idx > 0:
                    prev_stage_layers = sorted(
                        k for k, s in layer_stage_map.items() if s == stage_idx - 1
                    )
                    if prev_stage_layers:
                        prev_layer_idx = prev_stage_layers[-1]
                        prev_ctx = f"resnet_coupled:layer{prev_layer_idx}"
                        prev_meta = context_metadata.get(
                            prev_ctx, stage_metadata[stage_idx - 1]
                        )
                        prev_hidden_sel = _resnet_plan_blocks_to_schema_indices(
                            layer_selections[prev_layer_idx],
                            prev_meta,
                            schema_current_g,
                        )
                    else:
                        stem_key = "resnet_coupled:stem"
                        stem_meta = context_metadata.get(stem_key, stage_metadata[0])
                        stem_sel_blocks = selection_plan.get(
                            "context_selections", {}
                        ).get(stem_key, list(range(stem_meta["local_block_count"])))
                        prev_hidden_sel = _resnet_plan_blocks_to_schema_indices(
                            stem_sel_blocks, stem_meta, schema_current_g
                        )
                else:
                    prev_hidden_sel = hidden_sel

                sel_per_dim = []
                for dspec in pt_spec.dims:
                    if dspec.role == ParamDim.HIDDEN:
                        if (
                            is_cross_submit
                            and stage_idx > 0
                            and dspec.full_size == LARGE_WIDTHS[stage_idx - 1]
                        ):
                            sel_per_dim.append(list(prev_hidden_sel))
                        else:
                            sel_per_dim.append(list(hidden_sel))
                    elif dspec.role == ParamDim.INTERMEDIATE:
                        sel_per_dim.append(list(range(spec.n_i)))
                    else:
                        sel_per_dim.append([0])
            elif sel_per_dim is None:
                continue

            updated_param = updated_sd[sub_param_name]

            # --- RQ1 Strategy C: block isolation filtering -----------------
            # For layered params in contexts with isolation, remove private
            # blocks not owned by this tier from sel_per_dim and slice the
            # corresponding channels out of updated_param.
            if _iso_active and pt_spec.is_layered and mapping.layer_idx is not None:
                context = f"resnet_coupled:layer{mapping.layer_idx}"
                allowed_set = _iso_allowed_blocks.get(context)
                if allowed_set is not None:
                    # allowed_set is not None means some blocks were filtered
                    orig_ctx_blocks = layer_selections[mapping.layer_idx]
                    # Map context-level block idx → position in the client tensor
                    keep_positions = [
                        pos for pos, blk in enumerate(orig_ctx_blocks)
                        if blk in allowed_set
                    ]
                    if not keep_positions:
                        continue  # all blocks filtered, skip param entirely
                    # Rebuild sel_per_dim: replace HIDDEN dim entries with
                    # only the allowed schema-level indices
                    stage_idx_iso = layer_stage_map[mapping.layer_idx]
                    stage_meta_iso = context_metadata.get(
                        context, stage_metadata[stage_idx_iso]
                    )
                    allowed_ctx_blocks = [orig_ctx_blocks[p] for p in keep_positions]
                    allowed_schema_sel = _resnet_plan_blocks_to_schema_indices(
                        allowed_ctx_blocks, stage_meta_iso, schema_current_g,
                    )
                    # Slice hidden dims in sel_per_dim and in the param tensor
                    new_sel_per_dim = []
                    dim_i = 0
                    for dspec in pt_spec.dims:
                        if dspec.role == ParamDim.HIDDEN:
                            bs = dspec.block_size if dspec.block_size is not None else dspec.full_size
                            # Check if this hidden dim uses the current stage's
                            # selection or a previous stage's (cross-stage conv)
                            old_sel = sel_per_dim[dim_i]
                            # For cross-stage input dim, the hidden_sel belongs to
                            # the previous stage — isolation applies to the
                            # current stage output only, so keep cross-stage dim
                            # unchanged.
                            hidden_dims_iso = [d for d in pt_spec.dims if d.role == ParamDim.HIDDEN]
                            is_cross_iso = (
                                len(hidden_dims_iso) >= 2
                                and hidden_dims_iso[0].full_size != hidden_dims_iso[1].full_size
                            )
                            if is_cross_iso and stage_idx_iso > 0 and dspec.full_size == LARGE_WIDTHS[stage_idx_iso - 1]:
                                # Input dim from previous stage — keep unchanged
                                new_sel_per_dim.append(old_sel)
                            else:
                                new_sel_per_dim.append(list(allowed_schema_sel))
                                # Slice the corresponding dim of updated_param
                                # We need to keep only channels for allowed blocks.
                                # Channel indices for keep_positions within the param:
                                keep_channels = []
                                for p in keep_positions:
                                    start = p * bs
                                    keep_channels.extend(range(start, start + bs))
                                idx_t = torch.tensor(keep_channels, dtype=torch.long,
                                                     device=updated_param.device)
                                updated_param = updated_param.index_select(dim_i, idx_t)
                        else:
                            new_sel_per_dim.append(sel_per_dim[dim_i])
                        dim_i += 1
                    sel_per_dim = new_sel_per_dim

            # Width-aware aggregation scaling: scale the update delta by
            # width_ratio ** alpha before accumulation so that narrow-model
            # updates are normalised to the same magnitude as wide-model ones.
            if (width_scaling_alpha != 0.0
                    and spec.width_ratio != 1.0):
                scale_factor = spec.width_ratio ** width_scaling_alpha
                # Reconstruct the old (pre-training) parameter from the pool
                if (self.pool._full_params_built
                        and mapping.pool_type in self.pool._full_params):
                    old_param = _full_assemble(
                        self.pool._full_params[mapping.pool_type],
                        pt_spec, mapping.layer_idx, sel_per_dim,
                    )
                elif (self.pool._tensor_pools_built
                        and mapping.pool_type in self.pool._tensor_pools):
                    old_param = _tensor_assemble(
                        self.pool._tensor_pools[mapping.pool_type],
                        pt_spec, mapping.layer_idx, sel_per_dim,
                    )
                else:
                    old_param = _assemble_blocks(
                        self.pool.pools[mapping.pool_type],
                        pt_spec, mapping.layer_idx, sel_per_dim,
                    )
                old_param = old_param.float()
                updated_float = updated_param.float()
                delta = updated_float - old_param
                updated_param = old_param + delta * scale_factor

            if agg_mode in {"importance_sync", "importance_pr_sync", "importance_ccpr_sync"}:
                _submit_blocks_importance(
                    param=updated_param,
                    pt_spec=pt_spec,
                    layer_idx=mapping.layer_idx,
                    sel_per_dim=sel_per_dim,
                    weight=weight,
                    pool_type_name=mapping.pool_type,
                    imp_buf=self.pool._importance_agg_buf,
                )
                importance_contributed = True
            else:
                # Use full-param fast path if available (sync mode)
                if (agg_mode == "sync"
                        and self.pool._full_params_built
                        and mapping.pool_type in self.pool._full_params):
                    self.pool._ensure_full_agg(mapping.pool_type)
                    _full_submit(
                        param=updated_param,
                        full_agg_acc=self.pool._full_agg_acc[mapping.pool_type],
                        full_agg_wt=self.pool._full_agg_wt[mapping.pool_type],
                        pt_spec=pt_spec,
                        layer_idx=mapping.layer_idx,
                        sel_per_dim=sel_per_dim,
                        weight=weight,
                    )
                elif (agg_mode == "sync"
                        and self.pool._tensor_pools_built
                        and mapping.pool_type in self.pool._tensor_pools):
                    self.pool._ensure_agg_tensor(mapping.pool_type)
                    _tensor_submit(
                        param=updated_param,
                        agg_acc=self.pool._agg_acc[mapping.pool_type],
                        agg_wt=self.pool._agg_wt[mapping.pool_type],
                        agg_cnt=self.pool._agg_cnt[mapping.pool_type],
                        agg_first_round=self.pool._agg_first_round[mapping.pool_type],
                        pt_spec=pt_spec,
                        layer_idx=mapping.layer_idx,
                        sel_per_dim=sel_per_dim,
                        weight=weight,
                        current_round=current_round,
                    )
                else:
                    _submit_blocks(
                        param=updated_param,
                        pt_spec=pt_spec,
                        layer_idx=mapping.layer_idx,
                        sel_per_dim=sel_per_dim,
                        weight=weight,
                        pool_type_name=mapping.pool_type,
                        agg_buf=self.pool._agg_buf,
                        current_round=current_round,
                    )

        if agg_mode in {"importance_sync", "importance_pr_sync", "importance_ccpr_sync"} and importance_contributed:
            self.pool._importance_total_weight += float(weight)

    def to(self, device) -> "ResNetBlockPoolWrapper":
        self.pool.to(device)
        return self

    def state_dict(self):
        return self.pool.state_dict()

    def load_state_dict(self, sd):
        self.pool.load_state_dict(sd)

    def total_params(self) -> int:
        return self.pool.total_params()

    def summary(self) -> str:
        return self.pool.summary()

    def print_summary(self) -> None:
        self.pool.print_summary()


# ═══════════════════════════════════════════════════════════════════════════
# ResNet-specific Layer Selector
# ═══════════════════════════════════════════════════════════════════════════


class ResNetLayerSelector(LayerSelector):
    """Layer selector for ResNet that respects per-stage structure.

    Given sub-model per-stage depths, maps to the correct flat layer indices
    in the backbone pool. Always selects the FIRST D_sub blocks from each
    stage (prefix selection within each stage).

    Example:
        backbone_depths = [3, 4, 6, 3] → offsets = [0, 3, 7, 13]
        sub_depths = [2, 2, 2, 2]
        Selected layers: [0,1, 3,4, 7,8, 13,14]
    """

    def __init__(
        self,
        sub_stage_depths: List[int],
        backbone_depths: Optional[List[int]] = None,
    ) -> None:
        self.sub_stage_depths = sub_stage_depths
        self.backbone_depths = list(backbone_depths or LARGE_DEPTHS)

    def select(self, n_want: int, n_total: int) -> List[int]:
        """Select layers based on per-stage depths.

        ``n_want`` = sum(sub_stage_depths), ``n_total`` = sum(backbone_depths).
        """
        # Reconstruct backbone depths from n_total
        backbone_depths = self.backbone_depths
        assert sum(backbone_depths) == n_total, (
            f"n_total={n_total} != sum(backbone_depths)={sum(backbone_depths)}"
        )
        assert sum(self.sub_stage_depths) == n_want, (
            f"n_want={n_want} != sum(sub_stage_depths)={sum(self.sub_stage_depths)}"
        )

        offsets = _flat_layer_offset(backbone_depths)
        selected = []
        for s in range(NUM_STAGES):
            for b in range(self.sub_stage_depths[s]):
                selected.append(offsets[s] + b)

        return sorted(selected)


# ═══════════════════════════════════════════════════════════════════════════
# Legacy API (for fmp_train.py compatibility)
# ═══════════════════════════════════════════════════════════════════════════


def build_fmp_resnet(
    num_classes: int,
    spec: ClientSpec,
    pool_cfg: PoolConfig,
    in_channels: int = 3,
    norm_type: str = "bn",
) -> FMPResNet:
    """Build an FMPResNet matching a client specification (legacy API)."""
    G_ = pool_cfg.granularity
    stage_channels = []
    stage_depths = []
    for i in range(spec.depth):
        c = max(
            G_, int(round(pool_cfg.stage_widths[i] * spec.width_ratios[i] / G_)) * G_
        )
        stage_channels.append(c)
        stage_depths.append(pool_cfg.stage_depths[i])
    strides = [1] + [2] * (spec.depth - 1)
    return FMPResNet(
        num_classes=num_classes,
        stage_channels=stage_channels,
        stage_depths=stage_depths,
        strides=strides,
        in_channels=in_channels,
        norm_type=norm_type,
    )


def build_full_resnet(
    num_classes: int,
    pool_cfg: PoolConfig,
    in_channels: int = 3,
) -> FMPResNet:
    """Build the full-size (supernet) ResNet using pool config defaults (legacy)."""
    spec = ClientSpec(
        width_ratios=[1.0] * len(pool_cfg.stage_widths),
        depth=len(pool_cfg.stage_widths),
    )
    return build_fmp_resnet(num_classes, spec, pool_cfg, in_channels)
