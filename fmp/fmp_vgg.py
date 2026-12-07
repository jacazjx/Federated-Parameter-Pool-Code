"""FMP VGG builder v2 — type-separated block pool integration.

This module provides:
- ``build_vgg_schema()``    — PoolSchema mapping VGG params to pool types
- ``build_vgg_backbone()``  — always builds the largest VGG variant
- ``build_vgg_submodel()``  — builds a sub-VGG matching a ClientSpec
- ``vgg_variant_spec()``    — returns a ClientSpec for a named variant

VGG Architecture (CIFAR, GN, single linear head):
  Stage 0: D0 [Conv-GN-ReLU], MaxPool  (channels: C0)
  Stage 1: D1 [Conv-GN-ReLU], MaxPool  (channels: C1)
  Stage 2: D2 [Conv-GN-ReLU], MaxPool  (channels: C2)
  Stage 3: D3 [Conv-GN-ReLU], MaxPool  (channels: C3)
  Stage 4: D4 [Conv-GN-ReLU], MaxPool  (channels: C4)
  AdaptiveAvgPool -> Flatten -> Linear(C4, num_classes)

Width scaling: stage channels follow 1:2:4:8:8 ratio.
  Stage s: C_s = n_h * G * STAGE_SCALES[s]

Block granularity: G=16 (Tiny C0=32 = 2*16)

Variants (backbone = Large):
  tiny:   C=[32,64,128,256,256],      D=[1,1,2,2,2],   n_h=2
  small:  C=[32,64,128,256,256],      D=[2,2,2,2,2],   n_h=2
  base:   C=[64,128,256,512,512],     D=[2,2,3,3,3],   n_h=4
  large:  C=[64,128,256,512,512],     D=[2,2,4,4,4],   n_h=4  (backbone)

Normalization: GroupNorm (num_groups=C//G, i.e. group_size=G=16) — no running
stats, block-aligned groups.  Replaced InstanceNorm2d which caused convergence
failure for wider VGG variants (base/large stuck at random chance for 100+
rounds due to per-channel normalization instability without skip connections).

Pool design:
- Each Conv-GN layer is treated as a "layer" in the pool (flat indexing).
- Pool types are per-stage since channel widths differ between stages.
- Cross-stage transitions (first conv in stages 1/2/3/4) have separate pool types.
- GroupNorm has only weight + bias (no running_mean/var/num_batches_tracked).
- Named stages: ``stage_{s}.conv_{c}.*`` / ``stage_{s}.gn_{c}.*`` in state_dict.

Legacy API: ``build_fmp_vgg()`` / ``build_full_vgg()`` preserved.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from fmp.module_pool import (
    BlockPool,
    BlockSelector,
    ClientSpec,
    DimSpec,
    LayerSelector,
    ParamDim,
    ParamMapping,
    PoolConfig,
    PoolSchema,
    PoolTypeSpec,
)


# ======================================================================
# Constants
# ======================================================================

G = 16  # block size for channel dims (Tiny C0=32 = 2*16)

# Number of stages (always 5 for VGG)
NUM_STAGES = 5

# Backbone (largest variant) config — now n_h=4
LARGE_WIDTHS = [64, 128, 256, 512, 512]  # per-stage channels
LARGE_DEPTHS = [2, 2, 4, 4, 4]  # per-stage conv count
LARGE_N_H = LARGE_WIDTHS[0] // G  # 4

# Stage channel scale factors: [1, 2, 4, 8, 8]
STAGE_SCALES = [1, 2, 4, 8, 8]

IN_CHANNELS = 3

# Total layers (conv-GN units) in backbone
TOTAL_LAYERS = sum(LARGE_DEPTHS)  # 16

# Variant definitions: (n_h, per_stage_depths)
# 4 tiers: tiny / small / base / large
VGG_VARIANT_BLOCKS = {
    "tiny": (2, [1, 1, 2, 2, 2]),  # C=[32,64,128,256,256],   n_h=2
    "small": (2, [2, 2, 2, 2, 2]),  # C=[32,64,128,256,256],   n_h=2
    "base": (4, [2, 2, 3, 3, 3]),  # C=[64,128,256,512,512],  n_h=4
    "large": (4, [2, 2, 4, 4, 4]),  # C=[64,128,256,512,512],  n_h=4 (backbone)
}


# ======================================================================
# FMPVGG Model — named stages, GroupNorm (block-aligned, no running stats)
# ======================================================================


class FMPVGG(nn.Module):
    """VGG variant with named stages for stable parameter naming.

    State dict keys:
      stage_{s}.conv_{c}.weight   — Conv2d (no bias)
      stage_{s}.gn_{c}.weight     — GroupNorm weight
      stage_{s}.gn_{c}.bias       — GroupNorm bias
      fc.weight
      fc.bias
    """

    def __init__(
        self,
        num_classes: int,
        stage_channels: List[int],
        stage_depths: List[int],
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.stage_channels = stage_channels
        self.stage_depths = stage_depths
        self.num_stages = len(stage_channels)

        c_in = in_channels
        for s in range(self.num_stages):
            stage = nn.Module()
            c_out = stage_channels[s]
            num_groups = max(1, c_out // G)
            for c in range(stage_depths[s]):
                setattr(
                    stage, f"conv_{c}", nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
                )
                setattr(stage, f"gn_{c}", nn.GroupNorm(num_groups, c_out))
                c_in = c_out
            setattr(self, f"stage_{s}", stage)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stage_channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for s in range(self.num_stages):
            stage = getattr(self, f"stage_{s}")
            for c in range(self.stage_depths[s]):
                conv = getattr(stage, f"conv_{c}")
                norm = getattr(stage, f"gn_{c}")
                x = torch.relu(norm(conv(x)))
            x = self.pool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ======================================================================
# Helpers: Flat layer indexing
# ======================================================================


def _flat_layer_offset(stage_depths: List[int]) -> List[int]:
    """Return cumulative offset for each stage.

    E.g. depths=[2,2,3,3,3] -> offsets=[0,2,4,7,10].
    Stage s conv c -> flat_idx = offsets[s] + c.
    """
    offsets = [0]
    for d in stage_depths[:-1]:
        offsets.append(offsets[-1] + d)
    return offsets


# ======================================================================
# Schema Builder
# ======================================================================


def build_vgg_schema(
    num_classes: int = 10,
    backbone_widths: List[int] | None = None,
    backbone_depths: List[int] | None = None,
) -> PoolSchema:
    """Build the PoolSchema for VGG.

    Creates pool types per stage (since channel widths differ).
    Each Conv-BN unit is a "layer" in the pool (flat indexing).

    Parameters
    ----------
    num_classes : int
        Number of classification classes.
    backbone_widths : list[int], optional
        Per-stage channel widths for the backbone. Default: LARGE_WIDTHS.
    backbone_depths : list[int], optional
        Per-stage depths for the backbone. Default: LARGE_DEPTHS.

    Returns
    -------
    PoolSchema
    """
    if backbone_widths is None:
        backbone_widths = LARGE_WIDTHS
    if backbone_depths is None:
        backbone_depths = LARGE_DEPTHS

    total_layers = sum(backbone_depths)
    offsets = _flat_layer_offset(backbone_depths)

    pool_types: Dict[str, PoolTypeSpec] = {}
    param_map: Dict[str, ParamMapping] = {}

    # ---- Per-stage pool types ----
    # Multi-stage G: block_size = G * STAGE_SCALES[s].
    # Every stage has exactly LARGE_N_H = 4 pool blocks regardless of width.
    # scale=1 so standard assembly uses n_want = spec.n_h * 1 = spec.n_h.
    for s in range(NUM_STAGES):
        C_s = backbone_widths[s]
        sc = STAGE_SCALES[s]

        # Intra-stage conv: [C_s, C_s, 3, 3] (same input/output channels)
        pt_name = f"s{s}_conv_same_w"
        pool_types[pt_name] = PoolTypeSpec(
            name=pt_name,
            dims=[
                DimSpec(ParamDim.HIDDEN, C_s, G * sc, scale=1),
                DimSpec(ParamDim.HIDDEN, C_s, G * sc, scale=1),
                DimSpec(ParamDim.FIXED, 3, None),
                DimSpec(ParamDim.FIXED, 3, None),
            ],
            is_layered=True,
        )

        # GN (GroupNorm) params: [C_s] (weight, bias)
        for suffix in ["w", "b"]:
            pt_name = f"s{s}_gn_{suffix}"
            pool_types[pt_name] = PoolTypeSpec(
                name=pt_name,
                dims=[DimSpec(ParamDim.HIDDEN, C_s, G * sc, scale=1)],
                is_layered=True,
            )

        # Cross-stage conv types (first conv of each stage except stage 0)
        if s == 0:
            # Stage 0, first conv: [C_0, 3, 3, 3] (from input channels)
            pt_name = "s0_conv_stem_w"
            pool_types[pt_name] = PoolTypeSpec(
                name=pt_name,
                dims=[
                    DimSpec(
                        ParamDim.HIDDEN,
                        backbone_widths[0],
                        G * STAGE_SCALES[0],
                        scale=1,
                    ),
                    DimSpec(ParamDim.FIXED, IN_CHANNELS, None),
                    DimSpec(ParamDim.FIXED, 3, None),
                    DimSpec(ParamDim.FIXED, 3, None),
                ],
                is_layered=True,
            )
        else:
            # Stage s>0, first conv: [C_s, C_{s-1}, 3, 3]
            C_prev = backbone_widths[s - 1]
            sc_prev = STAGE_SCALES[s - 1]
            pt_name = f"s{s}_cross_conv_w"
            pool_types[pt_name] = PoolTypeSpec(
                name=pt_name,
                dims=[
                    DimSpec(ParamDim.HIDDEN, C_s, G * sc, scale=1),
                    DimSpec(ParamDim.HIDDEN, C_prev, G * sc_prev, scale=1),
                    DimSpec(ParamDim.FIXED, 3, None),
                    DimSpec(ParamDim.FIXED, 3, None),
                ],
                is_layered=True,
            )

        # ---- Build param_map for each Conv-BN unit in this stage ----
        for c in range(backbone_depths[s]):
            flat_idx = offsets[s] + c
            prefix = f"stage_{s}"

            # conv: first conv of stage uses stem/cross-stage type, rest use same-stage
            if c == 0:
                if s == 0:
                    param_map[f"{prefix}.conv_{c}.weight"] = ParamMapping(
                        "s0_conv_stem_w", flat_idx
                    )
                else:
                    param_map[f"{prefix}.conv_{c}.weight"] = ParamMapping(
                        f"s{s}_cross_conv_w", flat_idx
                    )
            else:
                param_map[f"{prefix}.conv_{c}.weight"] = ParamMapping(
                    f"s{s}_conv_same_w", flat_idx
                )

            param_map[f"{prefix}.gn_{c}.weight"] = ParamMapping(f"s{s}_gn_w", flat_idx)
            param_map[f"{prefix}.gn_{c}.bias"] = ParamMapping(f"s{s}_gn_b", flat_idx)

    # ---- Head (non-layered) ----
    C_last = backbone_widths[-1]
    sc_last = STAGE_SCALES[-1]

    pool_types["head_w"] = PoolTypeSpec(
        name="head_w",
        dims=[
            DimSpec(ParamDim.FIXED, num_classes, None),
            DimSpec(ParamDim.HIDDEN, C_last, G * sc_last, scale=1),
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


# ======================================================================
# Backbone & Sub-model Builders
# ======================================================================


def build_vgg_backbone(
    num_classes: int = 10,
    in_channels: int = IN_CHANNELS,
) -> FMPVGG:
    """Build the backbone VGG (largest variant).

    Always uses LARGE_WIDTHS and LARGE_DEPTHS.
    """
    return FMPVGG(
        num_classes=num_classes,
        stage_channels=LARGE_WIDTHS,
        stage_depths=LARGE_DEPTHS,
        in_channels=in_channels,
    )


def build_vgg_submodel(
    num_classes: int,
    spec: ClientSpec,
    in_channels: int = IN_CHANNELS,
) -> FMPVGG:
    """Build a sub-VGG matching a ClientSpec.

    Parameters
    ----------
    num_classes : int
        Number of classes.
    spec : ClientSpec
        Client requirements. n_h = number of channel blocks in stage 0.
        ``vgg_stage_depths`` determines per-stage depths.

    Returns
    -------
    FMPVGG
    """
    stage_channels = [spec.n_h * G * STAGE_SCALES[s] for s in range(NUM_STAGES)]
    stage_depths = spec.vgg_stage_depths
    return FMPVGG(
        num_classes=num_classes,
        stage_channels=stage_channels,
        stage_depths=stage_depths,
        in_channels=in_channels,
    )


def vgg_variant_spec(
    variant: str,
    num_classes: int = 10,
) -> ClientSpec:
    """Return a ClientSpec for a named VGG variant.

    Parameters
    ----------
    variant : str
        One of: tiny, small, base, large.

    Returns
    -------
    ClientSpec
    """
    variant = variant.lower().strip()
    if variant not in VGG_VARIANT_BLOCKS:
        raise ValueError(
            f"Unknown VGG variant {variant!r}. "
            f"Choose from {list(VGG_VARIANT_BLOCKS.keys())}"
        )
    n_h, stage_depths = VGG_VARIANT_BLOCKS[variant]
    n_layers = sum(stage_depths)

    return ClientSpec(
        n_h=n_h,
        n_i=n_h,  # not used for VGG, set to n_h for compatibility
        n_layers=n_layers,
        width_ratio=n_h * G / LARGE_WIDTHS[0],
        depth=n_layers,
        num_labels=num_classes,
        vgg_stage_depths=stage_depths,
    )


# ======================================================================
# VGG Block Pool Wrapper
# ======================================================================


class VGGBlockPoolWrapper:
    """Wrapper around BlockPool for VGG.

    Handles:
    - Custom layer selection that respects per-stage structure

    Since we use GroupNorm (no running stats), there is no need to
    filter out num_batches_tracked or add it back during assembly.
    """

    def __init__(self, pool: BlockPool) -> None:
        self.pool = pool

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        schema: PoolSchema,
    ) -> "VGGBlockPoolWrapper":
        """Decompose a VGG model into the block pool."""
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

        Uses per-stage layer selection (VGGLayerSelector) by default.
        """
        if layer_selector is None:
            layer_selector = VGGLayerSelector(spec.vgg_stage_depths)

        return self.pool.assemble(spec, block_selector, layer_selector)

    def assemble_with_plan(
        self,
        spec: ClientSpec,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
    ):
        if layer_selector is None:
            layer_selector = VGGLayerSelector(spec.vgg_stage_depths)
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
            layer_selector = VGGLayerSelector(spec.vgg_stage_depths)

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

    def to(self, device) -> "VGGBlockPoolWrapper":
        self.pool.to(device)
        return self

    def state_dict(self):
        return self.pool.state_dict()

    def load_state_dict(self, sd):
        self.pool.load_state_dict(sd)

    def total_params(self) -> int:
        return self.pool.total_params()


# ======================================================================
# VGG-specific Layer Selector
# ======================================================================


class VGGLayerSelector(LayerSelector):
    """Layer selector for VGG that respects per-stage structure.

    Given sub-model per-stage depths, maps to the correct flat layer indices
    in the backbone pool. Always selects the FIRST D_sub conv-BN units from
    each stage (prefix selection within each stage).

    Example:
        backbone_depths = [2, 2, 3, 3, 3] -> offsets = [0, 2, 4, 7, 10]
        sub_depths = [1, 1, 2, 2, 2]
        Selected layers: [0, 2, 4,5, 7,8, 10,11]
    """

    def __init__(self, sub_stage_depths: List[int]) -> None:
        self.sub_stage_depths = sub_stage_depths

    def select(self, n_want: int, n_total: int) -> List[int]:
        """Select layers based on per-stage depths.

        ``n_want`` = sum(sub_stage_depths), ``n_total`` = sum(backbone_depths).
        """
        backbone_depths = LARGE_DEPTHS
        assert sum(backbone_depths) == n_total, (
            f"n_total={n_total} != sum(backbone_depths)={sum(backbone_depths)}"
        )
        assert sum(self.sub_stage_depths) == n_want, (
            f"n_want={n_want} != sum(sub_stage_depths)={sum(self.sub_stage_depths)}"
        )

        offsets = _flat_layer_offset(backbone_depths)
        selected = []
        for s in range(NUM_STAGES):
            for c in range(self.sub_stage_depths[s]):
                selected.append(offsets[s] + c)

        return sorted(selected)


# ======================================================================
# Legacy API (for fmp_train.py compatibility)
# ======================================================================

# Default VGG-16 architecture config: 5 stages
VGG16_ARCH_CFG: Dict[str, Any] = {
    "stage_widths": (64, 128, 256, 512, 512),
    "stage_depths": (2, 2, 3, 3, 3),
}


def _get_vgg_arch_cfg(pool_cfg: PoolConfig) -> Dict[str, Any]:
    """Get VGG-specific arch config from PoolConfig, with defaults."""
    defaults = VGG16_ARCH_CFG.copy()
    defaults.update(pool_cfg.arch_cfg)
    return defaults


def _compute_channels(base_width: int, ratio: float, G_val: int) -> int:
    """Compute width = round(base * ratio / G) * G, minimum G."""
    return max(G_val, int(round(base_width * ratio / G_val)) * G_val)


def build_fmp_vgg(
    num_classes: int,
    spec: ClientSpec,
    pool_cfg: PoolConfig,
    in_channels: int = 3,
) -> FMPVGG:
    """Build an FMPVGG matching a client specification (legacy API)."""
    G_ = pool_cfg.granularity
    arch = _get_vgg_arch_cfg(pool_cfg)
    stage_widths = arch["stage_widths"]
    stage_depths_full = arch["stage_depths"]

    depth = min(spec.depth, len(stage_widths))
    stage_channels = [
        _compute_channels(stage_widths[i], spec.width_ratio, G_) for i in range(depth)
    ]
    stage_depths = [stage_depths_full[i] for i in range(depth)]

    return FMPVGG(
        num_classes=num_classes,
        stage_channels=stage_channels,
        stage_depths=stage_depths,
        in_channels=in_channels,
    )


def build_full_vgg(
    num_classes: int,
    pool_cfg: PoolConfig,
    in_channels: int = 3,
) -> FMPVGG:
    """Build the full-size (supernet) VGG using pool config defaults (legacy)."""
    arch = _get_vgg_arch_cfg(pool_cfg)
    spec = ClientSpec(
        width_ratio=1.0,
        depth=len(arch["stage_widths"]),
    )
    return build_fmp_vgg(num_classes, spec, pool_cfg, in_channels)
