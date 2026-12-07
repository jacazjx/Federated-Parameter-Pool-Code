"""FMP Federated Training Loop v2 — type-separated block pool.

Single-process simulator that:
1. Creates the largest model variant as the backbone → decomposes into BlockPool.
2. Each round, samples clients with heterogeneous device types (variant names).
3. For each client: build sub-model → assemble params from pool → local train → submit.
4. After all clients: block-level async FedAvg aggregation.
5. Evaluate sub-models of each device type + full model.

Supported architectures: resnet, resnet_coupled, resnet_fiarse, vgg, decoder.

Usage:
    python -m fmp.fmp_train --config experiments/fmp_cifar10.json
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from fmp.io import write_json
from fmp.revision_metrics import profile_model, should_evaluate, step_metrics, summarize


def tprint(*args, **kwargs) -> None:
    """Drop-in replacement for print() that prepends an ISO-8601 timestamp."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if args:
        args = (f"[{ts}] {args[0]}",) + args[1:]
    print(*args, **kwargs)


# =========================================================================
# Config
# =========================================================================
@dataclass
class FMPConfig:
    dataset: str = "cifar10"
    arch: str = "resnet"  # architecture family: resnet | resnet_coupled | resnet_fiarse | vgg | decoder
    num_classes: int = 10
    vocab_size: int = 100  # for decoder arch (synthetic math: prime + 3)
    num_clients: int = 100
    sample_frac: float = 0.1
    rounds: int = 200
    local_epochs: int = 5
    batch_size: int = 50
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_decay: float = 0.998  # per-round multiplicative LR decay (1.0 = no decay)
    grad_clip: float = 10.0  # max gradient norm (0 = no clipping)
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 2
    optimizer: str = "sgd"
    agg_mode: str = "sync"  # "sync" | "async" | "importance_sync" | "importance_pr_sync" | "importance_ccpr_sync"
    agg_tau: float = 1.0  # temperature for importance-aware aggregation
    agg_alpha: float = 1.0  # projection reward coefficient for PR aggregation
    agg_beta: float = 1.0  # residual penalty coefficient for PR aggregation
    agg_eps: float = 1e-12  # numerical stability constant for PR aggregation
    agg_k0: float = 0.25  # coverage-confidence saturation constant for CCPR aggregation
    width_scaling_alpha: float = 0.0  # Width-aware agg scaling exponent (0=disabled, 0.5=theory)
    lr_width_scaling_beta: float = 0.0  # Per-tier LR scaling: lr_c = lr * width_ratio^(-beta) (0=disabled, 0.5=μP-style)
    use_scaler: bool = False  # Width-compensation scaler (HeteroFL-style): activations / width_ratio
    block_selector: str = (
        "prefix"  # "prefix" | "random" | "uniform" | "balanced" | "rl_v4"
    )
    layer_selector: str = "prefix"  # "prefix" | "random" | "uniform"
    block_size_G: int = 16  # block granularity (channels per block); ablation: 2/4/8/16
    norm_type: str = "bn"  # normalization layer: "bn" (BatchNorm2d) | "gn" (GroupNorm) | "in" (InstanceNorm2d)
    rl_warmup_rounds: int = 0  # warmup rounds for RLSelectorV4 (0 = no warmup)
    async_min_updates: int = (
        3  # async mode: min client contributions before aggregating a block
    )
    async_max_staleness: int = (
        10  # async mode: force-aggregate after this many rounds (0 = disabled)
    )

    # Client sampler
    client_sampler: str = "random"  # "random" | "uncertainty"
    sampler_tau: float = 0.7
    sampler_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "rarity": 0.35,
            "novelty": 0.25,
            "uncertainty": 0.25,
            "recent": 0.15,
        }
    )
    sampler_epsilon: float = 0.1

    shared_init_path: Optional[str] = None
    shared_client_variants_path: Optional[str] = None
    shared_round_clients_path: Optional[str] = None
    partition_path: Optional[str] = None
    eval_schedule: str = "every"
    checkpoint_rounds: Optional[List[int]] = None
    distill_every_n_steps: int = 1

    # Cross-tier distillation
    use_distill: bool = False
    distill_mode: str = "small_from_large"  # "small_from_large" | "next_tier"
    distill_scheme_b: bool = False  # local shrink auxiliary model
    distill_temp: float = 4.0
    distill_lambda: float = 1.0
    distill_rampup_rounds: int = 300  # Gaussian ramp-up: 0→1 over this many rounds
    distill_aux_ce_weight: float = 1.0
    distill_merge_alpha: float = 0.5
    distill_direction: str = "both"  # "both" | "t2s" | "s2t"

    # Device heterogeneity: 4-tier (tiny/small/base/large), uniform distribution
    # Following HeteroFL/DepthFL/ScaleFL convention
    device_types: List[dict] = field(
        default_factory=lambda: [
            {"variant": "tiny", "proportion": 0.25},
            {"variant": "small", "proportion": 0.25},
            {"variant": "base", "proportion": 0.25},
            {"variant": "large", "proportion": 0.25},
        ]
    )

    # ViT-specific
    img_size: int = 64
    patch_size: int = 8

    # Importance smoothing (for FixedImportanceSelector / norm_topk)
    importance_smoothing: str = "none"  # "none" | "norm_clip" | "shrinkage" | "ema"
    importance_smoothing_params: Dict[str, float] = field(default_factory=dict)
    importance_metric: str = "weight"  # "weight" (||w||_p) | "delta" (||Δw||_p)
    importance_norm_ord: int = 2  # norm order for importance: 1 (L1) or 2 (L2)

    # RQ1 Strategy A: Tier-aware aggregation weighting
    tier_weight_mode: str = "none"  # "none" | "linear" | "quadratic"

    # RQ1 Strategy C: Partial block isolation (suffix blocks per-tier private)
    block_isolation_threshold: int = -1  # block index >= threshold are tier-private (-1 = disabled)

    # Analysis / instrumentation
    analysis_gradient_conflict: bool = False  # enable per-tier gradient conflict logging
    analysis_selection_log: bool = False  # record actual dispatch coordinates for revision diagnostics
    analysis_conflict_log_every: int = 10     # log conflict stats every N rounds
    analysis_block_sharing: bool = False       # enable shared vs private block analysis
    analysis_sharing_log_every: int = 10      # log sharing stats every N rounds
    analysis_block_timeseries: bool = False   # enable per-block time series CSV (Matthew effect)
    analysis_block_correlation: bool = False   # enable inter-block cosine similarity analysis
    analysis_manifold: bool = False           # enable manifold geometry analysis
    analysis_manifold_every: int = 50         # compute manifold metrics every N rounds
    analysis_manifold_n_samples: int = 500    # probe dataset size for manifold analysis


def load_fmp_config(path: str | Path) -> FMPConfig:
    with open(path) as f:
        d = json.load(f)
    cfg = FMPConfig()
    for k, v in d.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def _is_public_resnet_coupled_arch(arch: str) -> bool:
    return arch.lower() in {"resnet_coupled", "resnet_fiarse"}


# =========================================================================
# RQ1 Strategy A: Tier-aware aggregation weighting
# =========================================================================

_TIER_WEIGHT_FACTORS: Dict[str, Dict[str, float]] = {
    "linear": {"tiny": 0.5, "small": 0.75, "base": 1.0, "large": 1.5},
    "quadratic": {"tiny": 0.25, "small": 0.5, "base": 0.75, "large": 1.0},
}


def _get_tier_weight_factor(variant_name: str, mode: str) -> float:
    """Return a tier-dependent weight multiplier for aggregation.

    Parameters
    ----------
    variant_name : str
        Client variant name (e.g. "tiny", "small", "base", "large",
        or "w1".."w4" aliases).
    mode : str
        Weighting mode from config.  "none" → 1.0 (no reweighting).
        "linear" → larger tiers get proportionally higher weight.
        "quadratic" → similar but with steeper drop-off for small tiers.
    """
    if not mode or mode == "none":
        return 1.0
    # Normalise variant aliases (w1→tiny, w2→small, etc.)
    _alias = {"w1": "tiny", "w2": "small", "w3": "base", "w4": "large",
              "d1": "tiny", "d2": "small", "d3": "base", "d4": "large",
              "wd1": "tiny", "wd2": "small", "wd3": "base", "wd4": "large"}
    canonical = _alias.get(variant_name, variant_name)
    factors = _TIER_WEIGHT_FACTORS.get(mode, {})
    return factors.get(canonical, 1.0)


def _distill_rampup(current_round: int, base_lambda: float, rampup_rounds: int) -> float:
    """Gaussian ramp-up schedule for distillation weight (DepthFL-style).

    Returns base_lambda * rampup_factor, where rampup_factor goes from ~0 to 1
    over `rampup_rounds` following exp(-5 * phase^2).
    """
    if rampup_rounds <= 0 or base_lambda <= 0:
        return base_lambda
    import math
    current = min(current_round, rampup_rounds)
    phase = 1.0 - current / rampup_rounds
    return base_lambda * math.exp(-5.0 * phase * phase)


def _pool_aggregate_kwargs(cfg: FMPConfig, current_round: int) -> Dict[str, Any]:
    return {
        "mode": cfg.agg_mode,
        "min_updates": cfg.async_min_updates,
        "max_staleness": cfg.async_max_staleness,
        "current_round": current_round,
        "importance_tau": cfg.agg_tau,
        "importance_alpha": cfg.agg_alpha,
        "importance_beta": cfg.agg_beta,
        "importance_eps": cfg.agg_eps,
        "importance_k0": cfg.agg_k0,
    }


def _project_importance_snapshot_to_client_teacher(
    blk_selector: Any,
    selection_plan: Dict[str, Any],
) -> Dict[str, List[float]]:
    blk_state = getattr(blk_selector, "state_dict", lambda: {})()
    importance_snapshot = blk_state.get("importance")
    if not isinstance(importance_snapshot, dict):
        return {}

    projected_snapshot: Dict[str, List[float]] = {}
    layer_map = cast(Dict[int, int], selection_plan.get("layer_map", {}))

    context_selections = cast(
        Dict[str, List[int]], selection_plan.get("context_selections", {})
    )
    for context in ("resnet_coupled:stem", "resnet_coupled:head"):
        scores = importance_snapshot.get(context)
        selected = context_selections.get(context)
        if scores is None or selected is None:
            continue
        projected_snapshot[context] = [float(scores[idx]) for idx in selected]

    layer_selections = cast(
        Dict[int, List[int]], selection_plan.get("layer_selections", {})
    )
    for flat_idx, selected in layer_selections.items():
        global_context = f"resnet_coupled:layer{flat_idx}"
        scores = importance_snapshot.get(global_context)
        if scores is None:
            continue
        if flat_idx not in layer_map:
            raise ValueError(
                f"missing local layer remap for projected context: {global_context}"
            )
        local_flat_idx = layer_map[flat_idx]
        local_context = f"resnet_coupled:layer{local_flat_idx}"
        projected_snapshot[local_context] = [float(scores[idx]) for idx in selected]

    return projected_snapshot


# =========================================================================
# Architecture dispatchers  (v2 API)
# =========================================================================


def _build_pool(cfg: FMPConfig, backbone_state=None):
    """Build schema, backbone, and pool wrapper for the given architecture.

    Returns
    -------
    pool : wrapper around BlockPool (or BlockPool directly for BERT)
    """
    arch = cfg.arch.lower()

    def _resnet_schema_block_size_g() -> int:
        if (
            _is_public_resnet_coupled_arch(arch)
            and cfg.block_selector.lower() == "adapt_g_s1"
        ):
            return 1
        return cfg.block_size_G

    if arch == "vgg":
        from fmp.fmp_vgg import (
            build_vgg_schema,
            build_vgg_backbone,
            VGGBlockPoolWrapper,
        )

        schema = build_vgg_schema(num_classes=cfg.num_classes)
        backbone = build_vgg_backbone(num_classes=cfg.num_classes)
        pool = VGGBlockPoolWrapper.from_model(backbone, schema)
        return pool

    if arch == "decoder":
        from fmp.fmp_decoder import (
            build_decoder_schema,
            build_decoder_backbone,
            DecoderBlockPoolWrapper,
        )

        schema = build_decoder_schema(
            vocab_size=cfg.vocab_size,
            num_classes=cfg.num_classes,
        )
        backbone = build_decoder_backbone(
            vocab_size=cfg.vocab_size,
            num_classes=cfg.num_classes,
        )
        pool = DecoderBlockPoolWrapper.from_model(backbone, schema)
        return pool

    if arch == "resnet" or _is_public_resnet_coupled_arch(arch):
        from fmp.fmp_resnet import (
            build_resnet_schema,
            build_resnet_backbone,
            ResNetBlockPoolWrapper,
        )

        schema = build_resnet_schema(
            num_classes=cfg.num_classes, block_size_G=_resnet_schema_block_size_g()
        )
        backbone = build_resnet_backbone(num_classes=cfg.num_classes, norm_type=cfg.norm_type)
        if backbone_state is None and cfg.shared_init_path is not None:
            backbone_state = torch.load(cfg.shared_init_path, map_location="cpu", weights_only=True)
        if backbone_state is not None:
            backbone.load_state_dict(backbone_state)
        pool = ResNetBlockPoolWrapper.from_model(backbone, schema)
        return pool

    raise ValueError(f"Unknown architecture: {cfg.arch!r}")


def _get_variant_spec(cfg: FMPConfig, variant: str, dt: dict | None = None):
    """Return a ClientSpec for a named variant of the given architecture.

    If ``dt`` contains explicit ``width_ratio`` and ``stage_depths`` fields they take
    priority over the named-variant lookup (resnet / resnet_coupled / resnet_fiarse only).
    This lets configs specify custom width+depth combos without adding new
    variant names:

        {"variant": "d2", "width_ratio": 1.0, "stage_depths": [2,2,1,1], "proportion": 0.25}
    """
    from fmp.module_pool import ClientSpec

    arch = cfg.arch.lower()

    # Explicit width + depth override (resnet family only)
    if (
        dt
        and "stage_depths" in dt
        and (arch == "resnet" or _is_public_resnet_coupled_arch(arch))
    ):
        from fmp.fmp_resnet import LARGE_WIDTHS

        stage_depths: list = list(dt["stage_depths"])
        block_size_G: int = cfg.block_size_G
        if "width_ratio" not in dt:
            raise ValueError(
                "ResNet explicit override requires width_ratio; n_h-only overrides are unsupported."
            )

        width_ratio = float(dt["width_ratio"])
        n_h = int(width_ratio * LARGE_WIDTHS[0] / block_size_G)
        n_layers = sum(stage_depths)
        stage_channels = [int(round(width_ratio * w)) for w in LARGE_WIDTHS]
        return ClientSpec(
            n_h=n_h,
            n_i=n_h,
            n_layers=n_layers,
            width_ratio=width_ratio,
            depth=n_layers,
            num_labels=cfg.num_classes,
            resnet_stage_depths=stage_depths,
            resnet_stage_channels=stage_channels,
        )

    if arch == "resnet":
        from fmp.fmp_resnet import resnet_variant_spec

        return resnet_variant_spec(
            variant, num_classes=cfg.num_classes, block_size_G=cfg.block_size_G
        )

    if arch == "vgg":
        from fmp.fmp_vgg import vgg_variant_spec

        return vgg_variant_spec(variant, num_classes=cfg.num_classes)

    if arch == "decoder":
        from fmp.fmp_decoder import decoder_variant_spec

        return decoder_variant_spec(variant, num_classes=cfg.num_classes)

    if _is_public_resnet_coupled_arch(arch):
        from fmp.fmp_resnet import resnet_variant_spec

        return resnet_variant_spec(
            variant, num_classes=cfg.num_classes, block_size_G=cfg.block_size_G
        )

    raise ValueError(f"Unknown architecture: {cfg.arch!r}")


def _build_submodel(cfg: FMPConfig, spec, variant: Optional[str] = None) -> nn.Module:
    """Build a sub-model matching a ClientSpec."""
    arch = cfg.arch.lower()
    scaler_rate = spec.width_ratio if cfg.use_scaler else 1.0

    if arch == "resnet":
        from fmp.fmp_resnet import build_resnet_submodel

        return build_resnet_submodel(
            cfg.num_classes, spec, block_size_G=cfg.block_size_G,
            scaler_rate=scaler_rate, norm_type=cfg.norm_type,
        )

    if arch == "vgg":
        from fmp.fmp_vgg import build_vgg_submodel

        return build_vgg_submodel(cfg.num_classes, spec)

    if arch == "decoder":
        from fmp.fmp_decoder import build_decoder_submodel

        return build_decoder_submodel(cfg.vocab_size, cfg.num_classes, spec)

    if _is_public_resnet_coupled_arch(arch):
        from fmp.fmp_resnet import build_resnet_submodel

        return build_resnet_submodel(
            cfg.num_classes, spec, block_size_G=cfg.block_size_G,
            scaler_rate=scaler_rate, norm_type=cfg.norm_type,
        )

    raise ValueError(f"Unknown architecture: {cfg.arch!r}")


# =========================================================================
# Helpers
# =========================================================================
def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_nlp(arch: str) -> bool:
    # decoder uses (x, y) tensors like CV; no NLP-specific batch handling needed
    return False


def _assign_device_types(
    num_clients: int,
    device_types: List[dict],
    seed: int,
) -> List[str]:
    """Assign each client a variant name based on device type proportions.

    Returns a list of variant names, one per client.
    """
    g = torch.Generator()
    g.manual_seed(seed)

    cum = []
    total = sum(dt["proportion"] for dt in device_types)
    running = 0.0
    for dt in device_types:
        running += dt["proportion"] / total
        cum.append(running)

    variants: List[str] = []
    for _ in range(num_clients):
        r = torch.rand(1, generator=g).item()
        chosen = device_types[-1]
        for i, dt in enumerate(device_types):
            if r <= cum[i]:
                chosen = dt
                break
        variants.append(chosen["variant"])
    return variants


def load_client_variants(cfg):
    if cfg.shared_client_variants_path is None:
        return _assign_device_types(cfg.num_clients, cfg.device_types, cfg.seed + 1000)
    tier_indices = json.loads(Path(cfg.shared_client_variants_path).read_text())
    if len(tier_indices) != cfg.num_clients:
        raise ValueError("Shared tier assignment and configured client count differ")
    return [cfg.device_types[k]["variant"] for k in tier_indices]


def load_round_clients(cfg):
    if cfg.shared_round_clients_path is None:
        return None
    return json.loads(Path(cfg.shared_round_clients_path).read_text())


# =========================================================================
# Evaluation
# =========================================================================
@torch.no_grad()
def evaluate_cv(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate accuracy and loss for CV models."""
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += crit(logits, y).item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_nlp(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate accuracy and loss for BERT-style NLP models."""
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids, attention_mask, token_type_ids, labels=labels)
        loss_sum += outputs.loss.item() * labels.size(0)
        pred = outputs.logits.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    is_nlp: bool = False,
) -> Tuple[float, float]:
    if is_nlp:
        return evaluate_nlp(model, loader, device)
    return evaluate_cv(model, loader, device)


# =========================================================================
# Local training
# =========================================================================
def _local_train_cv(
    model: nn.Module,
    train_ds,
    indices: List[int],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    device: torch.device,
    num_workers: int,
    optimizer_name: str = "sgd",
    collate_fn: Optional[Callable] = None,
    grad_clip: float = 0.0,
    # Self-distillation (Scheme B: per-stage random early exit)
    distill_scheme_b: bool = False,
    distill_every_n_steps: int = 1,
    variant_specs: Optional[Dict[str, Any]] = None,
    distill_temp: float = 4.0,
    distill_lambda: float = 1.0,
    distill_generator: Optional[torch.Generator] = None,
    local_mask_plan: Optional[Dict[str, Any]] = None,
    variant_name: Optional[str] = None,
    block_size_G: int = 16,
    importance_snapshot: Optional[Dict[str, List[float]]] = None,
    distill_merge_alpha: float = 0.5,
    distill_aux_ce_weight: float = 1.0,
    distill_direction: str = "both",
) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, float]]:
    from fmp.distill import (
        compute_student_channel_indices,
        compute_student_channel_indices_from_importance,
        kd_loss,
        sample_local_width_student_variant,
        shallow_forward,
        student_forward_through_teacher,
    )
    from fmp.local_mask import apply_local_mask, enforce_local_mask

    model = copy.deepcopy(model)
    if local_mask_plan is not None:
        apply_local_mask(model, local_mask_plan)

    if distill_every_n_steps < 1:
        raise ValueError("distill_every_n_steps must be positive")
    use_distill_base = distill_scheme_b
    is_w_variant = variant_name in {
        "tiny",
        "small",
        "base",
        "large",
        "w1",
        "w2",
        "w3",
        "w4",
    }
    is_d_variant = variant_name in {"d1", "d2", "d3", "d4"}
    is_wd_variant = variant_name in {"wd1", "wd2", "wd3", "wd4"}
    use_width_student = use_distill_base and (is_w_variant or is_wd_variant)

    # Shared-parameter width distillation (Eq.16): compute channel indices
    # for the student sub-network within the teacher, instead of building
    # a separate nn.Module.  Gradients flow back to the teacher via autograd.
    student_indices: Optional[Dict[str, Any]] = None
    if use_width_student:
        student_variant = sample_local_width_student_variant(
            cast(str, variant_name),
            generator=distill_generator,
            variant_specs=variant_specs,
        )
        if student_variant is not None:
            if importance_snapshot is not None:
                student_indices = compute_student_channel_indices_from_importance(
                    model,
                    student_variant,
                    block_size_G,
                    importance_snapshot,
                    variant_specs=variant_specs,
                )
            else:
                student_indices = compute_student_channel_indices(
                    model,
                    student_variant,
                    block_size_G,
                    variant_specs=variant_specs,
                )

    model.to(device)
    model.train()

    subset = Subset(train_ds, indices)
    # NOTE: num_workers=0 avoids per-client fork overhead (17s for 2 rounds
    # in profiling). For CIFAR-scale datasets, data loading is not the
    # bottleneck so forking workers provides negligible speedup while
    # the posix.fork + _thread.lock overhead is substantial.
    _effective_workers = 0 if num_workers <= 2 else num_workers
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=_effective_workers,
        pin_memory=(device.type == "cuda") and _effective_workers > 0,
        drop_last=False,
        collate_fn=collate_fn,
    )

    if optimizer_name.lower() in ("adam", "adamw"):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "moga":
        from fmp.moga_optimizer import MOGAOptimizer
        opt = MOGAOptimizer(
            model.parameters(), lr=lr, p=2.0,
            momentum=momentum, weight_decay=weight_decay,
        )
    else:
        opt = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    # No separate student optimizer needed: shared-parameter gradient flow
    # means the student loss gradients scatter back to teacher via autograd.
    crit = nn.CrossEntropyLoss()

    dg = distill_generator
    total_local_steps = 0
    nct_active_steps = 0

    n = 0
    loss_sum = 0.0
    ce_loss_sum = 0.0  # C-3 FIX: track CE-only loss separately for RL reward
    t0 = time.time()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)

            logits = model(x)
            ce_loss = crit(logits, y)
            loss = ce_loss

            do_distill = use_distill_base and total_local_steps % distill_every_n_steps == 0
            total_local_steps += 1
            active_path = False

            # Depth self-distillation via teacher shallow_forward:
            # - D variants: always (sole distillation path)
            # - WD variants: always (dual-path with width student below)
            # - W/WD without student (smallest tier): gated by fallback
            if do_distill and (
                is_wd_variant
                or (student_indices is None
                    and (is_d_variant or not use_width_student))
            ):
                logits_s = shallow_forward(model, x, generator=dg)
                if logits_s is not None:
                    active_path = True
                    loss = loss + distill_aux_ce_weight * crit(logits_s, y)
                    if distill_direction in ("both", "t2s"):
                        loss = loss + 0.5 * distill_lambda * kd_loss(
                            logits_s, logits.detach(), distill_temp
                        )
                    if distill_direction in ("both", "s2t"):
                        # Bidirectional KD: teacher also learns from student (averaged)
                        loss = loss + 0.5 * distill_lambda * kd_loss(
                            logits, logits_s.detach(), distill_temp
                        )

            # Width student via shared-parameter forward (Eq.16).
            # The student is a differentiable VIEW of the teacher's
            # parameters, so gradients scatter back to teacher via autograd.
            if do_distill and student_indices is not None:
                active_path = True
                early_exit: Optional[Dict[int, int]] = None
                if is_wd_variant:
                    num_stages_model = getattr(model, "num_stages", 4)
                    student_stage_depths = list(
                        student_indices.get(
                            "stage_depths",
                            [
                                len(getattr(model, f"layer{i + 1}"))
                                for i in range(num_stages_model)
                            ],
                        )
                    )
                    early_exit = {}
                    for si in range(num_stages_model):
                        d = int(student_stage_depths[si])
                        if d > 1:
                            early_exit[si] = int(
                                torch.randint(1, d, (1,), generator=dg).item()
                            )
                        else:
                            early_exit[si] = 1
                logits_student = student_forward_through_teacher(
                    model,
                    x,
                    student_indices,
                    early_exit_depths=early_exit,
                )
                loss = loss + distill_aux_ce_weight * crit(logits_student, y)
                if distill_direction in ("both", "t2s"):
                    loss = loss + 0.5 * distill_lambda * kd_loss(
                        logits_student, logits.detach(), distill_temp
                    )
                if distill_direction in ("both", "s2t"):
                    # Bidirectional KD: teacher also learns from student (averaged)
                    loss = loss + 0.5 * distill_lambda * kd_loss(
                        logits, logits_student.detach(), distill_temp
                    )

            nct_active_steps += int(active_path)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            opt.step()
            if local_mask_plan is not None:
                enforce_local_mask(model)

            bs = y.size(0)
            # C-3 FIX: accumulate CE-only loss for RL reward reporting; full
            # composite loss (ce + kd) is used for backprop above, but the RL
            # selector should only see the clean CE signal to avoid KD term bias.
            ce_loss_sum += ce_loss.item() * bs
            loss_sum += loss.item() * bs
            n += bs

    stats = {
        "total_local_steps": total_local_steps,
        "nct_active_steps": nct_active_steps,
        "train_loss": ce_loss_sum / max(n, 1),  # C-3: pure CE loss for RL reward
        "train_loss_composite": loss_sum / max(n, 1),  # full loss (diagnostic)
        "train_samples": float(n),
        "wall_time_sec": time.time() - t0,
    }
    # No post-training merge needed: shared-parameter gradient flow (Eq.16)
    # means the student loss already updated the teacher's parameters in-place.
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return sd, len(indices), stats


def _local_train_nlp(
    model: nn.Module,
    train_ds,
    indices: List[int],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    device: torch.device,
    num_workers: int,
    optimizer_name: str = "adam",
    collate_fn: Optional[Callable] = None,
    grad_clip: float = 0.0,
) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, float]]:
    model = copy.deepcopy(model)
    model.to(device)
    model.train()

    subset = Subset(train_ds, indices)
    # Force num_workers=0 for NLP: worker processes fork after CUDA context
    # init (.to(device) above), which can cause deadlocks on Linux.
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        collate_fn=collate_fn,
    )

    if optimizer_name.lower() in ("adam", "adamw"):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "moga":
        from fmp.moga_optimizer import MOGAOptimizer
        opt = MOGAOptimizer(
            model.parameters(), lr=lr, p=2.0,
            momentum=momentum, weight_decay=weight_decay,
        )
    else:
        opt = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )

    n = 0
    loss_sum = 0.0
    t0 = time.time()
    for _ in range(epochs):
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            labels = batch["labels"].to(device)

            opt.zero_grad(set_to_none=True)
            outputs = model(input_ids, attention_mask, token_type_ids, labels=labels)
            loss = outputs.loss
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            opt.step()
            bs = labels.size(0)
            loss_sum += loss.item() * bs
            n += bs

    stats = {
        "train_loss": loss_sum / max(n, 1),
        "train_samples": float(n),
        "wall_time_sec": time.time() - t0,
    }
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return sd, len(indices), stats


def local_train(
    model: nn.Module,
    train_ds,
    indices: List[int],
    *,
    is_nlp: bool = False,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    device: torch.device,
    num_workers: int,
    optimizer_name: str = "sgd",
    collate_fn: Optional[Callable] = None,
    grad_clip: float = 0.0,
    # Self-distillation (CV only; ignored for NLP)
    distill_scheme_b: bool = False,
    distill_every_n_steps: int = 1,
    variant_specs: Optional[Dict[str, Any]] = None,
    distill_temp: float = 4.0,
    distill_lambda: float = 1.0,
    distill_generator: Optional[torch.Generator] = None,
    local_mask_plan: Optional[Dict[str, Any]] = None,
    variant_name: Optional[str] = None,
    block_size_G: int = 16,
    importance_snapshot: Optional[Dict[str, List[float]]] = None,
    distill_merge_alpha: float = 0.5,
    distill_aux_ce_weight: float = 1.0,
    distill_direction: str = "both",
) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, float]]:
    if is_nlp:
        return _local_train_nlp(
            model,
            train_ds,
            indices,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            device=device,
            num_workers=num_workers,
            optimizer_name=optimizer_name,
            collate_fn=collate_fn,
            grad_clip=grad_clip,
        )
    return _local_train_cv(
        model,
        train_ds,
        indices,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        device=device,
        num_workers=num_workers,
        optimizer_name=optimizer_name,
        collate_fn=collate_fn,
        grad_clip=grad_clip,
        distill_scheme_b=distill_scheme_b,
        distill_every_n_steps=distill_every_n_steps,
        variant_specs=variant_specs,
        distill_temp=distill_temp,
        distill_lambda=distill_lambda,
        distill_generator=distill_generator,
        local_mask_plan=local_mask_plan,
        variant_name=variant_name,
        block_size_G=block_size_G,
        importance_snapshot=importance_snapshot,
        distill_merge_alpha=distill_merge_alpha,
        distill_aux_ce_weight=distill_aux_ce_weight,
        distill_direction=distill_direction,
    )


def _make_block_selector(
    name: str,
    *,
    seed: int = 42,
    rl_warmup_rounds: int = 0,
    importance_smoothing: str = "none",
    importance_smoothing_params: Optional[Dict[str, float]] = None,
):
    """Factory kept for backward compatibility with legacy tests/configs."""
    from fmp.module_pool import (
        AdaptiveGNormSelectorS1,
        BalancedSelector,
        FixedImportanceSelector,
        PrefixSelector,
        RLSelector,
        RLSelectorV4,
        RandomSelector,
        UniformSelector,
    )

    key = (name or "prefix").lower()
    mapping = {
        "prefix": lambda: PrefixSelector(),
        "random": lambda: RandomSelector(seed=seed),
        "uniform": lambda: UniformSelector(),
        "balanced": lambda: BalancedSelector(seed=seed),
        "norm_topk": lambda: FixedImportanceSelector(
            smoothing=importance_smoothing,
            smoothing_params=importance_smoothing_params,
        ),
        "adapt_g_s1": lambda: AdaptiveGNormSelectorS1(),
        "rl": lambda: RLSelector(seed=seed, warmup_rounds=rl_warmup_rounds),
        "rl_v4": lambda: RLSelectorV4(seed=seed, warmup_rounds=rl_warmup_rounds),
    }
    if key not in mapping:
        raise ValueError(f"Unknown block selector: {name!r}")
    return mapping[key]()


def _make_layer_selector(name: str):
    """Factory kept for backward compatibility with legacy tests/configs."""
    from fmp.module_pool import (
        PrefixLayerSelector,
        RandomLayerSelector,
        UniformLayerSelector,
    )

    key = (name or "prefix").lower()
    if key == "arch":
        return None
    mapping = {
        "prefix": lambda: PrefixLayerSelector(),
        "random": lambda: RandomLayerSelector(),
        "uniform": lambda: UniformLayerSelector(),
    }
    if key not in mapping:
        raise ValueError(f"Unknown layer selector: {name!r}")
    return mapping[key]()


# =========================================================================
# Main training loop (v2)
# =========================================================================
def run_fmp(
    *,
    cfg: FMPConfig,
    train_ds,
    test_ds,
    client_indices: List[List[int]],
    collate_fn: Optional[Callable] = None,
    on_round_end: Optional[Callable[[Dict[str, float]], None]] = None,
    # --- checkpoint / resume ---
    start_round: int = 1,
    initial_history: Optional[List[Dict[str, float]]] = None,
    pool_state: Optional[Dict] = None,
    on_checkpoint: Optional[Callable[[int, Dict, List[Dict[str, float]]], None]] = None,
    checkpoint_interval: int = 50,
    output_dir: Optional[str | Path] = None,
) -> List[Dict[str, float]]:
    """Run FMP federated training with v2 block pool.

    Parameters
    ----------
    cfg : FMPConfig
        Full experiment configuration.
    train_ds : Dataset
        Training dataset.
    test_ds : Dataset
        Test/validation dataset.
    client_indices : list[list[int]]
        Per-client data indices.
    collate_fn : callable, optional
        Custom collate function (needed for NLP).
    start_round : int, optional
        First round number (1-indexed). Set to ``resume_round + 1`` when
        resuming from a checkpoint. Default: 1.
    initial_history : list[dict], optional
        Per-round metrics from previous runs (prepended to the returned list).
    pool_state : dict, optional
        Serialised pool state from ``BlockPool.state_dict()`` to restore
        before training begins. Must match the pool schema for ``cfg``.
    on_checkpoint : callable, optional
        Called every ``checkpoint_interval`` rounds (and at the final round)
        with ``(round_completed, pool_state_dict, full_history)``.
        Responsible for persisting to disk.
    checkpoint_interval : int, optional
        How often (in rounds) to invoke ``on_checkpoint``. Default: 50.
    output_dir : str or Path, optional
        Directory for analysis output files (manifold CSVs etc.).
        Falls back to ``outputs_root() / "analysis"`` when not provided.

    Returns
    -------
    list[dict]
        Per-round metrics (includes ``initial_history`` prepended).
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    nlp = _is_nlp(cfg.arch)

    # 1) Build the pool
    tprint(f"Building {cfg.arch} block pool ...", flush=True)
    backbone_state = pool_state.get("backbone") if pool_state is not None else None
    pool = _build_pool(cfg, backbone_state)
    if pool_state is not None and backbone_state is None:
        pool.load_state_dict(pool_state)
        tprint(
            f"  Restored pool from checkpoint (resuming from round {start_round})",
            flush=True,
        )
    algo_state: Dict[str, Any] = {}
    if isinstance(pool_state, dict):
        maybe_algo = pool_state.get("_algo_state")
        if isinstance(maybe_algo, dict):
            algo_state = maybe_algo
    pool_params = pool.total_params()
    if isinstance(pool_params, tuple):
        tprint(
            f"  Pool params: {pool_params[0]:,} (LoRA) / {pool_params[1]:,} (backbone)",
            flush=True,
        )
    else:
        tprint(f"  Pool params: {pool_params:,}", flush=True)

    # 2) Assign device types (variant names) to clients
    client_variants = load_client_variants(cfg)
    shared_round_clients = load_round_clients(cfg)
    # Count distribution
    type_counts: Dict[str, int] = {}
    for v in client_variants:
        type_counts[v] = type_counts.get(v, 0) + 1
    tprint(f"  Client variant distribution: {type_counts}", flush=True)

    # 3) Pre-build ClientSpecs (one per variant)
    variant_specs: Dict[str, Any] = {}
    for dt in cfg.device_types:
        vname = dt["variant"]
        if vname not in variant_specs:
            variant_specs[vname] = _get_variant_spec(cfg, vname, dt)

    tiers = list(variant_specs)
    if output_dir is not None and cfg.shared_init_path is not None:
        with torch.random.fork_rng(devices=[]):
            profiles = {v: profile_model(_build_submodel(cfg, spec))
                        for v, spec in variant_specs.items()}
        write_json(Path(output_dir) / "resource_profile.json", {
            "global_pool_params": max(p["stored_params"] for p in profiles.values()),
            "global_pool_padded_scalar_slots": pool_params,
            "tiers": profiles,
            "flops_convention": "Two FLOPs per convolution or linear MAC, per 32x32 input",
        })

    # 4) Test loader
    _no_workers = cfg.arch.lower() == "decoder"
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=0 if _no_workers else cfg.num_workers,
        pin_memory=(device.type == "cuda") and not _no_workers,
        collate_fn=collate_fn,
    )

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    # Build block selector
    sel_name = cfg.block_selector.lower()
    blk_selector = _make_block_selector(
        sel_name,
        seed=cfg.seed + 2000,
        rl_warmup_rounds=cfg.rl_warmup_rounds,
        importance_smoothing=cfg.importance_smoothing,
        importance_smoothing_params=cfg.importance_smoothing_params or None,
    )
    blk_sd = algo_state.get("blk_selector")
    if isinstance(blk_sd, dict) and hasattr(blk_selector, "load_state_dict"):
        blk_selector.load_state_dict(blk_sd)
        tprint("  Restored block-selector state from checkpoint", flush=True)
    tprint(f"  Block selector: {sel_name} ({type(blk_selector).__name__})", flush=True)

    # Build layer selector
    lsel_name = cfg.layer_selector.lower()
    lyr_selector = _make_layer_selector(lsel_name)
    tprint(f"  Layer selector: {lsel_name} ({type(lyr_selector).__name__})", flush=True)

    # Client sampler
    from fmp.client_sampler import (
        ClientSamplerState,
        load_sampler_state,
        sample_clients,
        sampler_state_dict,
        update_sampler_state,
    )

    use_uncertainty_sampler = cfg.client_sampler.lower() == "uncertainty"
    sampler_state = None
    if use_uncertainty_sampler:
        sampler_state = ClientSamplerState.create(cfg.num_clients)
        sampler_sd = algo_state.get("client_sampler")
        if isinstance(sampler_sd, dict):
            sampler_state = load_sampler_state(sampler_sd)
            tprint("  Restored client-sampler state from checkpoint", flush=True)
        tprint("  Client sampler: uncertainty-aware", flush=True)
    else:
        tprint("  Client sampler: random", flush=True)

    # Distillation setup (Scheme B only: per-stage random early-exit self-distill)
    # Older paper configs use scheme_b alone; shared-protocol controls also
    # have an explicit master switch to distinguish CE-only from NCT.
    use_distill = cfg.distill_scheme_b and (cfg.shared_init_path is None or cfg.use_distill)
    if use_distill:
        distill_g = torch.Generator()
        distill_g.manual_seed(cfg.seed + 9999)
        tprint(
            f"  Distillation: self-distill (scheme_b) "
            f"lambda={cfg.distill_lambda} temp={cfg.distill_temp} "
            f"direction={cfg.distill_direction}",
            flush=True,
        )
    else:
        distill_g = None

    history: List[Dict[str, float]] = list(initial_history) if initial_history else []
    m = max(1, int(round(cfg.sample_frac * cfg.num_clients)))

    # Flags for pool interface variants
    is_lora = False  # vit_lora/bert_lora removed
    is_moe = False  # resnet_moe removed
    is_coupled = _is_public_resnet_coupled_arch(cfg.arch)
    block_importance_updater = None
    _use_delta_importance = (cfg.importance_metric == "delta")
    _pool_snapshot_for_delta: Optional[Dict] = None

    if is_coupled and sel_name == "adapt_g_s1":
        from fmp.fmp_resnet import set_adaptive_g_importance

        block_importance_updater = set_adaptive_g_importance
        if not isinstance(blk_sd, dict):
            block_importance_updater(cast(Any, pool), cast(Any, blk_selector))
    elif is_coupled and sel_name == "norm_topk":
        from fmp.fmp_resnet import set_resnet_block_importance
        _imp_norm_ord = cfg.importance_norm_ord

        def block_importance_updater(p, s):
            set_resnet_block_importance(p, s, norm_ord=_imp_norm_ord)

        if not isinstance(blk_sd, dict):
            block_importance_updater(cast(Any, pool), cast(Any, blk_selector))

    # Gradient conflict analyzer (RQ1 instrumentation)
    grad_analyzer = None
    conflict_csv_path = None
    if cfg.analysis_gradient_conflict and is_coupled:
        from fmp.gradient_analysis import GradientConflictAnalyzer
        from fmp.paths import outputs_root
        grad_analyzer = GradientConflictAnalyzer(
            pool, log_every=cfg.analysis_conflict_log_every
        )
        # Create CSV in the outputs directory (caller manages the run directory,
        # so we put the CSV in a well-known location under outputs/)
        _analysis_dir = outputs_root() / "analysis"
        _analysis_dir.mkdir(parents=True, exist_ok=True)
        _ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        conflict_csv_path = _analysis_dir / f"gradient_conflict_{_ts}.csv"
        conflict_csv_path.write_text(grad_analyzer.summary_csv_header() + "\n")
        tprint(f"  Gradient conflict analysis: ENABLED → {conflict_csv_path}", flush=True)

    # Block sharing analyzer (RQ1 instrumentation)
    sharing_analyzer = None
    sharing_csv_path = None
    if cfg.analysis_block_sharing and is_coupled:
        from fmp.block_sharing_analysis import BlockSharingAnalyzer
        from fmp.paths import outputs_root as _sharing_outputs_root
        sharing_analyzer = BlockSharingAnalyzer(n_tiers=len(cfg.device_types))
        _sharing_dir = _sharing_outputs_root() / "analysis"
        _sharing_dir.mkdir(parents=True, exist_ok=True)
        _sharing_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        sharing_csv_path = _sharing_dir / f"block_sharing_{_sharing_ts}.csv"
        tprint(f"  Block sharing analysis: ENABLED → {sharing_csv_path}", flush=True)


    # Per-block time series CSV (Matthew effect analysis)
    timeseries_csv_path = None
    if cfg.analysis_block_timeseries and is_coupled and grad_analyzer is None:
        tprint("WARNING: analysis_block_timeseries requires analysis_gradient_conflict=True; timeseries disabled.", flush=True)
    if cfg.analysis_block_timeseries and is_coupled and grad_analyzer is not None:
        from fmp.paths import outputs_root as _ts_outputs_root
        _ts_dir = _ts_outputs_root() / "analysis"
        _ts_dir.mkdir(parents=True, exist_ok=True)
        _ts_stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        timeseries_csv_path = _ts_dir / f"block_timeseries_{_ts_stamp}.csv"
        tprint(f"  Block time series analysis: ENABLED → {timeseries_csv_path}", flush=True)

    # Block correlation analyzer (inter-block cosine similarity)
    correlation_csv_path = None
    if cfg.analysis_block_correlation and is_coupled:
        from fmp.paths import outputs_root as _corr_outputs_root
        _corr_dir = _corr_outputs_root() / "analysis"
        _corr_dir.mkdir(parents=True, exist_ok=True)
        _corr_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        correlation_csv_path = _corr_dir / f"block_correlation_{_corr_ts}.csv"
        from fmp.block_correlation_analysis import CSV_HEADER as _corr_csv_header
        correlation_csv_path.write_text(_corr_csv_header + "\n")
        tprint(f"  Block correlation analysis: ENABLED → {correlation_csv_path}", flush=True)

    # Manifold geometry analyzer
    manifold_analyzer = None
    manifold_metrics_csv = None
    manifold_cka_csv = None
    if cfg.analysis_manifold and is_coupled:
        from fmp.manifold_analysis import ManifoldAnalyzer

        # Probe dataloader: first N samples from test set (created once)
        _manifold_n = min(cfg.analysis_manifold_n_samples, len(test_ds))
        _manifold_subset = Subset(test_ds, list(range(_manifold_n)))
        _manifold_loader = DataLoader(
            _manifold_subset,
            batch_size=256,
            shuffle=False,
            num_workers=0 if cfg.arch.lower() == "decoder" else cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_fn,
        )

        # Block names for FMPResNet: layer{1..4}.{0..1}
        _manifold_block_names = [
            f"layer{s}.{b}"
            for s in range(1, 5)
            for b in range(2)
        ]

        manifold_analyzer = ManifoldAnalyzer(
            block_names=_manifold_block_names,
            probe_loader=_manifold_loader,
            device=device,
            max_samples=_manifold_n,
        )

        # Output CSV paths in the run's output directory
        if output_dir is not None:
            _manifold_dir = Path(output_dir)
        else:
            from fmp.paths import outputs_root as _manifold_outputs_root
            _manifold_dir = _manifold_outputs_root() / "analysis"
        _manifold_dir.mkdir(parents=True, exist_ok=True)
        manifold_metrics_csv = _manifold_dir / "manifold_metrics.csv"
        manifold_cka_csv = _manifold_dir / "manifold_cka.csv"
        tprint(f"  Manifold analysis: ENABLED (every {cfg.analysis_manifold_every} rounds)", flush=True)
        tprint(f"    metrics → {manifold_metrics_csv}", flush=True)
        tprint(f"    CKA     → {manifold_cka_csv}", flush=True)

    if "torch_rng" in algo_state:
        torch.set_rng_state(algo_state["torch_rng"])
        g.set_state(algo_state["client_rng"])
        if distill_g is not None:
            distill_g.set_state(algo_state["distill_rng"])

    for rnd in range(start_round, cfg.rounds + 1):
        t_round = time.time()
        _conflict_stats_for_sharing = None  # shared between grad_analyzer and sharing_analyzer

        # Snapshot pool for gradient conflict analysis (only on analysis rounds)
        _is_conflict_round = (rnd % cfg.analysis_conflict_log_every == 0) or (rnd == cfg.rounds)
        if grad_analyzer is not None and _is_conflict_round:
            grad_analyzer.snapshot_pool()

        # Client selection
        if shared_round_clients is not None:
            selected = shared_round_clients[str(rnd)]
        elif use_uncertainty_sampler and sampler_state is not None:
            selected = sample_clients(
                sampler_state,
                client_variants,
                m,
                weights=cfg.sampler_weights,
                tau=cfg.sampler_tau,
                epsilon=cfg.sampler_epsilon,
                generator=g,
            )
        else:
            selected = torch.randperm(cfg.num_clients, generator=g)[:m].tolist()

        # Per-round LR decay
        current_lr = cfg.lr * (cfg.lr_decay ** (rnd - 1))

        train_losses = []
        active_steps = dict.fromkeys(tiers, 0)
        total_steps = dict.fromkeys(tiers, 0)

        # Notify stateful selectors (RL/Bandit) that a new round is starting
        begin_sample_fn = getattr(blk_selector, "begin_sample", None)
        if callable(begin_sample_fn):
            begin_sample_fn(rnd)

        client_losses_round: Dict[int, float] = {}
        client_norms_round: Dict[int, float] = {}

        for cid in selected:
            vname = client_variants[cid]
            spec = variant_specs[vname]
            importance_snapshot = None

            # Assemble sub-model from pool
            selection_plan = None
            local_mask_plan = None
            if is_moe:
                sub_sd, selection_plan = pool.assemble_with_plan(
                    spec, block_selector=blk_selector
                )
                sub_model = _build_submodel(cfg, spec, variant=vname)
                sub_model.load_state_dict(sub_sd, strict=True)
            elif is_coupled:
                # For ResNet, always use ResNetLayerSelector (stage-aware).
                # Generic selectors (prefix/random) do not understand ResNet's
                # layerS.B naming and would assemble wrong parameter sets.
                from fmp.fmp_resnet import ResNetLayerSelector

                _resnet_lsel = ResNetLayerSelector(spec.resnet_stage_depths)
                sub_sd, selection_plan = pool.assemble_with_plan_coupled(
                    spec,
                    block_selector=blk_selector,
                    layer_selector=_resnet_lsel,
                )
                if cfg.arch.lower() == "resnet_fiarse":
                    importance_snapshot = (
                        _project_importance_snapshot_to_client_teacher(
                            blk_selector,
                            selection_plan,
                        )
                        or None
                    )
                sub_model = _build_submodel(cfg, spec)
                sub_model.load_state_dict(sub_sd, strict=True)
            elif is_lora:
                sub_model = pool.assemble(vname, block_selector=blk_selector)
            else:
                sub_sd = pool.assemble(spec, block_selector=blk_selector)
                sub_model = _build_submodel(cfg, spec)
                sub_model.load_state_dict(sub_sd, strict=True)

            if cfg.analysis_selection_log and selection_plan is not None:
                from fmp.io import append_jsonl
                append_jsonl(Path(output_dir) / "dispatch_selections.jsonl", {
                    "round": rnd,
                    "client_id": cid,
                    "variant": vname,
                    "context_selections": selection_plan.get("context_selections", {}),
                    "param_selections": selection_plan.get("param_selections", {}),
                    "layer_map": selection_plan["layer_map"],
                })

            # Record block selections for sharing analysis (only on analysis rounds)
            _is_sharing_round = (rnd % cfg.analysis_sharing_log_every == 0) or (rnd == cfg.rounds)
            if sharing_analyzer is not None and is_coupled and selection_plan is not None and _is_sharing_round:
                ctx_selections = selection_plan.get("context_selections", {})
                ctx_metadata = selection_plan.get("context_metadata", {})
                for ctx, sel_blocks in ctx_selections.items():
                    n_total = None
                    meta = ctx_metadata.get(ctx)
                    if meta is not None:
                        n_total = meta.get("n_g_blocks_total")
                    sharing_analyzer.record_selection(
                        ctx, vname, sel_blocks, n_total=n_total
                    )

            # Local training
            # Per-tier LR scaling (μP-style): lr_c = lr * width_ratio^(-beta)
            tier_lr = current_lr
            if cfg.lr_width_scaling_beta != 0.0 and hasattr(spec, 'width_ratio') and spec.width_ratio > 0:
                tier_lr = current_lr * (spec.width_ratio ** (-cfg.lr_width_scaling_beta))
            updated_sd, n_samples, stats = local_train(
                sub_model,
                train_ds,
                client_indices[cid],
                is_nlp=nlp,
                epochs=cfg.local_epochs,
                batch_size=cfg.batch_size,
                lr=tier_lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                device=device,
                num_workers=cfg.num_workers,
                optimizer_name=cfg.optimizer,
                collate_fn=collate_fn,
                grad_clip=cfg.grad_clip,
                distill_scheme_b=use_distill,
                distill_every_n_steps=cfg.distill_every_n_steps,
                variant_specs=variant_specs if cfg.arch == "resnet" or is_coupled else None,
                distill_temp=cfg.distill_temp,
                distill_lambda=_distill_rampup(rnd, cfg.distill_lambda, cfg.distill_rampup_rounds),
                distill_generator=distill_g,
                local_mask_plan=local_mask_plan,
                variant_name=vname,
                block_size_G=cfg.block_size_G,
                importance_snapshot=importance_snapshot,
                distill_merge_alpha=cfg.distill_merge_alpha,
                distill_aux_ce_weight=cfg.distill_aux_ce_weight,
                distill_direction=cfg.distill_direction,
            )
            if not nlp:
                active_steps[vname] += stats["nct_active_steps"]
                total_steps[vname] += stats["total_local_steps"]
            train_losses.append(stats["train_loss"])
            client_losses_round[cid] = stats["train_loss"]

            # Compute update norm for sampler novelty tracking
            if use_uncertainty_sampler:
                orig_sd = sub_model.state_dict()
                norm_sq = 0.0
                num_params = 0
                for k in updated_sd:
                    if k in orig_sd:
                        diff = updated_sd[k].float() - orig_sd[k].float()
                        norm_sq += diff.pow(2).sum().item()
                        num_params += diff.numel()
                # Use Root Mean Square (RMS) instead of L2 norm to decouple from model size
                client_norms_round[cid] = (norm_sq / max(num_params, 1)) ** 0.5

            # Notify RL selector of this client's training outcome (per-sample feedback)
            finalize_sample_fn = getattr(blk_selector, "finalize_sample", None)
            if callable(finalize_sample_fn):
                finalize_sample_fn(float(stats["train_loss"]), rnd)

            # Submit updated blocks back to pool
            # RQ1-A: tier-aware weight scaling
            _tier_factor = _get_tier_weight_factor(vname, cfg.tier_weight_mode)
            _submit_weight = float(n_samples) * _tier_factor

            if is_moe:
                pool.submit(
                    updated_sd,
                    spec=spec,
                    weight=_submit_weight,
                    selection_plan=selection_plan,
                    current_round=rnd,
                    agg_mode=cfg.agg_mode,
                    width_scaling_alpha=cfg.width_scaling_alpha,
                )
            elif is_coupled:
                pool.submit_with_plan(
                    updated_sd,
                    spec=spec,
                    selection_plan=selection_plan,
                    weight=_submit_weight,
                    current_round=rnd,
                    agg_mode=cfg.agg_mode,
                    width_scaling_alpha=cfg.width_scaling_alpha,
                    block_isolation_threshold=cfg.block_isolation_threshold,
                    variant_name=vname,
                )

            # Record delta for gradient conflict analysis (only on analysis rounds)
            _is_analysis_round = (rnd % cfg.analysis_conflict_log_every == 0) or (rnd == cfg.rounds)
            if grad_analyzer is not None and is_coupled and selection_plan is not None and _is_analysis_round:
                grad_analyzer.record_client_delta(
                    client_id=cid,
                    variant_name=vname,
                    updated_sd=updated_sd,
                    spec=spec,
                    selection_plan=selection_plan,
                    weight=float(n_samples),
                )

            if is_lora:
                pool.submit(
                    sub_model,
                    variant=vname,
                    weight=_submit_weight,
                    block_selector=blk_selector,
                    current_round=rnd,
                )
            elif not is_coupled and not is_moe:
                pool.submit(
                    updated_sd,
                    spec=spec,
                    weight=_submit_weight,
                    block_selector=blk_selector,
                    current_round=rnd,
                    agg_mode=cfg.agg_mode,
                    width_scaling_alpha=cfg.width_scaling_alpha,
                )

        # Update sampler state after round
        if use_uncertainty_sampler and sampler_state is not None:
            update_sampler_state(
                sampler_state,
                selected=selected,
                client_variants=client_variants,
                client_losses=client_losses_round,
                client_update_norms=client_norms_round,
            )

        # Snapshot pool before aggregation (for delta-based importance)
        if _use_delta_importance and is_coupled:
            from fmp.fmp_resnet import snapshot_pool_state
            _pool_snapshot_for_delta = snapshot_pool_state(cast(Any, pool))

        # Aggregate
        pool.aggregate(**_pool_aggregate_kwargs(cfg, rnd))

        # Gradient conflict analysis (only on analysis rounds)
        _is_conflict_round = (rnd % cfg.analysis_conflict_log_every == 0) or (rnd == cfg.rounds)
        if grad_analyzer is not None and _is_conflict_round:
            conflict_stats = grad_analyzer.compute_round_stats(rnd)
            _conflict_stats_for_sharing = conflict_stats
            tprint(grad_analyzer.format_stats(conflict_stats), flush=True)
            if conflict_csv_path:
                with open(conflict_csv_path, "a") as f:
                    f.write(grad_analyzer.summary_csv_row(conflict_stats) + "\n")
            # Per-block time series CSV (Matthew effect)
            if timeseries_csv_path is not None:
                _imp_snapshot = None
                _imp_attr = getattr(blk_selector, "_importance", None)
                if _imp_attr is not None:
                    _imp_snapshot = dict(_imp_attr)
                else:
                    _base_imp = getattr(blk_selector, "_base_importance", None)
                    if _base_imp is not None:
                        _imp_snapshot = dict(_base_imp)
                grad_analyzer.write_block_timeseries_csv(
                    timeseries_csv_path,
                    conflict_stats,
                    importance_snapshot=_imp_snapshot,
                )

            grad_analyzer.reset_round()

        # Block sharing analysis
        if sharing_analyzer is not None:
            # Build importance lookup from the block selector (if it exposes scores)
            _importance_fn = None
            _imp_dict = getattr(blk_selector, "_importance", None) or getattr(blk_selector, "_base_importance", None)
            if _imp_dict and isinstance(_imp_dict, dict):
                def _make_imp_fn(_d: dict) -> Any:
                    def _fn(ctx: str, bidx: int) -> float:
                        scores = _d.get(ctx, [])
                        if 0 <= bidx < len(scores):
                            return float(scores[bidx])
                        return 0.0
                    return _fn
                _importance_fn = _make_imp_fn(_imp_dict)

            _is_sharing_analysis = (rnd % cfg.analysis_sharing_log_every == 0) or (rnd == cfg.rounds)
            if _is_sharing_analysis:
                _sharing_round_stats = _conflict_stats_for_sharing
                sharing_stats = sharing_analyzer.compute_round_stats(
                    rnd, round_stats=_sharing_round_stats, importance_fn=_importance_fn
                )
                tprint(sharing_analyzer.format_stats(sharing_stats), flush=True)
                if sharing_csv_path:
                    sharing_analyzer.write_csv(str(sharing_csv_path), sharing_stats)
            sharing_analyzer.reset_round()

        # Block correlation analysis (post-aggregation)
        if correlation_csv_path is not None:
            if rnd % cfg.analysis_conflict_log_every == 0 or rnd == cfg.rounds:
                from fmp.block_correlation_analysis import (
                    compute_block_correlation,
                    format_correlation_summary,
                    write_correlation_csv,
                )
                _corr_pool = pool.pool if hasattr(pool, 'pool') else pool
                _corr_stats = compute_block_correlation(_corr_pool)
                tprint(format_correlation_summary(rnd, _corr_stats), flush=True)
                write_correlation_csv(str(correlation_csv_path), rnd, _corr_stats)

        if block_importance_updater is not None:
            if _use_delta_importance and _pool_snapshot_for_delta is not None:
                from fmp.fmp_resnet import set_resnet_block_importance_delta
                set_resnet_block_importance_delta(
                    cast(Any, pool), cast(Any, blk_selector), _pool_snapshot_for_delta
                )
            else:
                block_importance_updater(cast(Any, pool), cast(Any, blk_selector))

        # Evaluate each device type
        avg_accs = []
        row: Dict[str, float] = {
            "round": float(rnd),
            "num_selected": float(len(selected)),
            "train_loss_mean": sum(train_losses) / max(len(train_losses), 1),
        }
        if not nlp:
            row.update(step_metrics(tiers, active_steps, total_steps))
        evaluate_this_round = should_evaluate(rnd, cfg.eval_schedule)
        for dt in (cfg.device_types if evaluate_this_round else []):
            vname = dt["variant"]
            spec = variant_specs[vname]
            if is_lora:
                eval_model = pool.assemble(vname)
            elif is_coupled:
                # For RL selectors (V3+), evaluate with the RL's committed
                # policy so the eval model matches what clients trained on.
                # For non-RL selectors, use PrefixSelector for deterministic eval.
                # select() on RL selectors is deterministic (committed policy)
                # and does not mutate meaningful state (only _sample_selected,
                # which is cleared at next begin_sample).
                from fmp.fmp_resnet import ResNetLayerSelector
                from fmp.module_pool import PrefixSelector

                _eval_lsel = ResNetLayerSelector(spec.resnet_stage_depths)
                eval_model = _build_submodel(cfg, spec)
                _eval_blk = (
                    blk_selector
                    if sel_name in {"adapt_g_s1", "norm_topk"}
                    else blk_selector
                    if hasattr(blk_selector, "_committed_policy")
                    or hasattr(blk_selector, "_committed_perm")
                    else PrefixSelector()
                )
                eval_sd, _ = pool.assemble_with_plan_coupled(
                    spec,
                    block_selector=_eval_blk,
                    layer_selector=_eval_lsel,
                )
                eval_model.load_state_dict(eval_sd, strict=True)
                del eval_sd
            else:
                eval_model = _build_submodel(cfg, spec)
                eval_sd = pool.assemble(spec)
                eval_model.load_state_dict(eval_sd, strict=True)
                del eval_sd  # free CPU dict immediately
            eval_model.to(device)
            loss, acc = evaluate(eval_model, test_loader, device, is_nlp=nlp)
            avg_accs.append(acc)
            row[f"acc_{vname}"] = acc
            row[f"loss_{vname}"] = loss
            # Explicitly release GPU memory before next variant to prevent OOM.
            eval_model.cpu()
            del eval_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if avg_accs:
            row["avg_submodel_acc"] = sum(avg_accs) / len(avg_accs)
        row["round_wall_sec"] = time.time() - t_round
        history.append(row)

        # Incremental save callback
        if on_round_end is not None:
            on_round_end(row)

        # Checkpoint callback (every N rounds and at the final round)
        if on_checkpoint is not None:
            is_final = rnd == cfg.rounds
            due = (rnd in cfg.checkpoint_rounds if cfg.checkpoint_rounds is not None
                   else is_final or rnd % checkpoint_interval == 0)
            if due:
                if is_coupled and cfg.checkpoint_rounds is not None:
                    from fmp.fmp_resnet import resnet_variant_spec
                    full = resnet_variant_spec("large", cfg.num_classes, cfg.block_size_G)
                    state, _ = pool.assemble_with_plan_coupled(full)
                    pool_sd = {"backbone": {k: v.clone() for k, v in state.items()}}
                else:
                    pool_sd = pool.state_dict()
                algo_sd: Dict[str, Any] = {}
                if cfg.checkpoint_rounds is not None:
                    algo_sd["torch_rng"] = torch.get_rng_state()
                    algo_sd["client_rng"] = g.get_state()
                    if distill_g is not None:
                        algo_sd["distill_rng"] = distill_g.get_state()
                if hasattr(blk_selector, "state_dict"):
                    algo_sd["blk_selector"] = blk_selector.state_dict()
                if use_uncertainty_sampler and sampler_state is not None:
                    algo_sd["client_sampler"] = sampler_state_dict(sampler_state)
                if history:
                    algo_sd["prev_avg_acc"] = float(
                        history[-1].get("avg_submodel_acc", 0.0)
                    )
                if algo_sd:
                    pool_sd["_algo_state"] = algo_sd
                on_checkpoint(rnd, pool_sd, history)

        # Print summary for this round
        acc_strs = []
        for dt in (cfg.device_types if evaluate_this_round else []):
            vn = dt["variant"]
            acc_strs.append(f"{vn}={row[f'acc_{vn}']:.4f}")

        tprint(
            f"Round {rnd:>3d}/{cfg.rounds} | "
            f"lr={current_lr:.5f} | "
            f"train_loss={row['train_loss_mean']:.4f} | "
            f"{' | '.join(acc_strs)} | "
            f"time={row['round_wall_sec']:.1f}s",
            flush=True,
        )

        # ── Manifold geometry analysis ──────────────────────────────────
        if manifold_analyzer is not None:
            _do_manifold = (
                rnd == 1
                or rnd == cfg.rounds
                or rnd % cfg.analysis_manifold_every == 0
            )
            if _do_manifold:
                with torch.no_grad():
                    _manifold_models: Dict[str, nn.Module] = {}
                    _manifold_all_metrics: Dict[str, list] = {}
                    for dt in cfg.device_types:
                        _m_vname = dt["variant"]
                        _m_spec = variant_specs[_m_vname]
                        from fmp.fmp_resnet import ResNetLayerSelector
                        from fmp.module_pool import PrefixSelector

                        _m_lsel = ResNetLayerSelector(_m_spec.resnet_stage_depths)
                        _m_model = _build_submodel(cfg, _m_spec)
                        _m_blk = (
                            blk_selector
                            if hasattr(blk_selector, "_committed_policy")
                            or hasattr(blk_selector, "_committed_perm")
                            else PrefixSelector()
                        )
                        _m_sd, _ = pool.assemble_with_plan_coupled(
                            _m_spec,
                            block_selector=_m_blk,
                            layer_selector=_m_lsel,
                        )
                        _m_model.load_state_dict(_m_sd, strict=True)
                        del _m_sd
                        _m_model.to(device)
                        _m_model.eval()

                        _m_tier_metrics = manifold_analyzer.analyze_tier(
                            _m_model, _m_vname
                        )
                        _manifold_all_metrics[_m_vname] = _m_tier_metrics
                        _manifold_models[_m_vname] = _m_model

                    # Cross-tier CKA
                    _cka_results = manifold_analyzer.compute_cross_tier_cka(
                        _manifold_models
                    )

                    # Write CSVs
                    manifold_analyzer.write_metrics_csv(
                        manifold_metrics_csv, rnd, _manifold_all_metrics
                    )
                    manifold_analyzer.write_cka_csv(
                        manifold_cka_csv, rnd, _cka_results
                    )

                    # Summary log
                    _all_id = [
                        m.intrinsic_dim
                        for ms in _manifold_all_metrics.values()
                        for m in ms
                    ]
                    _all_er = [
                        m.eff_rank
                        for ms in _manifold_all_metrics.values()
                        for m in ms
                    ]
                    _avg_id = sum(_all_id) / max(len(_all_id), 1)
                    _avg_er = sum(_all_er) / max(len(_all_er), 1)
                    tprint(
                        f"[Manifold R={rnd}] avg_intrinsic_dim={_avg_id:.2f}, "
                        f"avg_eff_rank={_avg_er:.2f}",
                        flush=True,
                    )

                    # Cleanup GPU
                    for _m_mdl in _manifold_models.values():
                        _m_mdl.cpu()
                    del _manifold_models
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

    if cfg.eval_schedule == "sparse_last20" and cfg.rounds == 1000 and output_dir is not None:
        summary = summarize(history, tiers, client_variants, client_indices, cfg.rounds)
        write_json(Path(output_dir) / "r45_summary.json", summary)
    return history
