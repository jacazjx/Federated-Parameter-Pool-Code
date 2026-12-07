"""Gradient conflict analysis for FMP.

This module provides instrumentation to measure the degree of gradient
conflict between different model tiers (width levels) when they update
shared parameter blocks during federated training.

Usage:
    analyzer = GradientConflictAnalyzer(pool_wrapper)
    # In the training loop, after each client submits:
    analyzer.record_client_delta(client_id, variant_name, updated_sd, spec, selection_plan)
    # After all clients in the round have submitted:
    stats = analyzer.compute_round_stats(round_idx)
    analyzer.reset_round()

Key Metrics:
    - Per-block cosine similarity between tier pairs
    - Per-block update magnitude by tier
    - Block-level update frequency by tier
    - Aggregate conflict scores per stage

Per-Block Time Series (Matthew effect analysis):
    - Per-block importance, selection frequency, and update norms over time
    - Enable via ``write_block_timeseries_csv()`` after each round
"""

from __future__ import annotations

import csv
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from fmp.module_pool import BlockKey


# ─────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────

@dataclass
class BlockDelta:
    """A single client's update to one block."""
    tier: str                # variant name (e.g. "tiny", "small", "base", "large")
    tier_idx: int           # tier index (0=smallest, 3=largest)
    client_id: int
    delta: torch.Tensor     # Δ = θ_after - θ_before (flattened)
    magnitude: float        # ||Δ||₂
    weight: float           # client sample weight


@dataclass
class RoundStats:
    """Aggregated statistics for one round."""
    round_idx: int
    # Per-block: (pool_type, block_key) → list of tier-pair cosine similarities
    block_cos_sim: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    # Per-block: (pool_type, block_key) → {tier → avg magnitude}
    block_magnitude: Dict[str, Dict[str, Dict[str, float]]] = field(default_factory=dict)
    # Per-block: (pool_type, block_key) → {tier → update count}
    block_frequency: Dict[str, Dict[str, Dict[str, int]]] = field(default_factory=dict)
    # Per-stage avg conflict
    stage_avg_conflict: Dict[int, float] = field(default_factory=dict)
    # Overall avg conflict
    avg_conflict: float = 0.0
    # Overall avg magnitude ratio (small-tier / large-tier)
    magnitude_ratio: float = 0.0
    # Number of blocks analyzed
    n_blocks: int = 0
    # Number of block pairs with measurable conflict
    n_conflict_pairs: int = 0
    # Per-block gradient SNR: {pool_type: {block_key: snr_value}}
    block_grad_snr: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # Overall average SNR across all blocks
    avg_grad_snr: float = 0.0
    # Per-stage average SNR
    stage_avg_snr: Dict[int, float] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────
# Tier mapping
# ─────────────────────────────────────────────────────────────────────

# Default tier ordering (smallest to largest)
DEFAULT_TIER_ORDER = ["tiny", "small", "base", "large"]


def tier_index(variant_name: str, tier_order: List[str] = DEFAULT_TIER_ORDER) -> int:
    """Map variant name to tier index (0=smallest)."""
    # Handle WD variants like "wd1", "wd2" etc.
    for suffix_map in [
        {"wd1": 0, "wd2": 1, "wd3": 2, "wd4": 3},
        {"w1": 0, "w2": 1, "w3": 2, "w4": 3},
        {"tiny": 0, "small": 1, "base": 2, "large": 3},
    ]:
        if variant_name in suffix_map:
            return suffix_map[variant_name]
    # Fallback: try to find in tier_order
    try:
        return tier_order.index(variant_name)
    except ValueError:
        return -1  # unknown tier


# ─────────────────────────────────────────────────────────────────────
# Main analyzer
# ─────────────────────────────────────────────────────────────────────

class GradientConflictAnalyzer:
    """Collects per-client, per-block deltas and computes conflict metrics.

    For each round, call ``record_client_delta()`` for every participating
    client, then ``compute_round_stats()`` to get the analysis.

    The analyzer works with the coupled ResNet submission path. It keeps
    a snapshot of pool state at round start and computes deltas by
    comparing the submitted (trained) block values against the snapshot.
    """

    def __init__(
        self,
        pool_wrapper: Any,  # ResNetBlockPoolWrapper
        tier_order: Optional[List[str]] = None,
        log_every: int = 10,
    ) -> None:
        self.pool = pool_wrapper
        self.tier_order = tier_order or DEFAULT_TIER_ORDER
        self.log_every = log_every

        # Per-round accumulation: pool_type → block_key → list[BlockDelta]
        self._round_deltas: Dict[str, Dict[BlockKey, List[BlockDelta]]] = defaultdict(
            lambda: defaultdict(list)
        )

        # Pool state snapshot (taken at round start)
        self._pool_snapshot: Optional[Dict] = None

        # History of per-round stats (kept for later analysis)
        self.history: List[RoundStats] = []

        # Cumulative selection counts: context → {block_idx → total_count}
        self._cumulative_selection_count: Dict[str, Dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )

    def snapshot_pool(self) -> None:
        """Take a snapshot of current pool state (call at round start).

        Uses fast tensor clone when tensor pools or full params are available.
        """
        pool = self.pool.pool
        if pool._full_params_built:
            # Fast path: clone full param tensors directly
            self._pool_snapshot = {}
            for pt_name, tensor in pool._full_params.items():
                # Store as dict-of-blocks for backward compat with record_client_delta
                view = pool.pools[pt_name]
                self._pool_snapshot[pt_name] = {
                    key: block.clone().float() for key, block in view.items()
                }
        elif pool._tensor_pools_built:
            # Fast path: clone contiguous tensors directly
            self._pool_snapshot = {}
            for pt_name, tensor in pool._tensor_pools.items():
                # Store as dict-of-blocks for backward compat with record_client_delta
                view = pool.pools[pt_name]
                self._pool_snapshot[pt_name] = {
                    key: block.clone().float() for key, block in view.items()
                }
        else:
            self._pool_snapshot = {}
            for pt_name, blocks in pool.pools.items():
                self._pool_snapshot[pt_name] = {
                    key: block.clone().float() for key, block in blocks.items()
                }

    def record_client_delta(
        self,
        client_id: int,
        variant_name: str,
        updated_sd: Dict[str, torch.Tensor],
        spec: Any,  # ClientSpec
        selection_plan: Dict,
        weight: float = 1.0,
    ) -> None:
        """Record one client's contribution by computing per-block deltas.

        Must be called BEFORE submitting to the pool (so the pool still
        has pre-round values), OR after snapshot_pool() has been called.
        """
        if self._pool_snapshot is None:
            return  # no snapshot = no analysis for this round

        schema = self.pool.pool.schema
        layer_map = selection_plan.get("layer_map", {})
        param_selections = selection_plan.get("param_selections", {})
        t_idx = tier_index(variant_name, self.tier_order)

        from fmp.module_pool import _remap_layer_in_name

        for param_name, mapping in schema.param_map.items():
            pt_spec = schema.get_pool_type(mapping.pool_type)
            pt_name = mapping.pool_type

            # Skip layers not in this client's selection
            if pt_spec.is_layered and mapping.layer_idx not in layer_map:
                continue

            # Get sub-model parameter name
            sub_layer_idx = layer_map.get(mapping.layer_idx) if pt_spec.is_layered else None
            sub_param_name = param_name
            if pt_spec.is_layered and sub_layer_idx is not None and mapping.layer_idx is not None:
                sub_param_name = _remap_layer_in_name(param_name, mapping.layer_idx, sub_layer_idx)

            if sub_param_name not in updated_sd:
                continue

            sel_per_dim = param_selections.get(param_name)
            if sel_per_dim is None:
                continue

            # Compute delta for each block this client touched
            self._compute_block_deltas(
                pt_name=pt_name,
                pt_spec=pt_spec,
                layer_idx=mapping.layer_idx,
                sel_per_dim=sel_per_dim,
                updated_param=updated_sd[sub_param_name],
                client_id=client_id,
                variant_name=variant_name,
                tier_idx=t_idx,
                weight=weight,
            )

    def _compute_block_deltas(
        self,
        pt_name: str,
        pt_spec: Any,
        layer_idx: Optional[int],
        sel_per_dim: List[List[int]],
        updated_param: torch.Tensor,
        client_id: int,
        variant_name: str,
        tier_idx: int,
        weight: float,
    ) -> None:
        """Recursively extract block deltas from the updated parameter."""
        ndim = len(pt_spec.dims)
        self._recursive_delta(
            pt_name, pt_spec, layer_idx, sel_per_dim,
            updated_param, 0, [], [],
            client_id, variant_name, tier_idx, weight,
        )

    def _recursive_delta(
        self,
        pt_name: str,
        pt_spec: Any,
        layer_idx: Optional[int],
        sel_per_dim: List[List[int]],
        param: torch.Tensor,
        dim: int,
        idx_so_far: list,
        offset_so_far: list,
        client_id: int,
        variant_name: str,
        tier_idx: int,
        weight: float,
    ) -> None:
        ndim = len(pt_spec.dims)

        if dim == ndim:
            # Leaf: compute delta for this block
            if pt_spec.is_layered and layer_idx is not None:
                key: BlockKey = (layer_idx, *idx_so_far)
            else:
                key = tuple(idx_so_far) if idx_so_far else ()

            # Get the current block from snapshot
            snapshot_blocks = self._pool_snapshot.get(pt_name, {})
            if key not in snapshot_blocks:
                return

            old_block = snapshot_blocks[key]
            slices = tuple(
                slice(off, off + sz)
                for off, sz in zip(offset_so_far, pt_spec.block_shape)
            )
            new_block = param[slices].clone().float()
            delta = new_block - old_block
            mag = delta.norm().item()

            self._round_deltas[pt_name][key].append(BlockDelta(
                tier=variant_name,
                tier_idx=tier_idx,
                client_id=client_id,
                delta=delta.flatten(),
                magnitude=mag,
                weight=weight,
            ))
            return

        # Recurse
        dspec = pt_spec.dims[dim]
        bs = dspec.block_size if dspec.block_size is not None else dspec.full_size
        offset = 0
        for bidx in sel_per_dim[dim]:
            self._recursive_delta(
                pt_name, pt_spec, layer_idx, sel_per_dim, param,
                dim + 1,
                idx_so_far + [bidx],
                offset_so_far + [offset],
                client_id, variant_name, tier_idx, weight,
            )
            offset += bs

    def compute_round_stats(self, round_idx: int) -> RoundStats:
        """Compute conflict metrics from accumulated deltas."""
        stats = RoundStats(round_idx=round_idx)

        all_cos_sims = []
        all_mag_ratios = []
        stage_cos_sims: Dict[int, List[float]] = defaultdict(list)

        for pt_name, blocks in self._round_deltas.items():
            if pt_name not in stats.block_cos_sim:
                stats.block_cos_sim[pt_name] = {}
                stats.block_magnitude[pt_name] = {}
                stats.block_frequency[pt_name] = {}

            for block_key, deltas in blocks.items():
                key_str = str(block_key)
                stats.n_blocks += 1

                # Frequency by tier
                freq: Dict[str, int] = defaultdict(int)
                for d in deltas:
                    freq[d.tier] += 1
                stats.block_frequency[pt_name][key_str] = dict(freq)

                # Magnitude by tier (average within tier)
                tier_mag: Dict[str, List[float]] = defaultdict(list)
                for d in deltas:
                    tier_mag[d.tier].append(d.magnitude)
                stats.block_magnitude[pt_name][key_str] = {
                    t: sum(ms) / len(ms) for t, ms in tier_mag.items()
                }

                # Compute pairwise cosine similarity between tiers
                # Group deltas by tier
                tier_deltas: Dict[str, List[torch.Tensor]] = defaultdict(list)
                for d in deltas:
                    tier_deltas[d.tier].append(d.delta)

                tiers_present = sorted(tier_deltas.keys(), key=lambda t: tier_index(t))
                block_cos = []

                for i in range(len(tiers_present)):
                    for j in range(i + 1, len(tiers_present)):
                        t1, t2 = tiers_present[i], tiers_present[j]
                        # Average delta per tier for this block
                        avg_d1 = torch.stack(tier_deltas[t1]).mean(dim=0)
                        avg_d2 = torch.stack(tier_deltas[t2]).mean(dim=0)

                        norm1 = avg_d1.norm()
                        norm2 = avg_d2.norm()
                        if norm1 > 1e-8 and norm2 > 1e-8:
                            cos = F.cosine_similarity(
                                avg_d1.unsqueeze(0), avg_d2.unsqueeze(0)
                            ).item()
                        else:
                            cos = 0.0  # zero update → undefined direction

                        block_cos.append(cos)
                        all_cos_sims.append(cos)
                        stats.n_conflict_pairs += 1

                        # Assign to stage (from block key)
                        if isinstance(block_key, tuple) and len(block_key) >= 1:
                            # First element is layer_idx for layered types
                            stage_idx = self._layer_to_stage(int(block_key[0]))
                            if stage_idx >= 0:
                                stage_cos_sims[stage_idx].append(cos)

                stats.block_cos_sim[pt_name][key_str] = block_cos

                # Magnitude ratio: smallest-tier / largest-tier
                if len(tier_mag) >= 2:
                    sorted_tiers = sorted(tier_mag.keys(), key=lambda t: tier_index(t))
                    smallest_mag = sum(tier_mag[sorted_tiers[0]]) / len(tier_mag[sorted_tiers[0]])
                    largest_mag = sum(tier_mag[sorted_tiers[-1]]) / len(tier_mag[sorted_tiers[-1]])
                    if largest_mag > 1e-8:
                        all_mag_ratios.append(smallest_mag / largest_mag)

        # Aggregate
        stats.avg_conflict = sum(all_cos_sims) / max(len(all_cos_sims), 1)
        for stage_idx, sims in stage_cos_sims.items():
            stats.stage_avg_conflict[stage_idx] = sum(sims) / max(len(sims), 1)
        stats.magnitude_ratio = sum(all_mag_ratios) / max(len(all_mag_ratios), 1)

        # ── Gradient SNR computation ──
        # SNR = ||mean(deltas)|| / (||std(deltas)|| + eps) across ALL clients per block
        all_snr_values: List[float] = []
        stage_snr_values: Dict[int, List[float]] = defaultdict(list)
        SNR_CAP = 100.0
        SNR_EPS = 1e-8

        for pt_name, blocks in self._round_deltas.items():
            if pt_name not in stats.block_grad_snr:
                stats.block_grad_snr[pt_name] = {}

            for block_key, deltas in blocks.items():
                key_str = str(block_key)

                if len(deltas) < 2:
                    # Single client: std is zero → cap at max
                    snr = SNR_CAP
                else:
                    stacked = torch.stack([d.delta for d in deltas])  # (n_clients, D)
                    signal_norm = torch.norm(stacked.mean(dim=0)).item()
                    noise_norm = torch.norm(stacked.std(dim=0)).item()
                    snr = signal_norm / (noise_norm + SNR_EPS)
                    snr = min(snr, SNR_CAP)

                stats.block_grad_snr[pt_name][key_str] = snr
                all_snr_values.append(snr)

                # Assign to stage
                if isinstance(block_key, tuple) and len(block_key) >= 1:
                    stage_idx = self._layer_to_stage(int(block_key[0]))
                    if stage_idx >= 0:
                        stage_snr_values[stage_idx].append(snr)

        stats.avg_grad_snr = sum(all_snr_values) / max(len(all_snr_values), 1)
        for stage_idx, vals in stage_snr_values.items():
            stats.stage_avg_snr[stage_idx] = sum(vals) / max(len(vals), 1)

        # Update cumulative selection counts from this round's block_frequency.
        # We aggregate by (context, block_idx) where context is derived from
        # the pool type's layer_idx, and block_idx is the first HIDDEN dim index.
        self._update_cumulative_counts(stats)

        self.history.append(stats)
        return stats

    def _update_cumulative_counts(self, stats: RoundStats) -> None:
        """Accumulate per-(context, block_idx) selection counts from round stats."""
        for pt_name, blocks in stats.block_frequency.items():
            for key_str, tier_freq in blocks.items():
                context, block_idx = self._block_key_to_context(key_str)
                if context is None:
                    continue
                total = sum(tier_freq.values())
                self._cumulative_selection_count[context][block_idx] += total

    def _block_key_to_context(
        self, key_str: str
    ) -> Tuple[Optional[str], int]:
        """Derive (context, block_idx) from a block key string.

        For layered types, block_key = (layer_idx, row, col) or (layer_idx, row).
        Context = "resnet_coupled:layer{layer_idx}", block_idx = row (first index
        after layer_idx).

        For non-layered (stem/head), block_key = (row,) or (row, col).
        These are mapped to context "resnet_coupled:stem" with the raw index.

        Returns (None, -1) if the key cannot be parsed.
        """
        try:
            # Parse the string representation of the tuple
            import ast
            parsed = ast.literal_eval(key_str)
            if not isinstance(parsed, tuple):
                parsed = (parsed,)

            if len(parsed) >= 2:
                # Layered: (layer_idx, row, ...) — context from layer_idx
                layer_idx = int(parsed[0])
                block_idx = int(parsed[1])
                return f"resnet_coupled:layer{layer_idx}", block_idx
            elif len(parsed) == 1:
                return "resnet_coupled:other", int(parsed[0])
            else:
                return None, -1
        except Exception:
            return None, -1

    def _layer_to_stage(self, layer_idx: int) -> int:
        """Map flat layer index to stage index."""
        try:
            from fmp.fmp_resnet import _resnet_backbone_depths_from_schema, _flat_layer_offset
            depths = _resnet_backbone_depths_from_schema(self.pool.pool.schema)
            offsets = _flat_layer_offset(depths)
            for s in range(len(offsets) - 1, -1, -1):
                if layer_idx >= offsets[s]:
                    return s
            return 0
        except Exception:
            return -1

    def reset_round(self) -> None:
        """Reset per-round accumulation."""
        self._round_deltas.clear()

    def format_stats(self, stats: RoundStats) -> str:
        """Format stats as a human-readable log string."""
        lines = [
            f"[GradConflict R={stats.round_idx}]",
            f"  blocks_analyzed={stats.n_blocks}  conflict_pairs={stats.n_conflict_pairs}",
            f"  avg_cos_sim={stats.avg_conflict:.4f}  (1.0=aligned, 0.0=orthogonal, -1.0=opposing)",
            f"  mag_ratio(small/large)={stats.magnitude_ratio:.4f}",
        ]
        for stage_idx in sorted(stats.stage_avg_conflict.keys()):
            lines.append(
                f"  stage{stage_idx}_avg_cos_sim={stats.stage_avg_conflict[stage_idx]:.4f}"
            )
        lines.append(f"  avg_grad_snr={stats.avg_grad_snr:.4f}")
        for stage_idx in sorted(stats.stage_avg_snr.keys()):
            lines.append(
                f"  stage{stage_idx}_avg_snr={stats.stage_avg_snr[stage_idx]:.4f}"
            )
        return "\n".join(lines)

    def summary_csv_header(self) -> str:
        """CSV header for round-level summary."""
        return (
            "round,avg_cos_sim,mag_ratio,n_blocks,n_pairs,"
            "stage0_cos,stage1_cos,stage2_cos,stage3_cos,"
            "avg_snr,stage0_snr,stage1_snr,stage2_snr,stage3_snr"
        )

    def summary_csv_row(self, stats: RoundStats) -> str:
        """CSV row for one round."""
        stage_cos_vals = [
            f"{stats.stage_avg_conflict.get(i, float('nan')):.6f}"
            for i in range(4)
        ]
        stage_snr_vals = [
            f"{stats.stage_avg_snr.get(i, float('nan')):.6f}"
            for i in range(4)
        ]
        return (
            f"{stats.round_idx},{stats.avg_conflict:.6f},"
            f"{stats.magnitude_ratio:.6f},{stats.n_blocks},{stats.n_conflict_pairs},"
            + ",".join(stage_cos_vals) + ","
            + f"{stats.avg_grad_snr:.6f},"
            + ",".join(stage_snr_vals)
        )

    # ─────────────────────────────────────────────────────────────────────
    # Per-block time series CSV (Matthew effect analysis)
    # ─────────────────────────────────────────────────────────────────────

    _TIMESERIES_COLUMNS = [
        "round", "stage", "context", "block_idx",
        "importance_score",
        "selection_count_round", "selection_count_cumulative",
        "update_norm_avg",
        "update_norm_tiny", "update_norm_small",
        "update_norm_base", "update_norm_large",
        "grad_snr",
    ]

    def write_block_timeseries_csv(
        self,
        csv_path: Union[str, Path],
        round_stats: RoundStats,
        importance_snapshot: Optional[Dict[str, List[float]]] = None,
    ) -> None:
        """Append per-block rows for one round to a time series CSV.

        Each row represents a unique (context, block_idx) pair observed in the
        round, with importance score, selection counts, and per-tier update norms.

        Parameters
        ----------
        csv_path : path-like
            Output CSV file. Header is written on the first call (file creation).
        round_stats : RoundStats
            Stats from ``compute_round_stats()`` for this round.
        importance_snapshot : dict, optional
            Mapping of context → list of importance scores (one per block index).
            Typically obtained from ``FixedImportanceSelector._importance`` or
            similar. If None, importance_score columns will be NaN.
        """
        csv_path = Path(csv_path)
        write_header = not csv_path.exists()

        # Aggregate round stats by (context, block_idx).
        # Key: (context, block_idx) → {tier → (freq_sum, mag_sum, mag_count)}
        ctx_agg: Dict[
            Tuple[str, int],
            Dict[str, Tuple[int, float, int]],
        ] = defaultdict(lambda: defaultdict(lambda: (0, 0.0, 0)))

        for pt_name, blocks in round_stats.block_frequency.items():
            for key_str, tier_freq in blocks.items():
                context, block_idx = self._block_key_to_context(key_str)
                if context is None:
                    continue

                tier_mag = round_stats.block_magnitude.get(pt_name, {}).get(key_str, {})

                for tier_name, count in tier_freq.items():
                    old = ctx_agg[(context, block_idx)][tier_name]
                    mag_val = tier_mag.get(tier_name, 0.0)
                    ctx_agg[(context, block_idx)][tier_name] = (
                        old[0] + count,
                        old[1] + mag_val,
                        old[2] + 1,
                    )

        # Build (context, block_idx) → SNR lookup by aggregating block_grad_snr
        ctx_snr: Dict[Tuple[str, int], List[float]] = defaultdict(list)
        for pt_name, blocks in round_stats.block_grad_snr.items():
            for key_str, snr_val in blocks.items():
                ctx, bidx = self._block_key_to_context(key_str)
                if ctx is not None:
                    ctx_snr[(ctx, bidx)].append(snr_val)

        # Write rows
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(self._TIMESERIES_COLUMNS)

            for (context, block_idx) in sorted(ctx_agg.keys()):
                block_tier_data = ctx_agg[(context, block_idx)]

                # Stage from context
                stage = -1
                if "layer" in context:
                    try:
                        layer_idx = int(context.split("layer")[-1])
                        stage = self._layer_to_stage(layer_idx)
                    except (ValueError, IndexError):
                        pass

                # Importance score
                imp_score = float("nan")
                if importance_snapshot and context in importance_snapshot:
                    scores = importance_snapshot[context]
                    if 0 <= block_idx < len(scores):
                        imp_score = scores[block_idx]

                # Per-tier update norms (averaged across pool types)
                tier_norms: Dict[str, float] = {}
                for tier_name, (freq, mag_sum, mag_count) in block_tier_data.items():
                    tier_norms[tier_name] = mag_sum / max(mag_count, 1)

                # Selection count for this round (sum across tiers and pool types)
                round_count = sum(f for f, _, _ in block_tier_data.values())

                # Cumulative count
                cum_count = self._cumulative_selection_count.get(context, {}).get(
                    block_idx, 0
                )

                # Average update norm across tiers
                all_norms = list(tier_norms.values())
                update_norm_avg = (
                    sum(all_norms) / len(all_norms) if all_norms else 0.0
                )

                # Map variant names to canonical tier indices for output columns.
                # Variants may be "tiny"/"small"/"base"/"large" or "w1"/"w2" etc.
                tier_idx_norms: Dict[int, List[float]] = defaultdict(list)
                for tname, norm_val in tier_norms.items():
                    tidx = tier_index(tname)
                    if tidx >= 0:
                        tier_idx_norms[tidx].append(norm_val)
                # Average if multiple variant names map to same tier
                canonical_norms = []
                for tidx in range(4):
                    vals = tier_idx_norms.get(tidx, [])
                    canonical_norms.append(
                        sum(vals) / len(vals) if vals else 0.0
                    )

                # SNR for this (context, block_idx): average across pool types
                snr_vals = ctx_snr.get((context, block_idx), [])
                block_snr = (
                    sum(snr_vals) / len(snr_vals) if snr_vals else float("nan")
                )

                writer.writerow([
                    round_stats.round_idx,
                    stage,
                    context,
                    block_idx,
                    f"{imp_score:.6f}" if not math.isnan(imp_score) else "",
                    round_count,
                    cum_count,
                    f"{update_norm_avg:.6f}",
                    f"{canonical_norms[0]:.6f}",
                    f"{canonical_norms[1]:.6f}",
                    f"{canonical_norms[2]:.6f}",
                    f"{canonical_norms[3]:.6f}",
                    f"{block_snr:.6f}" if not math.isnan(block_snr) else "",
                ])
