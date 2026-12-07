"""Inter-block parameter correlation analysis.

Measures cosine similarity between adjacent blocks in each pool type,
revealing whether fine granularity (small G) produces genuinely distinct
blocks or merely duplicated features.

Usage from fmp_train.py:
    from fmp.block_correlation_analysis import compute_block_correlation
    stats = compute_block_correlation(pool)
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class CorrelationEntry:
    """One pairwise correlation measurement."""

    pool_type: str
    stage: str  # e.g. "s0", "stem", "head", or "" if unknown
    block_idx: int
    block_idx_next: int
    cos_sim: float


@dataclass
class CorrelationStats:
    """Aggregated correlation stats for one round."""

    entries: List[CorrelationEntry] = field(default_factory=list)
    stage_avgs: Dict[str, float] = field(default_factory=dict)
    overall_mean: float = 0.0
    overall_max: float = 0.0


def _infer_stage(pool_type_name: str) -> str:
    """Extract stage label from pool type name (e.g. 's0_conv1_same_w' -> 's0')."""
    if pool_type_name.startswith("s") and len(pool_type_name) > 1 and pool_type_name[1].isdigit():
        return pool_type_name.split("_")[0]
    if pool_type_name.startswith("stem"):
        return "stem"
    if pool_type_name.startswith("head"):
        return "head"
    return ""


def _has_hidden_dim(pool, pool_type_name: str) -> bool:
    """Check if this pool type has at least one HIDDEN dimension with >1 blocks."""
    pt_spec = pool.schema.get_pool_type(pool_type_name)
    from fmp.module_pool import ParamDim

    return any(
        d.role == ParamDim.HIDDEN and d.n_blocks > 1 for d in pt_spec.dims
    )


def _get_hidden_dim_indices(pool, pool_type_name: str) -> List[int]:
    """Return tensor dimension indices that have HIDDEN role and >1 blocks."""
    pt_spec = pool.schema.get_pool_type(pool_type_name)
    from fmp.module_pool import ParamDim

    return [
        i for i, d in enumerate(pt_spec.dims)
        if d.role == ParamDim.HIDDEN and d.n_blocks > 1
    ]


def compute_block_correlation(pool) -> CorrelationStats:
    """Compute cosine similarity between adjacent blocks in the pool.

    For each pool type with HIDDEN dimensions, groups blocks by layer and
    non-varying indices, then measures cos_sim between adjacent block pairs
    along each HIDDEN dimension.

    Parameters
    ----------
    pool : BlockPool
        The block pool (post-aggregation state).

    Returns
    -------
    CorrelationStats
        Per-pair entries plus stage-level and global averages.
    """
    entries: List[CorrelationEntry] = []

    for pt_name, block_dict in pool.pools.items():
        if not block_dict:
            continue
        if not _has_hidden_dim(pool, pt_name):
            continue

        pt_spec = pool.schema.get_pool_type(pt_name)
        hidden_dims = _get_hidden_dim_indices(pool, pt_name)
        stage = _infer_stage(pt_name)

        # For each HIDDEN dimension, compute adjacent-block cosine similarity.
        # Group blocks that differ only in that dimension.
        for hdim in hidden_dims:
            n_blocks_in_dim = pt_spec.dims[hdim].n_blocks
            if n_blocks_in_dim < 2:
                continue

            # Group keys by everything except the hdim position
            groups: Dict[Tuple[int, ...], Dict[int, torch.Tensor]] = {}
            for key, tensor in block_dict.items():
                # key is a tuple of ints; hdim position depends on whether
                # the pool type is layered (key[0] = layer_idx, then block indices)
                if pt_spec.is_layered:
                    # key = (layer_idx, dim0_idx, dim1_idx, ...)
                    # hdim refers to the tensor dimension, so the key offset is hdim+1
                    key_offset = hdim + 1
                else:
                    key_offset = hdim

                if key_offset >= len(key):
                    continue

                group_key = key[:key_offset] + key[key_offset + 1:]
                block_idx_val = key[key_offset]

                if group_key not in groups:
                    groups[group_key] = {}
                groups[group_key][block_idx_val] = tensor

            # Compute adjacent cosine similarity within each group
            for _group_key, idx_to_tensor in groups.items():
                sorted_indices = sorted(idx_to_tensor.keys())
                for i in range(len(sorted_indices) - 1):
                    idx_a = sorted_indices[i]
                    idx_b = sorted_indices[i + 1]
                    vec_a = idx_to_tensor[idx_a].flatten().float()
                    vec_b = idx_to_tensor[idx_b].flatten().float()

                    # Guard against zero vectors
                    if vec_a.norm() < 1e-12 or vec_b.norm() < 1e-12:
                        cos = 0.0
                    else:
                        cos = float(
                            F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0))
                        )

                    entries.append(CorrelationEntry(
                        pool_type=pt_name,
                        stage=stage,
                        block_idx=idx_a,
                        block_idx_next=idx_b,
                        cos_sim=cos,
                    ))

    # Compute stage averages
    stage_sums: Dict[str, Tuple[float, int]] = {}
    for e in entries:
        s, c = stage_sums.get(e.stage, (0.0, 0))
        stage_sums[e.stage] = (s + e.cos_sim, c + 1)

    stage_avgs = {
        stage: total / count
        for stage, (total, count) in stage_sums.items()
        if count > 0
    }

    all_cos = [e.cos_sim for e in entries]
    overall_mean = sum(all_cos) / len(all_cos) if all_cos else 0.0
    overall_max = max(all_cos) if all_cos else 0.0

    return CorrelationStats(
        entries=entries,
        stage_avgs=stage_avgs,
        overall_mean=overall_mean,
        overall_max=overall_max,
    )


def format_correlation_summary(rnd: int, stats: CorrelationStats) -> str:
    """Format a one-line summary for logging."""
    parts = [f"[BlockCorrelation R={rnd}]"]
    for stage in sorted(stats.stage_avgs.keys()):
        parts.append(f"{stage}_avg={stats.stage_avgs[stage]:.4f}")
    parts.append(f"overall_mean={stats.overall_mean:.4f}")
    parts.append(f"overall_max={stats.overall_max:.4f}")
    return " ".join(parts)


CSV_HEADER = "round,stage,pool_type,block_idx,block_idx_next,cos_sim"


def write_correlation_csv(path: str, rnd: int, stats: CorrelationStats) -> None:
    """Append per-pair rows to the CSV file."""
    with open(path, "a") as f:
        for e in stats.entries:
            f.write(
                f"{rnd},{e.stage},{e.pool_type},{e.block_idx},"
                f"{e.block_idx_next},{e.cos_sim:.6f}\n"
            )
