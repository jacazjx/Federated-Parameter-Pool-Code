"""Shared vs private block analysis for RQ1.

For each tier, classifies blocks into sharing-degree categories based on how
many tiers use each block in a given round. Separately tracks update norms,
selection frequency, and importance scores per sharing degree.

Sharing degree:
    4 = used by all 4 tiers (core shared)
    3 = used by 3 tiers
    2 = used by 2 tiers
    1 = used by only 1 tier (fully private)

Usage:
    analyzer = BlockSharingAnalyzer(n_tiers=4)

    # After assembling each client in a round:
    analyzer.record_selection(context, tier_name, selected_blocks)

    # After all clients processed for the round:
    sharing_stats = analyzer.compute_round_stats(round_idx, round_stats, importance_fn)
    analyzer.write_csv(csv_path, sharing_stats)
    analyzer.reset_round()
"""

from __future__ import annotations

import csv
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fmp.gradient_analysis import RoundStats, tier_index


# ─────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────

@dataclass
class SharingDegreeStats:
    """Stats for one sharing-degree bucket within a single context."""
    sharing_degree: int
    n_blocks: int
    block_indices: List[int]
    avg_importance: float
    avg_update_norm: float
    avg_update_norm_std: float
    total_selections: int


@dataclass
class RoundSharingStats:
    """Per-round sharing analysis results."""
    round_idx: int
    # context → sharing_degree → SharingDegreeStats
    per_context: Dict[str, Dict[int, SharingDegreeStats]] = field(
        default_factory=dict
    )
    # context → tier_name → entropy (bits)
    selection_entropy_by_tier: Dict[str, Dict[str, float]] = field(
        default_factory=dict
    )
    # context → tier_name → normalized entropy in [0, 1]
    normalized_entropy_by_tier: Dict[str, Dict[str, float]] = field(
        default_factory=dict
    )


# ─────────────────────────────────────────────────────────────────────
# Stage extraction helper
# ─────────────────────────────────────────────────────────────────────

def _stage_from_context(context: str) -> Optional[int]:
    """Extract stage index from a context string like 'resnet_coupled:layer3'.

    For stem (stage 0) and head (last stage), returns 0 and 3 respectively.
    Returns None if the context format is unrecognized.
    """
    if "stem" in context:
        return 0
    if "head" in context:
        return 3
    # Try to extract layer index and map to stage
    # For resnet_coupled, layer indices map to stages via backbone depths.
    # We do a simplified mapping: store the raw context without converting.
    # The CSV will include the context string itself.
    return None


# ─────────────────────────────────────────────────────────────────────
# Main analyzer
# ─────────────────────────────────────────────────────────────────────

class BlockSharingAnalyzer:
    """Analyzes shared vs private block properties per round.

    The sharing degree classification is computed per-round (not accumulated),
    since importance-based selectors may change selections over time.
    """

    # Tier name → tier index mapping (smallest=0)
    TIER_ORDER = ["tiny", "small", "base", "large",
                  "w1", "w2", "w3", "w4",
                  "wd1", "wd2", "wd3", "wd4"]

    def __init__(self, n_tiers: int = 4) -> None:
        self.n_tiers = n_tiers
        # Per-round: context → tier_idx → set of selected block indices
        self._round_selections: Dict[str, Dict[int, Set[int]]] = defaultdict(
            lambda: defaultdict(set)
        )
        # Per-round: context → tier_idx → Counter of block selection frequencies
        self._round_selection_freq: Dict[str, Dict[int, Counter]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        # Track n_total per context for normalized entropy computation
        self._context_n_total: Dict[str, int] = {}
        # Reverse map: tier_idx → tier_name (populated from actual record_selection calls)
        self._tier_idx_to_name: Dict[int, str] = {}

    def record_selection(
        self,
        context: str,
        tier_name: str,
        selected_blocks: List[int],
        n_total: Optional[int] = None,
    ) -> None:
        """Record which blocks a tier selected for a given context this round.

        Parameters
        ----------
        context : str
            Selection context (e.g. "resnet_coupled:layer0").
        tier_name : str
            Variant name (e.g. "w1", "tiny").
        selected_blocks : list[int]
            Block indices chosen by the selector.
        n_total : int, optional
            Total number of blocks available for this context.
            Used for normalized entropy computation.
        """
        t_idx = tier_index(tier_name)
        if t_idx < 0:
            return
        self._round_selections[context][t_idx].update(selected_blocks)
        # Track frequency: each call represents one client's selection
        for bidx in selected_blocks:
            self._round_selection_freq[context][t_idx][bidx] += 1
        # Record n_total if provided
        if n_total is not None:
            self._context_n_total[context] = n_total
        # Remember actual tier name for this index
        if t_idx not in self._tier_idx_to_name:
            self._tier_idx_to_name[t_idx] = tier_name

    def compute_selection_entropy(self, context: str) -> Dict[str, float]:
        """Compute selection entropy per tier for a given context.

        For each tier, entropy = -sum(p_i * log2(p_i)) where
        p_i = freq(block_i) / total_selections.

        Returns
        -------
        dict[str, float]
            {tier_name: entropy_value}
            Max entropy = log2(n_total_blocks) when all blocks equally likely.
            For prefix selector: entropy = 0 (deterministic, same blocks every time).
        """
        tier_freq = self._round_selection_freq.get(context, {})
        if not tier_freq:
            return {}

        result: Dict[str, float] = {}
        for t_idx, counter in tier_freq.items():
            total = sum(counter.values())
            if total == 0:
                continue
            entropy = 0.0
            for count in counter.values():
                if count > 0:
                    p = count / total
                    entropy -= p * math.log2(p)
            t_name = self._tier_idx_to_name.get(t_idx, f"tier{t_idx}")
            result[t_name] = entropy

        return result

    def classify_blocks(self, context: str) -> Dict[int, int]:
        """Classify each block by its sharing degree for a given context.

        Returns
        -------
        dict[int, int]
            Mapping from block_idx to sharing_degree (how many tiers use it).
        """
        tier_sets = self._round_selections.get(context, {})
        if not tier_sets:
            return {}

        # Collect all block indices seen across all tiers
        all_blocks: Set[int] = set()
        for blocks in tier_sets.values():
            all_blocks.update(blocks)

        result: Dict[int, int] = {}
        for block_idx in all_blocks:
            degree = sum(
                1 for blocks in tier_sets.values() if block_idx in blocks
            )
            result[block_idx] = degree

        return result

    def compute_round_stats(
        self,
        round_idx: int,
        round_stats: Optional[RoundStats] = None,
        importance_fn: Optional[Callable[[str, int], float]] = None,
    ) -> RoundSharingStats:
        """Compute per-sharing-degree aggregated metrics for the current round.

        Parameters
        ----------
        round_idx : int
            Current round number.
        round_stats : RoundStats, optional
            Gradient analysis stats for this round (provides block_magnitude
            and block_frequency).
        importance_fn : callable, optional
            Function (context, block_idx) -> importance_score.
            If None, importance is reported as 0.0.

        Returns
        -------
        RoundSharingStats
        """
        result = RoundSharingStats(round_idx=round_idx)

        for context, tier_sets in self._round_selections.items():
            sharing_map = self.classify_blocks(context)
            if not sharing_map:
                continue

            # Group blocks by sharing degree
            degree_blocks: Dict[int, List[int]] = defaultdict(list)
            for block_idx, degree in sharing_map.items():
                degree_blocks[degree].append(block_idx)

            context_stats: Dict[int, SharingDegreeStats] = {}

            for degree, blocks in sorted(degree_blocks.items()):
                blocks_sorted = sorted(blocks)

                # Importance scores
                importances = []
                for bidx in blocks_sorted:
                    if importance_fn is not None:
                        importances.append(importance_fn(context, bidx))
                    else:
                        importances.append(0.0)

                avg_importance = (
                    sum(importances) / len(importances) if importances else 0.0
                )

                # Update norms from round_stats
                update_norms = _extract_update_norms(
                    round_stats, context, blocks_sorted
                )
                if update_norms:
                    avg_norm = sum(update_norms) / len(update_norms)
                    mean = avg_norm
                    variance = (
                        sum((x - mean) ** 2 for x in update_norms) / len(update_norms)
                    )
                    norm_std = variance ** 0.5
                else:
                    avg_norm = 0.0
                    norm_std = 0.0

                # Selection frequency from round_stats
                total_sel = _extract_total_selections(
                    round_stats, context, blocks_sorted
                )

                context_stats[degree] = SharingDegreeStats(
                    sharing_degree=degree,
                    n_blocks=len(blocks_sorted),
                    block_indices=blocks_sorted,
                    avg_importance=avg_importance,
                    avg_update_norm=avg_norm,
                    avg_update_norm_std=norm_std,
                    total_selections=total_sel,
                )

            result.per_context[context] = context_stats

        # Compute selection entropy for all contexts
        for context in self._round_selection_freq:
            entropy_by_tier = self.compute_selection_entropy(context)
            if entropy_by_tier:
                result.selection_entropy_by_tier[context] = entropy_by_tier

                # Normalized entropy: entropy / log2(n_total)
                n_total = self._context_n_total.get(context)
                if n_total is not None and n_total > 1:
                    max_entropy = math.log2(n_total)
                    result.normalized_entropy_by_tier[context] = {
                        tier: e / max_entropy if max_entropy > 0 else 0.0
                        for tier, e in entropy_by_tier.items()
                    }
                else:
                    # Fallback: infer n_total from max block index seen
                    all_blocks: Set[int] = set()
                    for counter in self._round_selection_freq[context].values():
                        all_blocks.update(counter.keys())
                    inferred_n = max(all_blocks) + 1 if all_blocks else 1
                    max_entropy = math.log2(inferred_n) if inferred_n > 1 else 1.0
                    result.normalized_entropy_by_tier[context] = {
                        tier: e / max_entropy
                        for tier, e in entropy_by_tier.items()
                    }

        return result

    def write_csv(self, csv_path: str, stats: RoundSharingStats) -> None:
        """Append sharing analysis rows to a CSV file.

        Creates the file with a header if it does not exist.
        """
        file_exists = os.path.exists(csv_path)

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "round", "context", "sharing_degree", "n_blocks",
                    "avg_importance", "avg_update_norm", "avg_update_norm_std",
                    "total_selections", "blocks_list",
                    "entropy_tiny", "entropy_small", "entropy_base", "entropy_large",
                    "norm_entropy_avg",
                ])

            for context in sorted(stats.per_context.keys()):
                # Gather entropy values for this context
                ctx_entropy = stats.selection_entropy_by_tier.get(context, {})
                ctx_norm_entropy = stats.normalized_entropy_by_tier.get(context, {})
                tier_names = ["tiny", "small", "base", "large"]
                entropy_vals = [ctx_entropy.get(t, ctx_entropy.get(f"w{i+1}", 0.0))
                                for i, t in enumerate(tier_names)]
                norm_entropy_vals = [ctx_norm_entropy.get(t, ctx_norm_entropy.get(f"w{i+1}", 0.0))
                                     for i, t in enumerate(tier_names)]
                norm_entropy_avg = (
                    sum(norm_entropy_vals) / len(norm_entropy_vals)
                    if any(v > 0 for v in norm_entropy_vals) else 0.0
                )

                for degree in sorted(stats.per_context[context].keys()):
                    s = stats.per_context[context][degree]
                    writer.writerow([
                        stats.round_idx,
                        context,
                        s.sharing_degree,
                        s.n_blocks,
                        f"{s.avg_importance:.6f}",
                        f"{s.avg_update_norm:.6f}",
                        f"{s.avg_update_norm_std:.6f}",
                        s.total_selections,
                        str(s.block_indices),
                        f"{entropy_vals[0]:.4f}",
                        f"{entropy_vals[1]:.4f}",
                        f"{entropy_vals[2]:.4f}",
                        f"{entropy_vals[3]:.4f}",
                        f"{norm_entropy_avg:.4f}",
                    ])

    def reset_round(self) -> None:
        """Reset per-round selection accumulation."""
        self._round_selections.clear()
        self._round_selection_freq.clear()
        self._context_n_total.clear()

    def format_stats(self, stats: RoundSharingStats) -> str:
        """Format sharing stats as a human-readable log string."""
        lines = [f"[BlockSharing R={stats.round_idx}]"]
        for context in sorted(stats.per_context.keys()):
            lines.append(f"  {context}:")
            for degree in sorted(stats.per_context[context].keys()):
                s = stats.per_context[context][degree]
                lines.append(
                    f"    degree={degree}: {s.n_blocks} blocks, "
                    f"imp={s.avg_importance:.4f}, "
                    f"norm={s.avg_update_norm:.4f} +/- {s.avg_update_norm_std:.4f}, "
                    f"sel={s.total_selections}"
                )
            # Append entropy line for this context
            ctx_entropy = stats.selection_entropy_by_tier.get(context, {})
            if ctx_entropy:
                tier_labels = ["tiny", "small", "base", "large"]
                parts = []
                for t in tier_labels:
                    # Try both "tiny" and "w1" naming conventions
                    val = ctx_entropy.get(t)
                    if val is None:
                        w_idx = tier_labels.index(t) + 1
                        val = ctx_entropy.get(f"w{w_idx}", 0.0)
                    parts.append(f"{t}={val:.4f}")
                lines.append(f"    entropy: {', '.join(parts)}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# Helpers for extracting data from RoundStats
# ─────────────────────────────────────────────────────────────────────

def _extract_update_norms(
    round_stats: Optional[RoundStats],
    context: str,
    block_indices: List[int],
) -> List[float]:
    """Extract per-block update norms from RoundStats.block_magnitude.

    RoundStats stores block_magnitude keyed by pool_type → block_key_str → tier → magnitude.
    We aggregate across all pool types and tiers for the requested block indices.
    """
    if round_stats is None:
        return []

    norms: List[float] = []
    for pt_name, blocks in round_stats.block_magnitude.items():
        for key_str, tier_mags in blocks.items():
            # Parse block key to extract block index.
            # block_key is typically (layer_idx, row_block, col_block) or similar.
            # For coupled ResNet, we look for keys whose block indices match.
            block_idx = _block_index_from_key_str(key_str, context)
            if block_idx is not None and block_idx in block_indices:
                # Average across tiers
                all_mags = list(tier_mags.values())
                if all_mags:
                    norms.append(sum(all_mags) / len(all_mags))

    return norms


def _extract_total_selections(
    round_stats: Optional[RoundStats],
    context: str,
    block_indices: List[int],
) -> int:
    """Extract total selection count from RoundStats.block_frequency."""
    if round_stats is None:
        return 0

    total = 0
    for pt_name, blocks in round_stats.block_frequency.items():
        for key_str, tier_freqs in blocks.items():
            block_idx = _block_index_from_key_str(key_str, context)
            if block_idx is not None and block_idx in block_indices:
                total += sum(tier_freqs.values())

    return total


def _block_index_from_key_str(key_str: str, context: str) -> Optional[int]:
    """Extract the relevant block index from a block_key string.

    For coupled ResNet, block keys are tuples like (layer_idx, row, col).
    The context tells us which layer we care about, so we match on that
    and return the row block index (which corresponds to the selection index).

    For stem/head (non-layered), keys may be (row,) or (row, col).
    """
    try:
        import ast as _ast
        parsed = _ast.literal_eval(key_str)
        if not isinstance(parsed, tuple):
            return None

        # Extract layer_idx from context
        if "layer" in context:
            # context like "resnet_coupled:layer3"
            ctx_layer = int(context.split("layer")[-1])
            if len(parsed) >= 2 and parsed[0] == ctx_layer:
                # Return the first block dim index (row)
                return parsed[1]
        elif "stem" in context or "head" in context:
            # Non-layered: key is (row,) or (row, col)
            if len(parsed) >= 1:
                return parsed[0]
    except (ValueError, SyntaxError, IndexError):
        pass
    return None
