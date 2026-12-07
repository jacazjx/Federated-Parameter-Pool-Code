"""FMP Module Pool v2 — type-separated, explicitly indexed block pool.

Core Principle
--------------
The pool decomposes the LARGEST model variant into blocks, where the block
size for each parameter type is determined by the SMALLEST variant's
dimensions.  Different parameter types have SEPARATE pools — Q's blocks
only live in the Q-pool, K in K-pool, etc.

The design is architecture-agnostic: architecture-specific knowledge lives
in ``PoolSchema`` objects (built by e.g. ``fmp_bert.build_bert_schema``).

Key Classes
-----------
- ``BlockSelector`` / ``PrefixSelector`` / ``BalancedSelector`` — which blocks to pick per dim
- ``LayerSelector`` / ``PrefixLayerSelector`` / ``UniformLayerSelector``
- ``PoolTypeSpec`` — shape / granularity metadata for one pool type
- ``PoolSchema`` — full architecture schema (maps param names ↔ pool types)
- ``ClientSpec`` — what a client needs (n_hidden_blocks, n_inter_blocks, …)
- ``BlockPool`` — the actual storage + assemble / submit / aggregate
"""

from __future__ import annotations

import ast
import copy
import itertools
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════════
# Block Selection
# ═══════════════════════════════════════════════════════════════════════════


class BlockSelector(ABC):
    """Strategy for choosing which blocks to include along a dimension."""

    @abstractmethod
    def select(
        self,
        n_want: int,
        n_total: int,
        context: Optional[str] = None,
    ) -> List[int]:
        """Return ``n_want`` block indices out of ``n_total`` available.

        Parameters
        ----------
        n_want : int
            How many blocks the client needs.
        n_total : int
            How many blocks exist in the pool along this dimension.
        context : str, optional
            Opaque identifier for the call site (e.g.
            ``"resnet_moe:block=3"``).  Stateful selectors (bandit, RL)
            use this to maintain **per-slot** arm statistics so that
            different block positions are tracked independently rather than
            merged into a single counter.  Stateless selectors ignore it.

        Returns
        -------
        list[int]
            Sorted block indices.
        """



class PrefixSelector(BlockSelector):
    """Always take the first ``n_want`` blocks: [0, 1, ..., n_want-1]."""

    def select(
        self,
        n_want: int,
        n_total: int,
        context: Optional[str] = None,  # noqa: ARG002 — stateless, context ignored
    ) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        return list(range(n_want))


class RandomSelector(BlockSelector):
    """Randomly sample ``n_want`` blocks from ``n_total`` available blocks.

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility. If None, uses non-deterministic sampling.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = seed
        self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(seed)

    def select(
        self,
        n_want: int,
        n_total: int,
        context: Optional[str] = None,  # noqa: ARG002 — uses shared RNG, context ignored
    ) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        # Use torch.randperm for deterministic sampling with seed
        perm = torch.randperm(n_total, generator=self._rng)
        selected = perm[:n_want].tolist()
        return sorted(selected)


class UniformSelector(BlockSelector):
    """Uniformly spaced block selection (balanced/evenly distributed).

    Selects blocks evenly spaced across the available range.
    E.g., selecting 3 blocks from 10: [0, 5, 9] (or [0, 4, 9] depending on rounding).
    Always includes the first block (idx=0).
    """

    def select(
        self,
        n_want: int,
        n_total: int,
        context: Optional[str] = None,  # noqa: ARG002 — stateless, context ignored
    ) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        if n_want == n_total:
            return list(range(n_total))

        # Evenly spaced, always includes block 0
        # Formula: idx = round(i * (n_total - 1) / (n_want - 1)) for i in [0, n_want-1]
        if n_want == 1:
            return [0]

        indices = [round(i * (n_total - 1) / (n_want - 1)) for i in range(n_want)]
        # Deduplicate and sort (shouldn't happen if n_want <= n_total, but be safe)
        return sorted(set(indices))


class FixedImportanceSelector(BlockSelector):
    """Fixed-`G` importance-aware selector with deterministic top-k ranking.

    Supports optional smoothing to reduce the Matthew effect (high-importance
    blocks dominating selection):

    - ``"none"``: raw importance scores (default, identical to original behaviour)
    - ``"norm_clip"``: clip each score to ``max(scores) * clip_ratio``
    - ``"shrinkage"``: shrink scores toward their mean:
      ``score' = alpha * score + (1-alpha) * mean(scores)``
    - ``"ema"``: maintain an EMA of scores across ``set_block_importance`` calls:
      ``ema = beta * ema + (1-beta) * current``

    All variants still use deterministic TopK on the (smoothed) scores, so the
    nesting guarantee is preserved (smaller tier is a strict subset of larger).
    """

    _VALID_SMOOTHING = {"none", "norm_clip", "shrinkage", "ema"}

    def __init__(
        self,
        smoothing: str = "none",
        smoothing_params: Optional[Dict[str, float]] = None,
    ) -> None:
        smoothing = (smoothing or "none").lower()
        if smoothing not in self._VALID_SMOOTHING:
            raise ValueError(
                f"Unknown smoothing {smoothing!r}; "
                f"valid options: {sorted(self._VALID_SMOOTHING)}"
            )
        self._smoothing = smoothing
        self._smoothing_params: Dict[str, float] = dict(smoothing_params or {})
        self._importance: Dict[str, List[float]] = {}
        self._ema_scores: Dict[str, List[float]] = {}
        self._last_diagnostics: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Smoothing helpers
    # ------------------------------------------------------------------

    def _apply_smoothing(self, ctx: str, raw: List[float]) -> List[float]:
        """Return smoothed scores for *ctx* given raw importance *raw*."""
        if self._smoothing == "none":
            return list(raw)

        if self._smoothing == "norm_clip":
            clip_ratio = float(self._smoothing_params.get("clip_ratio", 0.5))
            mx = max(raw) if raw else 0.0
            ceiling = mx * clip_ratio
            return [min(v, ceiling) for v in raw]

        if self._smoothing == "shrinkage":
            alpha = float(self._smoothing_params.get("alpha", 0.7))
            if not raw:
                return list(raw)
            mean_val = sum(raw) / len(raw)
            return [alpha * v + (1.0 - alpha) * mean_val for v in raw]

        if self._smoothing == "ema":
            beta = float(self._smoothing_params.get("beta", 0.9))
            prev = self._ema_scores.get(ctx)
            if prev is None or len(prev) != len(raw):
                # First call or dimension change — initialise with raw
                ema = list(raw)
            else:
                ema = [beta * p + (1.0 - beta) * r for p, r in zip(prev, raw)]
            self._ema_scores[ctx] = ema
            return list(ema)

        return list(raw)  # unreachable fallback

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_block_importance(self, context: str, scores: Sequence[float]) -> None:
        raw = [float(abs(v)) for v in scores]
        smoothed = self._apply_smoothing(context, raw)
        self._importance[context] = smoothed
        if smoothed:
            score_mean = float(sum(smoothed) / len(smoothed))
            score_max = float(max(smoothed))
        else:
            score_mean = 0.0
            score_max = 0.0
        self._last_diagnostics[context] = {
            "n_total": int(len(smoothed)),
            "score_mean": score_mean,
            "score_max": score_max,
            "smoothing": self._smoothing,
        }

    def export_diagnostics(self) -> Dict[str, Dict[str, Any]]:
        return copy.deepcopy(self._last_diagnostics)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "importance": copy.deepcopy(self._importance),
            "ema_scores": copy.deepcopy(self._ema_scores),
            "last_diagnostics": copy.deepcopy(self._last_diagnostics),
            "smoothing": self._smoothing,
            "smoothing_params": dict(self._smoothing_params),
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self._importance = {
            str(ctx): [float(v) for v in scores]
            for ctx, scores in sd.get("importance", {}).items()
        }
        self._ema_scores = {
            str(ctx): [float(v) for v in scores]
            for ctx, scores in sd.get("ema_scores", {}).items()
        }
        self._last_diagnostics = copy.deepcopy(sd.get("last_diagnostics", {}))

    def select(
        self, n_want: int, n_total: int, context: Optional[str] = None
    ) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        ctx = context or ""
        scores = self._importance.get(ctx)
        if not scores:
            return list(range(n_want))

        effective_total = min(int(n_total), len(scores))
        if effective_total <= 0:
            return list(range(n_want))
        n_want = min(int(n_want), effective_total)

        ranked = sorted(range(effective_total), key=lambda idx: (-scores[idx], idx))
        selected = sorted(ranked[:n_want])
        diag = dict(self._last_diagnostics.get(ctx, {}))
        diag.update(
            {
                "n_total": int(effective_total),
                "n_want": int(n_want),
                "selected": list(selected),
                "top_indices": ranked[: min(5, effective_total)],
                "top_scores": [
                    float(scores[i]) for i in ranked[: min(5, effective_total)]
                ],
            }
        )
        self._last_diagnostics[ctx] = diag
        return selected


class AdaptiveGNormSelectorS1(BlockSelector):
    """Importance-aware selector whose state is per-context ``current_G``.

    The selector stores base-slot importance per context, adapts ``current_G``
    in ``{1, 2, 4, 8, 16}``, then ranks blocks in the current-G view.
    """

    def __init__(
        self,
        init_current_G: int = 4,
        min_current_G: int = 1,
        max_current_G: int = 16,
        split_threshold: float = 0.80,
        merge_threshold: float = 0.20,
        eps: float = 1e-8,
    ) -> None:
        self._init_current_g = max(1, int(init_current_G))
        self._min_current_g = max(1, int(min_current_G))
        self._max_current_g = max(self._min_current_g, int(max_current_G))
        self._split_threshold = float(split_threshold)
        self._merge_threshold = float(merge_threshold)
        self._eps = float(eps)

        self._base_importance: Dict[str, List[float]] = {}
        self._current_g: Dict[str, int] = {}
        self._last_diagnostics: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _round_pow2(n: int) -> int:
        n = max(1, int(n))
        p = 1
        while p < n:
            p <<= 1
        lower = p >> 1
        if lower >= 1 and (n - lower) < (p - n):
            return lower
        return p

    def _clip_current_g(self, value: int, n_base_slots: Optional[int] = None) -> int:
        g = self._round_pow2(value)
        g = max(self._min_current_g, min(self._max_current_g, g))
        if n_base_slots is not None:
            while g > 1 and n_base_slots % g != 0:
                g //= 2
        return max(1, g)

    def get_current_G(self, context: str) -> int:
        if context not in self._current_g:
            self._current_g[context] = self._clip_current_g(self._init_current_g)
        return self._current_g[context]

    def export_current_g_state(self) -> Dict[str, int]:
        return {ctx: int(g) for ctx, g in self._current_g.items()}

    def export_diagnostics(self) -> Dict[str, Dict[str, Any]]:
        return copy.deepcopy(self._last_diagnostics)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "init_current_G": int(self._init_current_g),
            "min_current_G": int(self._min_current_g),
            "max_current_G": int(self._max_current_g),
            "split_threshold": float(self._split_threshold),
            "merge_threshold": float(self._merge_threshold),
            "eps": float(self._eps),
            "base_importance": copy.deepcopy(self._base_importance),
            "current_G": {ctx: int(g) for ctx, g in self._current_g.items()},
            "last_diagnostics": copy.deepcopy(self._last_diagnostics),
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self._init_current_g = int(sd.get("init_current_G", self._init_current_g))
        self._min_current_g = int(sd.get("min_current_G", self._min_current_g))
        self._max_current_g = int(sd.get("max_current_G", self._max_current_g))
        self._split_threshold = float(sd.get("split_threshold", self._split_threshold))
        self._merge_threshold = float(sd.get("merge_threshold", self._merge_threshold))
        self._eps = float(sd.get("eps", self._eps))
        self._base_importance = {
            str(ctx): [float(v) for v in scores]
            for ctx, scores in sd.get("base_importance", {}).items()
        }
        self._current_g = {
            str(ctx): int(g) for ctx, g in sd.get("current_G", {}).items()
        }
        self._last_diagnostics = copy.deepcopy(sd.get("last_diagnostics", {}))

    def _aggregate_scores(
        self, base_scores: Sequence[float], current_g: int
    ) -> List[float]:
        if current_g <= 1:
            return [float(v) for v in base_scores]
        grouped: List[float] = []
        for start in range(0, len(base_scores), current_g):
            chunk = base_scores[start : start + current_g]
            if not chunk:
                continue
            grouped.append(float(sum(chunk) / len(chunk)))
        return grouped

    def _score_dispersion(self, scores: Sequence[float]) -> float:
        if not scores:
            return 0.0
        mean = sum(scores) / len(scores)
        if abs(mean) < self._eps:
            return 0.0
        var = sum((s - mean) ** 2 for s in scores) / len(scores)
        return math.sqrt(var) / (abs(mean) + self._eps)

    def _update_current_g(self, context: str) -> int:
        base_scores = self._base_importance.get(context)
        current_g = self.get_current_G(context)
        if not base_scores:
            return current_g

        current_view_scores = self._aggregate_scores(base_scores, current_g)
        cv = self._score_dispersion(current_view_scores)
        next_g = current_g
        if cv > self._split_threshold and current_g > self._min_current_g:
            next_g = current_g // 2
        elif cv < self._merge_threshold and current_g < self._max_current_g:
            next_g = current_g * 2
        next_g = self._clip_current_g(next_g, len(base_scores))
        self._current_g[context] = next_g
        return next_g

    def set_block_importance(self, context: str, scores: Sequence[float]) -> None:
        self._base_importance[context] = [float(abs(v)) for v in scores]
        current_g = self._update_current_g(context)
        current_view_scores = self._aggregate_scores(
            self._base_importance[context], current_g
        )
        self._last_diagnostics[context] = {
            "base_slot_count": int(len(self._base_importance[context])),
            "current_G": int(current_g),
            "current_view_count": int(len(current_view_scores)),
            "current_view_scores": list(current_view_scores),
            "score_cv": float(self._score_dispersion(current_view_scores)),
        }

    def select(
        self, n_want: int, n_total: int, context: Optional[str] = None
    ) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        ctx = context or ""
        base_scores = self._base_importance.get(ctx)
        if not base_scores:
            return list(range(n_want))

        current_g = self.get_current_G(ctx)
        current_view_scores = self._aggregate_scores(base_scores, current_g)
        effective_total = len(current_view_scores)
        if effective_total <= 0:
            return list(range(n_want))

        if effective_total != n_total:
            n_total = effective_total
            n_want = min(n_want, n_total)

        ranked = sorted(
            range(n_total),
            key=lambda idx: current_view_scores[idx],
            reverse=True,
        )
        selected = sorted(ranked[:n_want])

        diag = dict(self._last_diagnostics.get(ctx, {}))
        diag.update(
            {
                "n_total": int(n_total),
                "n_want": int(n_want),
                "current_G": int(current_g),
                "current_view_count": int(len(current_view_scores)),
                "current_view_scores": list(current_view_scores),
                "score_mean": float(
                    sum(current_view_scores) / len(current_view_scores)
                ),
                "score_cv": float(self._score_dispersion(current_view_scores)),
                "selected": list(selected),
                "top_indices": ranked[: min(5, n_total)],
                "top_scores": [
                    float(current_view_scores[i]) for i in ranked[: min(5, n_total)]
                ],
            }
        )
        self._last_diagnostics[ctx] = diag
        return selected


class BalancedSelector(BlockSelector):
    """Inverse-frequency weighted block selector.

    Maintains a running counter of how many times each block index has been
    selected (keyed by ``n_total`` so different pool dimensions are tracked
    independently).  When selecting, blocks that have been chosen *less
    often* receive higher sampling probability:

        weight_i = 1 / (count_i + 1)          (Laplace-smoothed)
        prob_i   = weight_i / sum(weights)

    The selector then samples ``n_want`` blocks **without replacement**
    according to these probabilities and updates the counter.

    This guarantees that, over many rounds, every block gets roughly equal
    training exposure — even across heterogeneous clients that request
    different numbers of blocks.

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility.  If *None*, sampling is
        non-deterministic.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = seed
        self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(seed)
        # Keyed by (n_total, context) or n_total (legacy) → LongTensor of shape (n_total,)
        # Using Any to support both int and (int, str) keys.
        self._counts: Dict[Any, torch.Tensor] = {}

    # Expose counts for logging / inspection
    @property
    def counts(self) -> Dict[Any, torch.Tensor]:
        """Per-slot selection counts (read-only view).

        Key is ``(n_total, context)`` when a context is provided, or
        ``n_total`` for legacy call sites that omit context.
        """
        return self._counts

    def reset_counts(self) -> None:
        """Reset all selection counters to zero."""
        self._counts.clear()

    def select(
        self,
        n_want: int,
        n_total: int,
        context: Optional[str] = None,
    ) -> List[int]:
        """Select blocks, tracking counts per ``(n_total, context)`` bucket.

        When *context* is provided (e.g. ``"resnet_moe:block=3"``), each
        distinct context maintains its own counter so that separate block
        positions don't compete for the same probability mass.  Legacy
        callers that omit *context* fall back to the ``n_total``-keyed
        counter (original behaviour).
        """
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        # Choose bucket key: context-aware or legacy
        key: Any = (n_total, context) if context is not None else n_total

        if n_want == n_total:
            # Must take all — just update counts uniformly
            if key not in self._counts:
                self._counts[key] = torch.zeros(n_total, dtype=torch.long)
            self._counts[key] += 1
            return list(range(n_total))

        # Lazily initialise counter for this bucket
        if key not in self._counts:
            self._counts[key] = torch.zeros(n_total, dtype=torch.long)

        counts = self._counts[key].float()  # shape (n_total,)
        weights = 1.0 / (counts + 1.0)  # inverse-frequency, Laplace-smoothed

        # Weighted sampling without replacement via torch.multinomial
        selected = torch.multinomial(
            weights,
            n_want,
            replacement=False,
            generator=self._rng,
        )
        indices = sorted(selected.tolist())

        # Update counters
        for idx in indices:
            self._counts[key][idx] += 1

        return indices


class RLSelectorV4(BlockSelector):
    """Permutation-based RL with shared Q-values and prefix-nesting guarantee.

    Key improvements over V3:

    1. **Shared Q-values** (no ``n_want`` in key): All tiers update the same
       Q-table for each block index, so the learned ranking is consistent
       across tiers.  Tier-k always selects the top-k blocks by score →
       nesting is guaranteed by construction.

    2. **Permutation-based committed policy**: A single ranked permutation per
       ``(ctx, n_total)``.  Tier-k gets ``sorted(perm[:k])``.  No per-tier
       independent selections that can violate nesting.

    3. **Prefix bias** (``-idx * prior_strength``): Lower block indices get a
       permanent score bonus.  This ensures RL starts from (and returns to)
       prefix-like selections when the Q-signal is weak / noisy.

    4. **Rate-based A/B test**: Compare the loss-improvement *rate* before and
       after a permutation change (not the absolute EMA value).  Eliminates
       the bias in V3 where loss always decreases so every change was accepted.

    5. **Single policy update per round**: A guard flag ensures
       ``_update_committed_policy`` fires at most once per round even when
       multiple clients call ``begin_sample`` in the same round.
    """

    def __init__(
        self,
        c: float = 0.3,
        q_lr: float = 0.1,
        loss_ema_alpha: float = 0.1,
        reward_clip: float = 0.5,
        warmup_rounds: int = 200,
        commit_interval: int = 50,
        prior_strength: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        self._c = c
        self._q_lr = q_lr
        self._loss_ema_alpha = loss_ema_alpha
        self._reward_clip = reward_clip
        self._warmup_rounds = warmup_rounds
        self._commit_interval = commit_interval
        self._prior_strength = prior_strength
        self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(seed)

        # Q-values: (ctx, n_total, idx) — shared across all tiers (no n_want)
        self._q_values: Dict[Tuple, float] = {}
        self._q_counts: Dict[Tuple, int] = {}

        # Per-tier loss EMA for reward normalization
        self._tier_loss_ema: Dict[int, float] = {}

        # Committed permutation: (ctx, n_total) → [p0, p1, p2, p3]
        # perm[0] = highest-priority block (always in n_want=1 selection)
        # tier-k selects sorted(perm[:k])
        self._committed_perm: Dict[Tuple[str, int], List[int]] = {}

        # A/B test state: (ctx, n_total) → experiment info
        self._pending_exp: Dict[Tuple, Dict] = {}

        # EMA at the previous commit boundary (for rate comparison)
        self._prev_commit_ema: Dict[int, float] = {}

        # Guard: track last round where policy was updated
        self._last_policy_update_round: int = -1

        # Current sample tracking (reset each begin_sample)
        self._sample_selected: set = set()  # (ctx, n_total, idx)
        self._sample_n_want: Optional[int] = None
        self._total_samples: int = 0
        self._current_round: int = 0

    def begin_sample(self, round_idx: int) -> None:
        self._current_round = round_idx
        self._sample_selected.clear()
        self._sample_n_want = None

        # A-2 FIX: increment _total_samples once per round (not once per client)
        self._total_samples += 1

        # A-3 FIX: at the very first round after warmup ends, snapshot current
        # tier loss EMA into _prev_commit_ema so the first A/B test evaluation
        # has a valid baseline and can actually revert a bad permutation change.
        if round_idx == self._warmup_rounds + 1:
            for n_want, ema in self._tier_loss_ema.items():
                self._prev_commit_ema[n_want] = ema

        # Trigger policy update exactly once per round at commit boundaries
        if (
            round_idx > self._warmup_rounds
            and self._committed_perm
            and (round_idx - self._warmup_rounds) % self._commit_interval == 1
            and self._last_policy_update_round != round_idx
        ):
            self._last_policy_update_round = round_idx
            self._update_committed_policy()

    def _score_block(self, ctx: str, n_total: int, idx: int) -> float:
        key = (ctx, n_total, idx)
        q = self._q_values.get(key, 0.0)
        n = self._q_counts.get(key, 0)
        explore = self._c * math.sqrt(math.log(self._total_samples + 2) / (n + 1))
        prefix_bias = -idx * self._prior_strength  # penalise higher block indices
        return q + explore + prefix_bias

    def _compute_perm(self, ctx: str, n_total: int) -> List[int]:
        """Sort blocks by descending score to get the committed permutation."""
        return sorted(
            range(n_total),
            key=lambda i: self._score_block(ctx, n_total, i),
            reverse=True,
        )

    def _update_committed_policy(self) -> None:
        """Rate-based A/B test for permutation update.

        1. Evaluate pending experiments from the previous interval:
           compare loss-improvement rate BEFORE the change vs AFTER.
           Revert if convergence slowed by more than 30 %.
        2. Start one new experiment: pick a random context, propose the
           Q+UCB permutation, and record it for evaluation next interval.
        """
        perm_keys = list(self._committed_perm.keys())
        if not perm_keys:
            return

        # 1. Evaluate pending experiments
        for perm_key in list(self._pending_exp.keys()):
            exp = self._pending_exp.pop(perm_key)
            n_want = exp["n_want"]
            pre_ema = exp["pre_ema"]
            pre_prev_ema = exp["pre_prev_ema"]

            # A-4 FIX: only evaluate if cur_ema comes from real data (not a default).
            # If n_want_track never had any client train during this interval,
            # post_rate = 0 → spurious revert. Skip evaluation in that case.
            if n_want not in self._tier_loss_ema:
                # No data for this tier yet: keep the new perm (benefit of the doubt)
                print(
                    f"[RLv4 R={self._current_round}] SKIP EVAL "
                    f"{perm_key[0]}: no EMA data for tier n_want={n_want}",
                    flush=True,
                )
                continue

            cur_ema = self._tier_loss_ema[n_want]

            # Rate BEFORE change: how much loss improved over previous interval
            pre_rate = max(pre_prev_ema - pre_ema, 0.0)
            # Rate AFTER change: how much loss improved over this interval
            post_rate = max(pre_ema - cur_ema, 0.0)

            # Revert if convergence clearly slowed (< 70 % of pre-rate)
            if pre_rate > 1e-6 and post_rate < pre_rate * 0.7:
                self._committed_perm[perm_key] = exp["old_perm"]
                print(
                    f"[RLv4 R={self._current_round}] REVERT "
                    f"{perm_key[0]}: rate {pre_rate:.5f}→{post_rate:.5f}",
                    flush=True,
                )
            else:
                print(
                    f"[RLv4 R={self._current_round}] KEEP "
                    f"{perm_key[0]}: rate {pre_rate:.5f}→{post_rate:.5f}",
                    flush=True,
                )

        # Snapshot current EMA as prev_commit_ema for next interval's rate calc
        for n_want, ema in self._tier_loss_ema.items():
            self._prev_commit_ema[n_want] = ema

        # 2. Start a new experiment: pick ONE random context to perturb
        perm_idx = int(torch.randint(len(perm_keys), (1,), generator=self._rng).item())
        perm_key = perm_keys[perm_idx]
        ctx, n_total = perm_key
        old_perm = list(self._committed_perm[perm_key])
        new_perm = self._compute_perm(ctx, n_total)

        if new_perm != old_perm:
            # Track the smallest tier whose block-set changes (most sensitive)
            n_want_track = n_total - 1
            for k in range(1, n_total):
                if set(old_perm[:k]) != set(new_perm[:k]):
                    n_want_track = k
                    break

            pre_ema = self._tier_loss_ema.get(n_want_track, 0.0)
            pre_prev_ema = self._prev_commit_ema.get(n_want_track, pre_ema)

            self._pending_exp[perm_key] = {
                "old_perm": old_perm,
                "n_want": n_want_track,
                "pre_ema": pre_ema,
                "pre_prev_ema": pre_prev_ema,
            }
            self._committed_perm[perm_key] = new_perm
            print(
                f"[RLv4 R={self._current_round}] TRY "
                f"{perm_key[0]}: {old_perm}→{new_perm}",
                flush=True,
            )
        else:
            print(
                f"[RLv4 R={self._current_round}] NO CHANGE "
                f"{perm_key[0]} (Q-ranking already matches committed perm)",
                flush=True,
            )

    def select(
        self, n_want: int, n_total: int, context: Optional[str] = None
    ) -> List[int]:
        assert 1 <= n_want <= n_total
        ctx = context or ""
        perm_key = (ctx, n_total)

        if n_want == n_total:
            selected = list(range(n_total))
            # CRITICAL: track all-block selections so Q-counts are updated for
            # every block (including the highest-index block that would otherwise
            # have count=0 forever, causing its UCB bonus to dominate).
            # A-5 FIX: always track (even during warmup) so EMA is populated for
            # the full-tier; previously warmup skipped this → _tier_loss_ema[n_total]
            # was never set during warmup → stale/missing EMA at warmup boundary.
            for idx in selected:
                self._sample_selected.add((ctx, n_total, idx))
            self._sample_n_want = n_want
            return selected

        if self._current_round <= self._warmup_rounds:
            # Warmup: always use prefix; initialise committed perm to identity
            selected = list(range(n_want))
            if perm_key not in self._committed_perm:
                self._committed_perm[perm_key] = list(range(n_total))
        else:
            # Active: use committed permutation
            if perm_key not in self._committed_perm:
                self._committed_perm[perm_key] = list(range(n_total))
            perm = self._committed_perm[perm_key]
            # Take the top n_want entries and sort for consistent block assembly
            selected = sorted(perm[:n_want])

        for idx in selected:
            self._sample_selected.add((ctx, n_total, idx))
        self._sample_n_want = n_want
        return selected

    def finalize_sample(self, train_loss: float, round_idx: int) -> None:
        if not self._sample_selected or self._sample_n_want is None:
            return

        n_want = self._sample_n_want

        # A-7 FIX: snapshot old EMA *before* updating so the reward baseline
        # reflects the historical average, not the just-updated value.
        # Update per-tier loss EMA (always, including during warmup)
        a = self._loss_ema_alpha
        if n_want not in self._tier_loss_ema:
            old_ema = float(train_loss)
            self._tier_loss_ema[n_want] = float(train_loss)
        else:
            old_ema = self._tier_loss_ema[n_want]
            self._tier_loss_ema[n_want] = a * float(train_loss) + (1.0 - a) * old_ema

        # During warmup: track EMA only, skip Q-value updates
        if self._current_round <= self._warmup_rounds:
            self._sample_selected.clear()
            self._sample_n_want = None
            return

        # Compute reward using old_ema as baseline (A-7 fix)
        baseline = old_ema
        if baseline > 1e-6:
            raw_reward = (baseline - float(train_loss)) / baseline
        else:
            raw_reward = 0.0
        reward = max(-self._reward_clip, min(self._reward_clip, raw_reward))
        # NOTE: full reward per block (no n_want dilution — the reward reflects
        # the collective contribution of all selected blocks)

        # Update shared Q-values with count-decayed LR for convergence
        for key in self._sample_selected:
            self._q_counts[key] = self._q_counts.get(key, 0) + 1
            cnt = self._q_counts[key]
            lr = self._q_lr / (1.0 + 0.01 * cnt)  # decaying LR
            old_q = self._q_values.get(key, 0.0)
            self._q_values[key] = old_q + lr * (reward - old_q)

        # A-2 FIX: _total_samples is now incremented once per round in
        # begin_sample(), not here. Removed from finalize_sample to prevent
        # 10x over-counting (one call per client per round).

        # Periodic logging
        if self._total_samples % 200 == 0:
            tier_ema_str = "  ".join(
                f"n{k}:{v:.4f}" for k, v in sorted(self._tier_loss_ema.items())
            )
            print(
                f"[RLv4 T={self._total_samples} R={self._current_round}] "
                f"tier_loss_ema=({tier_ema_str})",
                flush=True,
            )
            for (c, n), perm in sorted(self._committed_perm.items()):
                if c == "resnet_coupled:layer0":
                    q_str = "  ".join(
                        f"b{i}:Q={self._q_values.get((c, n, i), 0.0):.3f}"
                        f",N={self._q_counts.get((c, n, i), 0)}"
                        for i in range(n)
                    )
                    print(f"  perm {c}={perm}  [{q_str}]", flush=True)

        self._sample_selected.clear()
        self._sample_n_want = None


class RLSelector(RLSelectorV4):
    """Backward-compatible alias for legacy selector name."""


# ═══════════════════════════════════════════════════════════════════════════
# Layer Selection
# ═══════════════════════════════════════════════════════════════════════════


class LayerSelector(ABC):
    """Strategy for choosing which layers to include."""

    @abstractmethod
    def select(self, n_want: int, n_total: int) -> List[int]:
        """Return ``n_want`` layer indices out of ``n_total``.

        Returns
        -------
        list[int]
            Sorted layer indices.
        """


class PrefixLayerSelector(LayerSelector):
    """Take the first ``n_want`` layers: [0, 1, ..., n_want-1]."""

    def select(self, n_want: int, n_total: int) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        return list(range(n_want))


class UniformLayerSelector(LayerSelector):
    """Uniformly spaced layers.  E.g. 2-of-24 → [0, 12]."""

    def select(self, n_want: int, n_total: int) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        if n_want == n_total:
            return list(range(n_total))
        # Evenly spaced, always includes layer 0
        indices = [
            round(i * (n_total - 1) / (n_want - 1)) if n_want > 1 else 0
            for i in range(n_want)
        ]
        # Deduplicate and sort (shouldn't happen if n_want <= n_total)
        return sorted(set(indices))


class RandomLayerSelector(LayerSelector):
    """Randomly sample ``n_want`` layers each call (without replacement)."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(seed)

    def select(self, n_want: int, n_total: int) -> List[int]:
        assert 1 <= n_want <= n_total, f"n_want={n_want} out of range [1, {n_total}]"
        if n_want == n_total:
            return list(range(n_total))
        perm = torch.randperm(n_total, generator=self._rng)
        return sorted(perm[:n_want].tolist())


# ═══════════════════════════════════════════════════════════════════════════
# Pool Type Spec
# ═══════════════════════════════════════════════════════════════════════════


class ParamDim(Enum):
    """Semantic role of a tensor dimension in a pool type."""

    HIDDEN = "hidden"  # blocked with G_h
    INTERMEDIATE = "intermediate"  # blocked with G_i
    FIXED = "fixed"  # not blocked (vocab, position, type_vocab, num_classes)


@dataclass
class DimSpec:
    """Specification for one dimension of a pool type's block."""

    role: ParamDim
    full_size: int  # size in the largest model
    block_size: Optional[int]  # G_h, G_i, or None (= full_size, no blocking)
    scale: int = 1  # multiplier for n_h (e.g. ResNet stage2 uses scale=2)

    @property
    def n_blocks(self) -> int:
        """Number of blocks along this dimension in the largest model."""
        if self.block_size is None or self.block_size >= self.full_size:
            return 1
        return self.full_size // self.block_size


@dataclass
class PoolTypeSpec:
    """Metadata for one pool type (e.g. 'query_w')."""

    name: str
    dims: List[DimSpec]  # one per tensor dimension
    is_layered: bool = True  # does this pool have per-layer blocks?

    @property
    def block_shape(self) -> Tuple[int, ...]:
        """Shape of a single block."""
        return tuple(
            d.block_size if d.block_size is not None else d.full_size for d in self.dims
        )

    @property
    def n_blocks_per_dim(self) -> Tuple[int, ...]:
        """Number of blocks along each dimension (in the largest model)."""
        return tuple(d.n_blocks for d in self.dims)


# ═══════════════════════════════════════════════════════════════════════════
# Pool Schema
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ParamMapping:
    """Maps a state_dict key to a pool type."""

    pool_type: str  # name of pool type (e.g. 'query_w')
    layer_idx: Optional[int]  # None for non-layered params


@dataclass
class PoolSchema:
    """Full schema for an architecture.

    Provides:
    - ``pool_types``: name → PoolTypeSpec
    - ``param_map``: state_dict key → ParamMapping
    - ``n_layers``: total number of layers in the largest model
    """

    pool_types: Dict[str, PoolTypeSpec]
    param_map: Dict[str, ParamMapping]
    n_layers: int

    def get_pool_type(self, name: str) -> PoolTypeSpec:
        return self.pool_types[name]


# ═══════════════════════════════════════════════════════════════════════════
# Client Spec
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ClientSpec:
    """What a client needs from the pool.

    Architecture-specific fields:
    - ``n_h``: number of hidden blocks (hidden_size = n_h * G_h)
    - ``n_i``: number of intermediate blocks (inter_size = n_i * G_i)
    - ``n_layers``: number of encoder layers to include

    For backward compatibility with the old API, ``width_ratio`` and
    ``depth`` are kept as alternative ways to specify the same thing.

    ResNet-specific:
    - ``resnet_stage_depths``: per-stage BasicBlock counts (e.g. [2,2,2,2])
    """

    n_h: int = 16  # hidden blocks (BERT-Large: 1024/64 = 16)
    n_i: int = 16  # intermediate blocks (BERT-Large: 4096/256 = 16)
    n_layers: int = 24  # encoder layers

    # Legacy fields (used by fmp_train.py)
    width_ratio: float = 1.0
    depth: int = 24

    # Number of classes (needed for cls_b pool which has no blocking)
    num_labels: int = 3

    # ResNet-specific: per-stage depths
    resnet_stage_depths: List[int] = field(default_factory=lambda: [3, 4, 6, 3])

    # ResNet-specific: per-stage channel widths (e.g. [16,32,64,128] for tiny).
    # With constant G, this is the canonical width specification; n_h is kept
    # for backward-compat with non-ResNet architectures.
    resnet_stage_channels: List[int] = field(default_factory=list)

    # VGG-specific: per-stage depths
    vgg_stage_depths: List[int] = field(default_factory=lambda: [2, 2, 3, 3, 3])


# ═══════════════════════════════════════════════════════════════════════════
# Block Pool (main class)
# ═══════════════════════════════════════════════════════════════════════════

# Block key: tuple of ints identifying a block within a pool.
# For 2D layered params: (layer_idx, row, col)
# For 1D layered params: (layer_idx, idx)
# For 2D non-layered params: (row, col)
# For 1D non-layered params: (idx,)
# For unblocked params: ()  (single block)
BlockKey = Tuple[int, ...]
SelectionPlan = Dict[str, Any]


def _is_importance_family_mode(mode: str) -> bool:
    return mode in {"importance_sync", "importance_pr_sync", "importance_ccpr_sync"}


# ═══════════════════════════════════════════════════════════════════════════
# Tensor Pool Backend (Phase 1+2 performance refactor)
# ═══════════════════════════════════════════════════════════════════════════


def _compute_grid_shape(
    pt_spec: PoolTypeSpec, n_layers: int
) -> Tuple[int, ...]:
    """Compute the full tensor shape for a pool type.

    Returns a shape tuple like:
      - Layered 2D: (n_layers, n_blocks_0, n_blocks_1, block_size_0, block_size_1)
      - Layered 1D: (n_layers, n_blocks_0, block_size_0)
      - Non-layered 2D: (n_blocks_0, n_blocks_1, block_size_0, block_size_1)
      - Unblocked: (*block_shape,)  — grid dims are all 1, collapsed
    """
    grid_dims = list(pt_spec.n_blocks_per_dim)
    block_dims = list(pt_spec.block_shape)
    if pt_spec.is_layered:
        return tuple([n_layers] + grid_dims + block_dims)
    return tuple(grid_dims + block_dims)


def _grid_ndim(pt_spec: PoolTypeSpec) -> int:
    """Number of grid (indexing) dimensions for a pool type.

    This is (1 if layered else 0) + len(n_blocks_per_dim).
    """
    return (1 if pt_spec.is_layered else 0) + len(pt_spec.n_blocks_per_dim)


class _TensorPoolDictView:
    """Dict-like view over a contiguous tensor for one pool type.

    Provides backward-compatible dict[BlockKey, Tensor] access over the
    underlying contiguous ``_tensor_pools`` storage.  All reads and writes
    go through the same underlying tensor memory — no copies.
    """

    __slots__ = ("_tensor", "_pt_spec", "_n_layers", "_ndim_grid", "_grid_shape")

    def __init__(
        self,
        tensor: torch.Tensor,
        pt_spec: PoolTypeSpec,
        n_layers: int,
    ) -> None:
        self._tensor = tensor
        self._pt_spec = pt_spec
        self._n_layers = n_layers
        self._ndim_grid = _grid_ndim(pt_spec)
        # Pre-compute grid shape (layer?, n_blocks_0, n_blocks_1, ...)
        if pt_spec.is_layered:
            self._grid_shape = (n_layers,) + pt_spec.n_blocks_per_dim
        else:
            self._grid_shape = pt_spec.n_blocks_per_dim

    def _normalize_key(self, key: BlockKey) -> Tuple[int, ...]:
        """Normalize a block key into a valid tensor index tuple."""
        if not key:
            # Unblocked param — key=() maps to all-zero grid indices
            return tuple([0] * self._ndim_grid)
        return tuple(key)

    def _key_from_grid_idx(self, grid_idx: Tuple[int, ...]) -> BlockKey:
        """Convert a grid index tuple back into a BlockKey.

        For non-layered types: grid_idx IS the key (possibly ()).
        For layered types: grid_idx already includes the layer dim.
        """
        return tuple(grid_idx)

    def __getitem__(self, key: BlockKey) -> torch.Tensor:
        idx = self._normalize_key(key)
        return self._tensor[idx]

    def __setitem__(self, key: BlockKey, value: torch.Tensor) -> None:
        idx = self._normalize_key(key)
        self._tensor[idx] = value

    def __contains__(self, key: BlockKey) -> bool:
        idx = self._normalize_key(key)
        # Check if all indices are within bounds
        for i, dim_idx in enumerate(idx):
            if dim_idx < 0 or dim_idx >= self._grid_shape[i]:
                return False
        return True

    def items(self):
        """Yield (key, tensor_slice) for all valid grid positions.

        Keys match what ``_decompose_param`` / ``_enum_decompose`` produce:
        - Layered 2D: (layer_idx, row, col)
        - Layered 1D: (layer_idx, idx)
        - Non-layered: tuple(idx_parts) — e.g. (0,) for 1D, (0,0) for 2D
        - Truly unblocked (0-dim): ()  — only if ndim==0
        """
        ndim = len(self._pt_spec.dims)
        if self._pt_spec.is_layered:
            for layer_idx in range(self._n_layers):
                for grid_idx in itertools.product(
                    *[range(n) for n in self._pt_spec.n_blocks_per_dim]
                ):
                    key = (layer_idx, *grid_idx)
                    yield key, self._tensor[key]
        else:
            if ndim == 0:
                # Truly scalar — no dims at all
                yield (), self._tensor
            else:
                for grid_idx in itertools.product(
                    *[range(n) for n in self._pt_spec.n_blocks_per_dim]
                ):
                    key = tuple(grid_idx)
                    yield key, self._tensor[grid_idx]

    def values(self):
        for _, v in self.items():
            yield v

    def keys(self):
        for k, _ in self.items():
            yield k

    def __len__(self) -> int:
        result = 1
        for n in self._grid_shape:
            result *= n
        return result

    def __iter__(self):
        yield from self.keys()

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default


def _importance_softmax_weights(
    p_tilde: List[float],
    scores: List[float],
    tau: float,
) -> List[float]:
    scaled = [score / tau for score in scores]
    max_scaled = max(scaled) if scaled else 0.0
    exp_terms = [p * math.exp(s - max_scaled) for p, s in zip(p_tilde, scaled)]
    z = sum(exp_terms)
    if z <= 0:
        return p_tilde
    return [e / z for e in exp_terms]


class BlockPool:
    """Type-separated, explicitly indexed block pool.

    Storage layout::

        self.pools[pool_type_name] = {
            block_key: Tensor   # shape = pool_type.block_shape
        }

    The ``block_key`` encodes (layer_idx?, block_indices...).
    """

    def __init__(
        self,
        schema: PoolSchema,
        pools: Optional[Dict[str, Dict[BlockKey, torch.Tensor]]] = None,
    ) -> None:
        self.schema = schema

        # --- Legacy dict-of-dicts storage (kept for backward compat) ---
        self._dict_pools: Dict[str, Dict[BlockKey, torch.Tensor]] = pools or {}

        # --- Contiguous tensor storage (Phase 1 performance refactor) ---
        # Each pool type maps to a single contiguous tensor whose shape is
        #   (n_layers?, n_blocks_0, n_blocks_1, ..., block_size_0, block_size_1, ...)
        self._tensor_pools: Dict[str, torch.Tensor] = {}
        self._tensor_pools_built: bool = False

        # --- Full-param storage (Phase 3 performance refactor) ---
        # Stores the FULL parameter tensor per pool type, NO block decomposition.
        # Shape: (n_layers, full_dim0, full_dim1, ...) for layered types,
        #        (full_dim0, ...) for non-layered types.
        # Assembly uses channel-level index_select; submit uses scatter-add.
        self._full_params: Dict[str, torch.Tensor] = {}
        self._full_params_built: bool = False

        # Full-param aggregation buffers (Phase 3)
        self._full_agg_acc: Dict[str, torch.Tensor] = {}   # same shape as _full_params, float32
        self._full_agg_wt: Dict[str, torch.Tensor] = {}    # weight per channel-block (hidden dims only)

        # --- Tensor aggregation buffers (Phase 2 performance refactor) ---
        # Replaces _agg_buf's dict-of-dicts with contiguous tensors.
        # Shape matches _tensor_pools (float32 accumulator).
        self._agg_acc: Dict[str, torch.Tensor] = {}   # weighted sum
        self._agg_wt: Dict[str, torch.Tensor] = {}    # grid-shaped weight
        self._agg_cnt: Dict[str, torch.Tensor] = {}   # grid-shaped count
        self._agg_first_round: Dict[str, torch.Tensor] = {}  # grid-shaped first-round

        # Aggregation accumulators (legacy dict path, kept for
        # importance_* modes which are harder to vectorize):
        #   pool_type -> block_key -> (sum, weight, n_contributors, first_round)
        self._agg_buf: Dict[
            str, Dict[BlockKey, Tuple[torch.Tensor, float, int, int]]
        ] = {}
        self._current_round: int = 0  # set externally before each aggregate()

        # Importance-aware aggregation buffer (Eqs.17-22):
        #   pool_type -> block_key -> list of (updated_block, sample_weight)
        # Each entry stores per-client contributions separately so that
        # we can compute per-client deltas and update magnitudes.
        self._importance_agg_buf: Dict[
            str, Dict[BlockKey, List[Tuple[torch.Tensor, float]]]
        ] = {}
        self._importance_total_weight: float = 0.0

        # Auto-build tensor pools if dict pools were provided
        if self._dict_pools:
            self._build_tensor_pools()

    # ------------------------------------------------------------------
    # Tensor pool backend
    # ------------------------------------------------------------------

    @property
    def pools(self) -> Dict[str, Any]:
        """Dict-like access to pool blocks.

        When tensor pools are built, returns ``_TensorPoolDictView`` wrappers
        over the contiguous tensors.  Otherwise returns the legacy dict storage.
        """
        if self._tensor_pools_built:
            return {
                pt_name: _TensorPoolDictView(
                    self._tensor_pools[pt_name],
                    self.schema.pool_types[pt_name],
                    self.schema.n_layers,
                )
                for pt_name in self._tensor_pools
            }
        return self._dict_pools

    @pools.setter
    def pools(self, value: Dict[str, Dict[BlockKey, torch.Tensor]]) -> None:
        """Setter for backward compatibility (e.g. ``pool.pools = {...}``)."""
        self._dict_pools = value
        self._tensor_pools_built = False
        self._tensor_pools.clear()

    def _build_tensor_pools(self) -> None:
        """Convert ``_dict_pools`` into contiguous tensors.

        Called once at the end of ``from_model()`` and ``load_state_dict()``.
        After this, all read/write operations go through ``_tensor_pools``.
        """
        self._tensor_pools = {}
        for pt_name, block_dict in self._dict_pools.items():
            if not block_dict:
                continue
            pt_spec = self.schema.pool_types[pt_name]
            shape = _compute_grid_shape(pt_spec, self.schema.n_layers)
            # Determine dtype from first block
            first_block = next(iter(block_dict.values()))
            dtype = first_block.dtype
            device = first_block.device
            tensor = torch.zeros(shape, dtype=dtype, device=device)
            ndim_grid = _grid_ndim(pt_spec)
            for key, block in block_dict.items():
                if key:
                    tensor[key] = block
                else:
                    # Unblocked param: key=(), index all grid dims at 0
                    idx = tuple([0] * ndim_grid)
                    tensor[idx] = block
            self._tensor_pools[pt_name] = tensor
        self._tensor_pools_built = True
        # Free dict storage to save memory
        self._dict_pools.clear()

    def _ensure_tensor_pools(self) -> None:
        """Lazily build tensor pools if not yet built."""
        if not self._tensor_pools_built:
            self._build_tensor_pools()

    # ------------------------------------------------------------------
    # Full-param storage (Phase 3 — no block decomposition)
    # ------------------------------------------------------------------

    def _build_full_params(self) -> None:
        """Build full param storage from existing tensor pools.

        For each pool_type, permute and reshape the grid tensor from
        (n_layers?, n_blocks_0, ..., block_size_0, ...) into
        (n_layers?, full_dim0, full_dim1, ...) where full_dim_i = n_blocks_i * block_size_i.
        """
        if not self._tensor_pools_built:
            return
        self._full_params = {}
        for pt_name, grid_tensor in self._tensor_pools.items():
            pt_spec = self.schema.pool_types[pt_name]
            ndim = len(pt_spec.dims)
            if ndim == 0:
                # Truly unblocked — just clone as-is
                self._full_params[pt_name] = grid_tensor.clone()
                continue

            if pt_spec.is_layered:
                # grid_tensor: (n_layers, nb0, nb1, ..., bs0, bs1, ...)
                n_layers = grid_tensor.shape[0]
                # Build permutation: keep layer dim first, then interleave (nbi, bsi)
                perm = [0]
                for i in range(ndim):
                    perm.append(1 + i)          # nb_i (grid dim)
                    perm.append(1 + ndim + i)   # bs_i (block dim)
                t = grid_tensor.permute(*perm).contiguous()
                # Shape: (n_layers, nb0, bs0, nb1, bs1, ...)
                final_shape = [n_layers]
                for i in range(ndim):
                    nb = pt_spec.n_blocks_per_dim[i]
                    bs = pt_spec.block_shape[i]
                    final_shape.append(nb * bs)
                self._full_params[pt_name] = t.reshape(*final_shape)
            else:
                # grid_tensor: (nb0, nb1, ..., bs0, bs1, ...)
                perm = []
                for i in range(ndim):
                    perm.append(i)          # nb_i
                    perm.append(ndim + i)   # bs_i
                t = grid_tensor.permute(*perm).contiguous()
                final_shape = []
                for i in range(ndim):
                    nb = pt_spec.n_blocks_per_dim[i]
                    bs = pt_spec.block_shape[i]
                    final_shape.append(nb * bs)
                self._full_params[pt_name] = t.reshape(*final_shape)

        self._full_params_built = True

    def _build_full_params_from_model(
        self, model_sd: Dict[str, torch.Tensor]
    ) -> None:
        """Build full param tensors directly from model state dict.

        No block decomposition — just copies param tensors directly into
        the layered/non-layered full-param storage.
        """
        self._full_params = {}
        schema = self.schema

        for param_name, mapping in schema.param_map.items():
            pt_name = mapping.pool_type
            pt_spec = schema.pool_types[pt_name]

            if param_name not in model_sd:
                continue
            param = model_sd[param_name]

            if pt_spec.is_layered and mapping.layer_idx is not None:
                if pt_name not in self._full_params:
                    # Allocate full tensor: (n_layers, *full_dims)
                    full_shape = [schema.n_layers] + [
                        d.full_size for d in pt_spec.dims
                    ]
                    self._full_params[pt_name] = torch.zeros(
                        full_shape, dtype=param.dtype, device=param.device
                    )
                self._full_params[pt_name][mapping.layer_idx] = param
            else:
                self._full_params[pt_name] = param.clone()

        self._full_params_built = True

    def _ensure_full_agg(self, pt_name: str) -> None:
        """Lazily allocate full-param aggregation buffers for ``pt_name``."""
        if pt_name in self._full_agg_acc:
            return
        full_t = self._full_params[pt_name]
        pt_spec = self.schema.pool_types[pt_name]
        # Accumulator: same shape as full param, float32
        self._full_agg_acc[pt_name] = torch.zeros_like(
            full_t, dtype=torch.float32
        )
        # Weight tensor: shape covers only the hidden/blocked dims
        # For a (n_layers, out, in, kH, kW) conv tensor where kH,kW are FIXED,
        # the weight tracks per-channel-block contributions, shape (n_layers, out, in).
        # For simplicity, use the same shape as full_t for the weight too —
        # the weight values will be identical across FIXED dims because we
        # broadcast. But we only need it per hidden-dim channel-block.
        # Efficient approach: weight shape = full_t shape with FIXED dims squeezed.
        wt_shape = list(full_t.shape)
        ndim = len(pt_spec.dims)
        offset = 1 if pt_spec.is_layered else 0
        # We keep all dims but set FIXED dims to 1 for broadcasting
        for i, dspec in enumerate(pt_spec.dims):
            if dspec.role == ParamDim.FIXED:
                wt_shape[offset + i] = 1
        self._full_agg_wt[pt_name] = torch.zeros(
            wt_shape, dtype=torch.float32, device=full_t.device
        )

    def _full_aggregate_sync(self) -> None:
        """Synchronous aggregate on full-param storage."""
        for pt_name in list(self._full_agg_acc.keys()):
            if pt_name not in self._full_params:
                continue
            acc = self._full_agg_acc[pt_name]
            wt = self._full_agg_wt[pt_name]
            pool = self._full_params[pt_name]

            # wt already has FIXED dims as 1 — it broadcasts correctly
            mask = wt > 0
            if not mask.any():
                continue
            # Expand mask and wt to match pool shape for element-wise ops
            wt_expanded = wt.expand_as(acc)
            mask_expanded = mask.expand_as(pool)

            update = acc / wt_expanded.clamp(min=1e-12)
            pool[mask_expanded] = update[mask_expanded].to(pool.dtype)

        self._full_agg_acc.clear()
        self._full_agg_wt.clear()

    def _sync_full_to_tensor_pools(self) -> None:
        """Synchronize full params back to tensor pool grid layout.

        Called after full-param aggregate to keep tensor pools and dict
        views consistent (for importance scoring and state_dict).
        """
        if not self._tensor_pools_built:
            return
        for pt_name, full_t in self._full_params.items():
            if pt_name not in self._tensor_pools:
                continue
            pt_spec = self.schema.pool_types[pt_name]
            ndim = len(pt_spec.dims)
            if ndim == 0:
                self._tensor_pools[pt_name].copy_(full_t)
                continue

            if pt_spec.is_layered:
                n_layers = full_t.shape[0]
                # Reshape full: (n_layers, nb0*bs0, nb1*bs1, ...) ->
                #   (n_layers, nb0, bs0, nb1, bs1, ...)
                interleaved = [n_layers]
                for i in range(ndim):
                    interleaved.append(pt_spec.n_blocks_per_dim[i])
                    interleaved.append(pt_spec.block_shape[i])
                t = full_t.reshape(*interleaved)
                # Permute: (n_layers, nb0, bs0, nb1, bs1, ...) ->
                #   (n_layers, nb0, nb1, ..., bs0, bs1, ...)
                perm = [0]
                # group nbi dims (at positions 1, 3, 5, ...)
                for i in range(ndim):
                    perm.append(1 + 2 * i)
                # then bsi dims (at positions 2, 4, 6, ...)
                for i in range(ndim):
                    perm.append(2 + 2 * i)
                self._tensor_pools[pt_name].copy_(
                    t.permute(*perm).contiguous()
                )
            else:
                interleaved = []
                for i in range(ndim):
                    interleaved.append(pt_spec.n_blocks_per_dim[i])
                    interleaved.append(pt_spec.block_shape[i])
                t = full_t.reshape(*interleaved)
                perm = []
                for i in range(ndim):
                    perm.append(2 * i)
                for i in range(ndim):
                    perm.append(1 + 2 * i)
                self._tensor_pools[pt_name].copy_(
                    t.permute(*perm).contiguous()
                )

    # ------------------------------------------------------------------
    # Tensor aggregation buffer management
    # ------------------------------------------------------------------

    def _ensure_agg_tensor(self, pt_name: str) -> None:
        """Lazily allocate tensor aggregation buffers for ``pt_name``."""
        if pt_name in self._agg_acc:
            return
        pool_t = self._tensor_pools[pt_name]
        pt_spec = self.schema.pool_types[pt_name]
        # Accumulator has same shape as pool tensor, but float32
        self._agg_acc[pt_name] = torch.zeros_like(pool_t, dtype=torch.float32)
        # Weight/count have grid shape only (no block dims)
        ndim_grid = _grid_ndim(pt_spec)
        grid_shape = pool_t.shape[:ndim_grid]
        self._agg_wt[pt_name] = torch.zeros(grid_shape, dtype=torch.float32,
                                             device=pool_t.device)
        self._agg_cnt[pt_name] = torch.zeros(grid_shape, dtype=torch.int32,
                                              device=pool_t.device)
        self._agg_first_round[pt_name] = torch.full(
            grid_shape, -1, dtype=torch.int32, device=pool_t.device
        )

    def _clear_agg_tensors(self) -> None:
        """Clear all tensor aggregation buffers."""
        self._agg_acc.clear()
        self._agg_wt.clear()
        self._agg_cnt.clear()
        self._agg_first_round.clear()

    # ------------------------------------------------------------------
    # Construction from a model
    # ------------------------------------------------------------------
    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        schema: PoolSchema,
    ) -> "BlockPool":
        """Decompose a full model into type-separated blocks.

        Parameters
        ----------
        model : nn.Module
            The largest model variant (e.g. BERT-Large).
        schema : PoolSchema
            Architecture-specific schema mapping param names to pool types.

        Returns
        -------
        BlockPool
        """
        sd = model.state_dict()
        pools: Dict[str, Dict[BlockKey, torch.Tensor]] = {}

        for param_name, mapping in schema.param_map.items():
            if param_name not in sd:
                raise KeyError(
                    f"Parameter {param_name!r} from schema not found in model. "
                    f"Available keys: {list(sd.keys())[:10]}..."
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

        pool = cls(schema=schema, pools=pools)
        # Also build full param storage directly from model state dict
        pool._build_full_params_from_model(sd)
        return pool

    # ------------------------------------------------------------------
    # Assemble a sub-model state_dict
    # ------------------------------------------------------------------
    def assemble_with_plan(
        self,
        spec: ClientSpec,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
    ) -> Tuple[Dict[str, torch.Tensor], SelectionPlan]:
        if block_selector is None:
            block_selector = PrefixSelector()
        if layer_selector is None:
            layer_selector = PrefixLayerSelector()

        selected_layers = layer_selector.select(spec.n_layers, self.schema.n_layers)
        layer_map = {pool_l: sub_l for sub_l, pool_l in enumerate(selected_layers)}

        result: Dict[str, torch.Tensor] = {}
        param_selections: Dict[str, List[List[int]]] = {}

        for param_name, mapping in self.schema.param_map.items():
            pt_spec = self.schema.get_pool_type(mapping.pool_type)

            if pt_spec.is_layered:
                if mapping.layer_idx not in layer_map:
                    continue
                sub_layer_idx = layer_map[mapping.layer_idx]
            else:
                sub_layer_idx = None

            n_want_per_dim = _client_blocks_per_dim(pt_spec, spec)
            sel_per_dim: List[List[int]] = []
            for n_want, n_total in zip(n_want_per_dim, pt_spec.n_blocks_per_dim):
                sel_per_dim.append(
                    block_selector.select(n_want, n_total, context=mapping.pool_type)
                )

            # Use full-param fast path if available, then tensor, then dict
            if self._full_params_built and mapping.pool_type in self._full_params:
                assembled = _full_assemble(
                    self._full_params[mapping.pool_type],
                    pt_spec,
                    mapping.layer_idx,
                    sel_per_dim,
                )
            elif self._tensor_pools_built and mapping.pool_type in self._tensor_pools:
                assembled = _tensor_assemble(
                    self._tensor_pools[mapping.pool_type],
                    pt_spec,
                    mapping.layer_idx,
                    sel_per_dim,
                )
            else:
                assembled = _assemble_blocks(
                    pool=self.pools[mapping.pool_type],
                    pt_spec=pt_spec,
                    layer_idx=mapping.layer_idx,
                    sel_per_dim=sel_per_dim,
                )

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
            param_selections[param_name] = [list(v) for v in sel_per_dim]

        plan: SelectionPlan = {
            "selected_layers": list(selected_layers),
            "param_selections": param_selections,
        }
        return result, plan

    def assemble(
        self,
        spec: ClientSpec,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
    ) -> Dict[str, torch.Tensor]:
        """Select and concatenate blocks into a sub-model state_dict.

        Parameters
        ----------
        spec : ClientSpec
            Client requirements (n_h, n_i, n_layers, num_labels).
        block_selector : BlockSelector, optional
            Block selection strategy (default: PrefixSelector).
        layer_selector : LayerSelector, optional
            Layer selection strategy (default: PrefixLayerSelector).

        Returns
        -------
        dict[str, Tensor]
            State dict loadable into a sub-model.
        """
        result, _ = self.assemble_with_plan(
            spec=spec,
            block_selector=block_selector,
            layer_selector=layer_selector,
        )
        return result

    # ------------------------------------------------------------------
    # Submit updated params
    # ------------------------------------------------------------------
    def submit(
        self,
        updated_sd: Dict[str, torch.Tensor],
        spec: ClientSpec,
        weight: float = 1.0,
        block_selector: Optional[BlockSelector] = None,
        layer_selector: Optional[LayerSelector] = None,
        selection_plan: Optional[SelectionPlan] = None,
        current_round: int = 0,
        agg_mode: str = "sync",
        width_scaling_alpha: float = 0.0,
    ) -> None:
        """Decompose updated sub-model params back into blocks and accumulate.

        Parameters
        ----------
        updated_sd : dict[str, Tensor]
            Updated state dict from a client (uses sub-model layer numbering).
        spec : ClientSpec
            Same spec used during assemble.
        weight : float
            Client weight (e.g. number of training samples).
        block_selector : BlockSelector, optional
        layer_selector : LayerSelector, optional
        width_scaling_alpha : float
            Width-aware aggregation scaling exponent.  When non-zero, each
            submitted block delta is scaled by ``width_ratio ** alpha`` so
            that narrow-model updates are down-weighted to match the
            optimization geometry of wider models.  0 = disabled (default).
        """
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("weight must be a finite positive number")
        if not math.isfinite(width_scaling_alpha):
            raise ValueError("width_scaling_alpha must be finite")

        if block_selector is None:
            block_selector = PrefixSelector()
        if layer_selector is None:
            layer_selector = PrefixLayerSelector()

        if selection_plan is not None:
            selected_layers = list(selection_plan.get("selected_layers", []))
        else:
            selected_layers = layer_selector.select(spec.n_layers, self.schema.n_layers)

        importance_contributed = False
        layer_map = {pool_l: sub_l for sub_l, pool_l in enumerate(selected_layers)}
        param_selections = {}
        if selection_plan is not None:
            maybe = selection_plan.get("param_selections", {})
            if isinstance(maybe, dict):
                param_selections = maybe

        for param_name, mapping in self.schema.param_map.items():
            pt_spec = self.schema.get_pool_type(mapping.pool_type)

            if pt_spec.is_layered:
                if mapping.layer_idx not in layer_map:
                    continue
                sub_layer_idx = layer_map[mapping.layer_idx]
            else:
                sub_layer_idx = None

            # Find the corresponding key in updated_sd
            sub_param_name = param_name
            if (
                pt_spec.is_layered
                and sub_layer_idx is not None
                and mapping.layer_idx is not None
            ):
                pool_layer: int = mapping.layer_idx
                sub_param_name = _remap_layer_in_name(
                    param_name, pool_layer, sub_layer_idx
                )

            if sub_param_name not in updated_sd:
                continue

            updated_param = updated_sd[sub_param_name]

            # Determine block selection
            sel_per_dim = param_selections.get(param_name)
            if sel_per_dim is None:
                n_want_per_dim = _client_blocks_per_dim(pt_spec, spec)
                sel_per_dim = []
                for n_want, n_total in zip(n_want_per_dim, pt_spec.n_blocks_per_dim):
                    sel_per_dim.append(block_selector.select(n_want, n_total))

            # Width-aware aggregation scaling: scale the update delta by
            # width_ratio ** alpha before accumulation so that narrow-model
            # updates are normalised to the same magnitude as wide-model ones.
            if (width_scaling_alpha != 0.0
                    and spec.width_ratio != 1.0):
                scale_factor = spec.width_ratio ** width_scaling_alpha
                # Reconstruct the old (pre-training) parameter from the pool
                if (self._full_params_built
                        and mapping.pool_type in self._full_params):
                    old_param = _full_assemble(
                        self._full_params[mapping.pool_type],
                        pt_spec, mapping.layer_idx, sel_per_dim,
                    )
                elif (self._tensor_pools_built
                        and mapping.pool_type in self._tensor_pools):
                    old_param = _tensor_assemble(
                        self._tensor_pools[mapping.pool_type],
                        pt_spec, mapping.layer_idx, sel_per_dim,
                    )
                else:
                    old_param = _assemble_blocks(
                        self.pools[mapping.pool_type],
                        pt_spec, mapping.layer_idx, sel_per_dim,
                    )
                old_param = old_param.float()
                updated_float = updated_param.float()
                delta = updated_float - old_param
                updated_param = old_param + delta * scale_factor

            # Decompose updated param into blocks and accumulate
            if _is_importance_family_mode(agg_mode):
                _submit_blocks_importance(
                    param=updated_param,
                    pt_spec=pt_spec,
                    layer_idx=mapping.layer_idx,
                    sel_per_dim=sel_per_dim,
                    weight=weight,
                    pool_type_name=mapping.pool_type,
                    imp_buf=self._importance_agg_buf,
                )
                importance_contributed = True
            elif (agg_mode == "sync"
                  and self._full_params_built
                  and mapping.pool_type in self._full_params):
                # Full-param fast path: channel-level scatter-add
                self._ensure_full_agg(mapping.pool_type)
                _full_submit(
                    param=updated_param,
                    full_agg_acc=self._full_agg_acc[mapping.pool_type],
                    full_agg_wt=self._full_agg_wt[mapping.pool_type],
                    pt_spec=pt_spec,
                    layer_idx=mapping.layer_idx,
                    sel_per_dim=sel_per_dim,
                    weight=weight,
                )
            elif (agg_mode == "sync"
                  and self._tensor_pools_built
                  and mapping.pool_type in self._tensor_pools):
                # Tensor fast path: vectorized submit (sync mode only)
                self._ensure_agg_tensor(mapping.pool_type)
                _tensor_submit(
                    param=updated_param,
                    agg_acc=self._agg_acc[mapping.pool_type],
                    agg_wt=self._agg_wt[mapping.pool_type],
                    agg_cnt=self._agg_cnt[mapping.pool_type],
                    agg_first_round=self._agg_first_round[mapping.pool_type],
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
                    agg_buf=self._agg_buf,
                    current_round=current_round,
                )

        if _is_importance_family_mode(agg_mode) and importance_contributed:
            self._importance_total_weight += float(weight)

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------
    def aggregate(
        self,
        mode: str = "sync",
        min_updates: int = 1,
        max_staleness: int = 0,
        current_round: int = 0,
        importance_tau: float = 1.0,
        importance_alpha: float = 1.0,
        importance_beta: float = 1.0,
        importance_eps: float = 1e-12,
        importance_k0: float = 0.25,
    ) -> None:
        """Block-level weighted averaging.

        Parameters
        ----------
        mode : str
            ``'sync'`` (default): aggregate every block that received at
            least one update this round, then clear the buffer.  Blocks
            not touched keep their old value.  This is the standard
            FedAvg-style approach.

            ``'async'``: only aggregate blocks whose contributor count
            reaches *min_updates*.  Blocks below the threshold stay in
            the accumulation buffer and carry over to the next round.
            A safety valve *max_staleness* forces aggregation for blocks
            that have been waiting too many rounds (0 = disabled).

            ``'importance_sync'``: magnitude-only importance-aware aggregation.

            ``'importance_pr_sync'``: projection-residual importance-aware
            aggregation. The server rewards projection onto the block-level
            FedAvg reference direction and penalizes orthogonal residuals.

            ``'importance_ccpr_sync'``: projection-residual aggregation with
            block-level coverage confidence. Low coverage shrinks the
            importance score toward plain FedAvg.
        min_updates : int
            Minimum number of client contributions before a block is
            aggregated.  Only effective when ``mode='async'``.
        max_staleness : int
            If a block has been in the buffer for more than this many
            rounds it is force-aggregated regardless of *min_updates*.
            0 means no limit (disabled).  Only effective when
            ``mode='async'``.
        current_round : int
            The current training round number (used by async staleness).
        importance_tau : float
            Temperature for importance-family softmax re-weighting.
        importance_alpha : float
            Projection reward coefficient for ``importance_pr_sync`` and
            ``importance_ccpr_sync``.
        importance_beta : float
            Residual penalty coefficient for ``importance_pr_sync`` and
            ``importance_ccpr_sync``.
        importance_eps : float
            Numerical stability constant for reference normalization.
        importance_k0 : float
            Coverage-confidence saturation constant for
            ``importance_ccpr_sync``.
        """
        if mode == "sync":
            # --- Synchronous: aggregate everything, clear buffer ----------
            if self._full_params_built and self._full_agg_acc:
                # Full-param fast path: channel-level masked division
                self._full_aggregate_sync()
                # Sync back to tensor pools so dict views stay consistent
                self._sync_full_to_tensor_pools()
                return
            if self._tensor_pools_built and self._agg_acc:
                # Tensor fast path: vectorized aggregate
                for pt_name in list(self._agg_acc.keys()):
                    if pt_name not in self._tensor_pools:
                        continue
                    wt = self._agg_wt[pt_name]
                    mask = wt > 0
                    if not mask.any():
                        continue
                    pool_t = self._tensor_pools[pt_name]
                    acc_t = self._agg_acc[pt_name]
                    pt_spec = self.schema.pool_types[pt_name]
                    ndim_block = len(pt_spec.dims)
                    # Expand weight to match block dims
                    wt_exp = wt
                    for _ in range(ndim_block):
                        wt_exp = wt_exp.unsqueeze(-1)
                    wt_exp = wt_exp.expand_as(acc_t)
                    # Masked division and update
                    mask_exp = mask
                    for _ in range(ndim_block):
                        mask_exp = mask_exp.unsqueeze(-1)
                    mask_exp = mask_exp.expand_as(pool_t)
                    update = acc_t / wt_exp.clamp(min=1e-12)
                    pool_t[mask_exp] = update[mask_exp].to(pool_t.dtype)
                self._clear_agg_tensors()
            else:
                # Legacy dict path
                for pt_name, blocks in self._agg_buf.items():
                    if pt_name not in self.pools:
                        continue
                    pool = self.pools[pt_name]
                    for bk, (acc, wt, _n_cont, _first_rnd) in blocks.items():
                        if bk in pool and wt > 0:
                            pool[bk] = (acc / wt).to(pool[bk].dtype)
                self._agg_buf.clear()

        elif mode == "async":
            # --- Asynchronous: deferred aggregation -----------------------
            # Collect keys that meet the aggregation criteria
            to_delete: List[Tuple[str, BlockKey]] = []
            for pt_name, blocks in self._agg_buf.items():
                if pt_name not in self.pools:
                    continue
                pool = self.pools[pt_name]
                for bk, (acc, wt, n_cont, first_rnd) in blocks.items():
                    if bk not in pool or wt <= 0:
                        continue
                    stale = (current_round - first_rnd) if max_staleness > 0 else 0
                    if n_cont >= min_updates or (
                        max_staleness > 0 and stale >= max_staleness
                    ):
                        pool[bk] = (acc / wt).to(pool[bk].dtype)
                        to_delete.append((pt_name, bk))
            # Remove aggregated entries; keep the rest for next round
            for pt_name, bk in to_delete:
                del self._agg_buf[pt_name][bk]
            # Clean up empty pool-type dicts
            self._agg_buf = {pt: blks for pt, blks in self._agg_buf.items() if blks}

        elif _is_importance_family_mode(mode):
            if not math.isfinite(importance_tau) or importance_tau <= 0:
                raise ValueError("importance_tau must be a finite positive number")
            if not math.isfinite(importance_alpha) or importance_alpha < 0:
                raise ValueError("importance_alpha must be a finite non-negative number")
            if not math.isfinite(importance_beta) or importance_beta < 0:
                raise ValueError("importance_beta must be a finite non-negative number")
            if not math.isfinite(importance_eps) or importance_eps <= 0:
                raise ValueError("importance_eps must be a finite positive number")
            if mode == "importance_ccpr_sync" and (
                not math.isfinite(importance_k0) or importance_k0 <= 0
            ):
                raise ValueError("importance_k0 must be a finite positive number")

            tau = max(importance_tau, 1e-12)
            eps = max(importance_eps, 1e-12)

            for pt_name, blocks in self._importance_agg_buf.items():
                if pt_name not in self.pools:
                    continue
                pool = self.pools[pt_name]
                for bk, contributions in blocks.items():
                    if bk not in pool or not contributions:
                        continue

                    old_block = pool[bk].float()
                    deltas: List[torch.Tensor] = []
                    weights_raw: List[float] = []
                    for updated_block, sample_weight in contributions:
                        delta = updated_block.float() - old_block
                        deltas.append(delta)
                        weights_raw.append(sample_weight)

                    total_weight = sum(weights_raw)
                    if total_weight <= 0:
                        continue
                    p_tilde = [w / total_weight for w in weights_raw]

                    if mode == "importance_sync":
                        scores = [d.norm().item() for d in deltas]
                    else:
                        ref_delta = torch.zeros_like(old_block)
                        for p, d in zip(p_tilde, deltas):
                            ref_delta.add_(d, alpha=p)
                        ref_norm = ref_delta.norm().item()
                        if ref_norm <= eps:
                            w_final = p_tilde
                            agg_delta = torch.zeros_like(old_block)
                            for w, d in zip(w_final, deltas):
                                agg_delta.add_(d, alpha=w)
                            pool[bk] = (old_block + agg_delta).to(pool[bk].dtype)
                            continue

                        ref_dir = ref_delta / (ref_delta.norm() + eps)
                        scores = []
                        for delta in deltas:
                            proj = torch.sum(delta * ref_dir).item()
                            residual = (delta - proj * ref_dir).norm().item()
                            scores.append(importance_alpha * proj - importance_beta * residual)

                        if mode == "importance_ccpr_sync":
                            round_total_weight = max(self._importance_total_weight, total_weight)
                            gamma = min(max(total_weight / round_total_weight, 0.0), 1.0)
                            rho = gamma / (gamma + max(importance_k0, 1e-12))
                            scores = [rho * score for score in scores]

                    w_final = _importance_softmax_weights(p_tilde, scores, tau)

                    agg_delta = torch.zeros_like(old_block)
                    for w, d in zip(w_final, deltas):
                        agg_delta.add_(d, alpha=w)

                    pool[bk] = (old_block + agg_delta).to(pool[bk].dtype)

            self._importance_agg_buf.clear()
            self._importance_total_weight = 0.0
            self._agg_buf.clear()

        else:
            raise ValueError(
                f"Unknown agg mode {mode!r}; use 'sync', 'async', 'importance_sync', 'importance_pr_sync', or 'importance_ccpr_sync'"
            )

    # ------------------------------------------------------------------
    # Device / state_dict
    # ------------------------------------------------------------------
    def to(self, device: Union[str, torch.device]) -> "BlockPool":
        """Move all pool tensors to a device (in place)."""
        if self._full_params_built:
            for pt_name in list(self._full_params.keys()):
                self._full_params[pt_name] = self._full_params[pt_name].to(device)
        if self._tensor_pools_built:
            for pt_name in list(self._tensor_pools.keys()):
                self._tensor_pools[pt_name] = self._tensor_pools[pt_name].to(device)
        else:
            for pt_name in self._dict_pools:
                for bk in self._dict_pools[pt_name]:
                    self._dict_pools[pt_name][bk] = self._dict_pools[pt_name][bk].to(device)
        return self

    def state_dict(self) -> Dict[str, Any]:
        """Serialize pool to a plain dict (for checkpointing).

        Supports three formats (saves all available for maximum compatibility):
        - ``"full_params"``: Phase 3 format with full parameter tensors
        - ``"tensor_pools"``: Phase 1/2 format with contiguous grid tensors
        - ``"pools"``: legacy format with dict-of-dicts
        """
        result: Dict[str, Any] = {"n_layers": self.schema.n_layers}
        if self._full_params_built:
            result["full_params"] = {
                pt_name: tensor.cpu()
                for pt_name, tensor in self._full_params.items()
            }
        if self._tensor_pools_built:
            # Save tensor format (compact, fast)
            result["tensor_pools"] = {
                pt_name: tensor.cpu() for pt_name, tensor in self._tensor_pools.items()
            }
            # Also save legacy format for backward compat
            result["pools"] = {
                pt: {str(bk): t for bk, t in blocks.items()}
                for pt, blocks in self.pools.items()
            }
        else:
            result["pools"] = {
                pt: {str(bk): t for bk, t in blocks.items()}
                for pt, blocks in self._dict_pools.items()
            }
        return result

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        """Load pool from serialized dict.

        Detects format automatically:
        - ``"full_params"`` key → load Phase 3 full param tensors directly
        - ``"tensor_pools"`` key → load contiguous grid tensors directly
        - ``"pools"`` key only → parse dict-of-dicts, then build tensor pools
        """
        if "full_params" in sd:
            # Phase 3 full-param format: load directly
            self._full_params = {}
            for pt_name, tensor in sd["full_params"].items():
                self._full_params[pt_name] = tensor.clone()
            self._full_params_built = True
        if "tensor_pools" in sd:
            # Phase 1/2 tensor format: load directly
            self._tensor_pools = {}
            for pt_name, tensor in sd["tensor_pools"].items():
                self._tensor_pools[pt_name] = tensor.clone()
            self._tensor_pools_built = True
            self._dict_pools.clear()
            # Build full params from tensor pools if not loaded from checkpoint
            if not self._full_params_built:
                self._build_full_params()
        elif "pools" in sd:
            # Legacy dict format
            self._dict_pools = {}
            for pt, blocks in sd["pools"].items():
                if pt not in self._dict_pools:
                    self._dict_pools[pt] = {}
                for bk_str, t in blocks.items():
                    try:
                        bk = ast.literal_eval(bk_str)
                    except (SyntaxError, ValueError) as exc:
                        raise ValueError(f"Invalid block key literal: {bk_str!r}") from exc
                    if not isinstance(bk, tuple) or not all(
                        isinstance(idx, int) for idx in bk
                    ):
                        raise ValueError(f"Invalid block key: {bk_str!r}")
                    self._dict_pools[pt][bk] = t
            self._build_tensor_pools()
            # Build full params from tensor pools
            self._build_full_params()

    def total_params(self) -> int:
        """Total number of scalar parameters stored in the pool."""
        if self._tensor_pools_built:
            return sum(t.numel() for t in self._tensor_pools.values())
        return sum(t.numel() for blocks in self._dict_pools.values() for t in blocks.values())

    def summary(self) -> str:
        """Return a human-readable summary of pool structure."""
        lines = []
        lines.append(
            f"BlockPool  (layers={self.schema.n_layers}, "
            f"pool_types={len(self.schema.pool_types)}, "
            f"total_params={self.total_params():,})"
        )
        lines.append("-" * 72)
        lines.append(
            f"{'Pool Type':<30s} {'#Blocks':>8s} {'Block Shape':>20s} {'Params':>10s}"
        )
        lines.append("-" * 72)

        total = 0
        for pt_name in sorted(self.schema.pool_types.keys()):
            pt_spec = self.schema.pool_types[pt_name]

            if self._tensor_pools_built and pt_name in self._tensor_pools:
                tensor = self._tensor_pools[pt_name]
                ndim_grid = _grid_ndim(pt_spec)
                grid_shape = tensor.shape[:ndim_grid]
                n_blocks = 1
                for s in grid_shape:
                    n_blocks *= s
                shape_str = "x".join(str(s) for s in pt_spec.block_shape)
                params = tensor.numel()
            else:
                blocks = self.pools.get(pt_name, {})
                n_blocks = len(blocks)
                if n_blocks > 0:
                    sample = next(iter(blocks.values()))
                    shape_str = "x".join(str(s) for s in sample.shape)
                    params = sum(t.numel() for t in blocks.values())
                else:
                    shape_str = "x".join(str(s) for s in pt_spec.block_shape)
                    params = 0

            dim_roles = [d.role.value[0].upper() for d in pt_spec.dims]
            role_str = ",".join(dim_roles)

            lines.append(
                f"{pt_name:<30s} {n_blocks:>8d} {shape_str:>14s} [{role_str}] "
                f"{params:>10,d}"
            )
            total += params

        lines.append("-" * 72)
        lines.append(f"{'TOTAL':<30s} {'':<8s} {'':>20s} {total:>10,d}")
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print pool structure summary to stdout."""
        print(self.summary())


# ═══════════════════════════════════════════════════════════════════════════
# Tensor-backed vectorized operations (Phase 2)
# ═══════════════════════════════════════════════════════════════════════════


def _tensor_assemble(
    tensor_pool: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
) -> torch.Tensor:
    """Vectorized assembly from contiguous tensor pool.

    Uses ``torch.index_select`` along each grid dim instead of
    itertools.product + dict lookups.

    Parameters
    ----------
    tensor_pool : Tensor
        Shape: (n_layers?, n_blocks_0, ..., block_size_0, ...)
    pt_spec : PoolTypeSpec
    layer_idx : int or None
    sel_per_dim : list of list of int
        Block indices to select along each dim.

    Returns
    -------
    Tensor
        Assembled sub-tensor with shape (n_sel_0*bs_0, n_sel_1*bs_1, ...).
    """
    ndim = len(pt_spec.dims)
    block_shape = pt_spec.block_shape
    n_sel = [len(s) for s in sel_per_dim]
    is_layered = pt_spec.is_layered and layer_idx is not None

    # Slice out the layer if layered
    if is_layered:
        t = tensor_pool[layer_idx]  # shape: (n_blocks_0, ..., bs_0, ...)
    else:
        t = tensor_pool

    if ndim == 0:
        return t.clone()

    # Fast path: single block
    total_blocks = 1
    for n in n_sel:
        total_blocks *= n
    if total_blocks == 1:
        indices = tuple(s[0] for s in sel_per_dim)
        return t[indices].clone()

    # Sequential index_select along each grid dim
    for d in range(ndim):
        idx = torch.tensor(sel_per_dim[d], dtype=torch.long, device=t.device)
        t = torch.index_select(t, d, idx)

    # t shape is now: (n_sel_0, n_sel_1, ..., bs_0, bs_1, ...)
    # Permute to interleave: (n_sel_0, bs_0, n_sel_1, bs_1, ...)
    # Then reshape to: (n_sel_0*bs_0, n_sel_1*bs_1, ...)
    perm = []
    final_shape = []
    for i in range(ndim):
        perm.append(i)           # sel_i
        perm.append(ndim + i)    # blk_i
        final_shape.append(n_sel[i] * block_shape[i])

    return t.permute(*perm).contiguous().reshape(*final_shape)


def _tensor_submit(
    param: torch.Tensor,
    agg_acc: torch.Tensor,
    agg_wt: torch.Tensor,
    agg_cnt: torch.Tensor,
    agg_first_round: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    current_round: int = 0,
) -> None:
    """Vectorized submit: decompose param into blocks and accumulate.

    Instead of itertools.product + per-block clone, this:
    1. Reshapes param into a block grid using reshape+permute
    2. Uses advanced indexing to scatter-add into the accumulator

    No clone needed — the reshape+permute creates views and ``+=``
    accumulates directly.
    """
    ndim = len(pt_spec.dims)
    block_shape = pt_spec.block_shape
    n_sel = [len(s) for s in sel_per_dim]
    is_layered = pt_spec.is_layered and layer_idx is not None

    # Check if reshape is valid: param must have exactly n_sel[i]*bs[i] along each dim
    reshape_ok = param.dim() == ndim
    if reshape_ok:
        for i in range(ndim):
            if param.shape[i] != n_sel[i] * block_shape[i]:
                reshape_ok = False
                break

    if not reshape_ok:
        # Fallback: offset-based slicing into tensor accumulators
        _tensor_submit_offset_fallback(
            param, agg_acc, agg_wt, agg_cnt, agg_first_round,
            pt_spec, layer_idx, sel_per_dim, weight, current_round,
        )
        return

    # Reshape param: (n_sel_0, bs_0, n_sel_1, bs_1, ...)
    interleaved = []
    for i in range(ndim):
        interleaved.extend([n_sel[i], block_shape[i]])

    # Permute from interleaved to grouped:
    # (n_sel_0, bs_0, n_sel_1, bs_1, ...) -> (n_sel_0, n_sel_1, ..., bs_0, bs_1, ...)
    perm = list(range(0, 2 * ndim, 2)) + list(range(1, 2 * ndim, 2))
    grid = param.reshape(*interleaved).permute(*perm).contiguous().float()
    # grid shape: (n_sel_0, n_sel_1, ..., bs_0, bs_1, ...)

    weighted_grid = grid * weight

    # Build index tensors for scatter
    idx_tensors = [torch.tensor(sel, dtype=torch.long, device=agg_acc.device)
                   for sel in sel_per_dim]

    if ndim == 1:
        # 1D case: simple indexing
        sel_idx = idx_tensors[0]
        if is_layered:
            agg_acc[layer_idx].index_add_(0, sel_idx, weighted_grid)
            agg_wt[layer_idx].index_add_(0, sel_idx, torch.full((n_sel[0],), weight,
                                          device=agg_wt.device))
            agg_cnt[layer_idx].index_add_(0, sel_idx, torch.ones(n_sel[0],
                                           dtype=torch.int32, device=agg_cnt.device))
            # Update first_round for unset entries
            fr = agg_first_round[layer_idx]
            mask = fr[sel_idx] < 0
            if mask.any():
                fr[sel_idx[mask]] = current_round
        else:
            agg_acc.index_add_(0, sel_idx, weighted_grid)
            agg_wt.index_add_(0, sel_idx, torch.full((n_sel[0],), weight,
                               device=agg_wt.device))
            agg_cnt.index_add_(0, sel_idx, torch.ones(n_sel[0], dtype=torch.int32,
                                device=agg_cnt.device))
            fr = agg_first_round
            mask = fr[sel_idx] < 0
            if mask.any():
                fr[sel_idx[mask]] = current_round
    else:
        # Multi-dim case: true batch scatter-add using advanced indexing
        mesh = torch.meshgrid(*idx_tensors, indexing='ij')

        if is_layered:
            # Build advanced index tuple: (layer_idx, mesh[0], mesh[1], ...)
            # mesh[i] has shape (n_sel_0, n_sel_1, ...) — broadcast-compatible
            acc_slice = agg_acc[layer_idx]   # (*n_blocks_per_dim, *block_shape)
            wt_slice = agg_wt[layer_idx]     # (*n_blocks_per_dim)
            cnt_slice = agg_cnt[layer_idx]
            fr_slice = agg_first_round[layer_idx]

            # Advanced index for grid dims: mesh tuple indexes the first ndim dims
            idx = tuple(mesh)
            # weighted_grid shape: (n_sel_0, ..., *block_shape)
            # acc_slice[idx] shape: (n_sel_0, ..., *block_shape) — gathered view
            # We need scatter-add, not just indexing. Use a loop over flattened positions
            # but with pre-computed flat indices for speed.
            # Actually, for the acc tensor we can use put_ or index_put_:
            acc_slice[idx] += weighted_grid
            wt_slice[idx] += weight
            cnt_slice[idx] += 1
            unset = fr_slice[idx] < 0
            if unset.any():
                fr_slice[idx] = torch.where(unset, torch.tensor(current_round, dtype=fr_slice.dtype, device=fr_slice.device), fr_slice[idx])
        else:
            idx = tuple(mesh)
            agg_acc[idx] += weighted_grid
            agg_wt[idx] += weight
            agg_cnt[idx] += 1
            unset = agg_first_round[idx] < 0
            if unset.any():
                agg_first_round[idx] = torch.where(unset, torch.tensor(current_round, dtype=agg_first_round.dtype, device=agg_first_round.device), agg_first_round[idx])


def _tensor_submit_offset_fallback(
    param: torch.Tensor,
    agg_acc: torch.Tensor,
    agg_wt: torch.Tensor,
    agg_cnt: torch.Tensor,
    agg_first_round: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    current_round: int = 0,
) -> None:
    """Offset-based fallback for tensor submit when reshape is not valid."""
    ndim = len(pt_spec.dims)
    n_sel = [len(s) for s in sel_per_dim]
    is_layered = pt_spec.is_layered and layer_idx is not None

    dim_block_sizes = []
    for i in range(ndim):
        dspec = pt_spec.dims[i]
        dim_block_sizes.append(
            dspec.block_size if dspec.block_size is not None else dspec.full_size
        )

    for grid_indices in itertools.product(*[range(n) for n in n_sel]):
        pool_idx = tuple(sel_per_dim[d][grid_indices[d]] for d in range(ndim))

        slices = tuple(
            slice(grid_indices[d] * dim_block_sizes[d],
                  grid_indices[d] * dim_block_sizes[d] + dim_block_sizes[d])
            for d in range(ndim)
        )
        block_data = param[slices].float()
        weighted = block_data * weight

        if is_layered:
            full_idx = (layer_idx, *pool_idx)
            grid_idx = (layer_idx, *pool_idx)
        else:
            full_idx = pool_idx
            grid_idx = pool_idx

        agg_acc[full_idx] += weighted
        agg_wt[grid_idx] += weight
        agg_cnt[grid_idx] += 1
        if agg_first_round[grid_idx] < 0:
            agg_first_round[grid_idx] = current_round


# ═══════════════════════════════════════════════════════════════════════════
# Full-param operations (Phase 3 — no block decomposition)
# ═══════════════════════════════════════════════════════════════════════════


def _full_assemble(
    full_tensor: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
) -> torch.Tensor:
    """Assemble a sub-model parameter by channel-level slicing on the full tensor.

    Instead of fetching individual blocks and concatenating, this does
    one ``index_select`` per dimension on the full parameter tensor.

    Parameters
    ----------
    full_tensor : Tensor
        Full parameter: (n_layers, full_dim0, full_dim1, ...) for layered,
        (full_dim0, ...) for non-layered.
    pt_spec : PoolTypeSpec
    layer_idx : int or None
    sel_per_dim : list of list of int
        Block indices to select along each dim.

    Returns
    -------
    Tensor
        Sub-tensor with shape (n_sel_0 * bs_0, n_sel_1 * bs_1, ...).
    """
    ndim = len(pt_spec.dims)

    if pt_spec.is_layered and layer_idx is not None:
        t = full_tensor[layer_idx]  # (full_dim0, full_dim1, ...)
    else:
        t = full_tensor

    if ndim == 0:
        return t.clone()

    # Convert block indices to channel indices and index_select per dim
    for dim_i in range(ndim):
        block_indices = sel_per_dim[dim_i]
        dspec = pt_spec.dims[dim_i]
        bs = dspec.block_size if dspec.block_size is not None else dspec.full_size
        n_blocks = dspec.n_blocks

        if len(block_indices) == n_blocks:
            # Selecting all blocks along this dim — no indexing needed
            continue

        # Convert block indices to channel indices
        channels = []
        for bidx in block_indices:
            start = bidx * bs
            channels.extend(range(start, start + bs))

        idx = torch.tensor(channels, dtype=torch.long, device=t.device)
        t = torch.index_select(t, dim_i, idx)

    return t.contiguous()


def _full_submit(
    param: torch.Tensor,
    full_agg_acc: torch.Tensor,
    full_agg_wt: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
) -> None:
    """Submit updated parameter back to pool via scatter-add on full tensors.

    Writes the sub-model parameter (already trained) back into the full-sized
    accumulator at the correct channel positions.

    Parameters
    ----------
    param : Tensor
        Sub-model parameter, shape (n_sel_0 * bs_0, n_sel_1 * bs_1, ...).
    full_agg_acc : Tensor
        Full-sized accumulator (same shape as full param tensor), float32.
    full_agg_wt : Tensor
        Full-sized weight tensor (FIXED dims have size 1 for broadcasting).
    pt_spec : PoolTypeSpec
    layer_idx : int or None
    sel_per_dim : list of list of int
    weight : float
    """
    ndim = len(pt_spec.dims)
    is_layered = pt_spec.is_layered and layer_idx is not None

    if is_layered:
        acc = full_agg_acc[layer_idx]
        wt = full_agg_wt[layer_idx]
    else:
        acc = full_agg_acc
        wt = full_agg_wt

    if ndim == 0:
        acc += param.float() * weight
        wt += weight
        return

    # Build channel index lists per dim, tracking which need indexing
    channel_lists: List[Optional[torch.Tensor]] = []
    all_selected = True
    for dim_i in range(ndim):
        dspec = pt_spec.dims[dim_i]
        bs = dspec.block_size if dspec.block_size is not None else dspec.full_size
        n_blocks = dspec.n_blocks
        block_indices = sel_per_dim[dim_i]

        if len(block_indices) == n_blocks:
            channel_lists.append(None)
        else:
            all_selected = False
            channels = []
            for bidx in block_indices:
                start = bidx * bs
                channels.extend(range(start, start + bs))
            channel_lists.append(
                torch.tensor(channels, dtype=torch.long, device=acc.device)
            )

    if all_selected:
        acc += param.float() * weight
        wt += weight
        return

    # Optimized path: use sequential index_select to extract the sub-view
    # from the accumulator, add the param, then write back.
    # This avoids creating large meshgrid tensors.

    # Identify hidden (indexed) dims and fixed (non-indexed) dims
    hidden_dims = [i for i in range(ndim) if channel_lists[i] is not None]
    fixed_dims = [i for i in range(ndim) if channel_lists[i] is None]

    if len(hidden_dims) == 1:
        # 1D indexing — use index_put_ with add for scatter-add
        d = hidden_dims[0]
        ch = channel_lists[d]
        assert ch is not None
        # Build a slice-based index for the accumulator
        # For 1D params (e.g., bias): acc[channels] += param * weight
        # For multi-dim (e.g., 2D conv with one hidden dim): need to index dim d
        if ndim == 1:
            acc.index_add_(0, ch, param.float() * weight)
            wt.index_add_(0, ch.clamp(max=wt.shape[0] - 1), torch.full(
                (len(ch),), weight, dtype=wt.dtype, device=wt.device
            ).unsqueeze(-1) if wt.dim() > 1 else torch.full(
                (len(ch),), weight, dtype=wt.dtype, device=wt.device
            ))
        else:
            # Use advanced indexing: build index tuple
            idx = [slice(None)] * ndim
            wt_idx = [slice(None)] * wt.dim()
            idx[d] = ch
            # For wt: FIXED dims have size 1, so just index the hidden dim
            wt_idx[d] = ch
            acc[tuple(idx)] += param.float() * weight
            wt[tuple(wt_idx)] += weight
        return

    if len(hidden_dims) == 2:
        # 2D indexing — common case for conv weights (out_ch, in_ch, kH, kW)
        d0, d1 = hidden_dims
        ch0 = channel_lists[d0]
        ch1 = channel_lists[d1]
        assert ch0 is not None and ch1 is not None
        mesh0, mesh1 = torch.meshgrid(ch0, ch1, indexing="ij")
        idx = [slice(None)] * ndim
        idx[d0] = mesh0
        idx[d1] = mesh1
        acc[tuple(idx)] += param.float() * weight
        # For weight: FIXED dims have size 1
        wt_idx = [slice(None)] * wt.dim()
        wt_idx[d0] = mesh0
        wt_idx[d1] = mesh1
        wt[tuple(wt_idx)] += weight
        return

    # General fallback: meshgrid across all dims
    acc_idx_parts = []
    wt_idx_parts = []
    for dim_i in range(ndim):
        dspec = pt_spec.dims[dim_i]
        if channel_lists[dim_i] is not None:
            acc_idx_parts.append(channel_lists[dim_i])
            if dspec.role == ParamDim.FIXED:
                wt_idx_parts.append(
                    torch.tensor([0], dtype=torch.long, device=wt.device)
                )
            else:
                wt_idx_parts.append(channel_lists[dim_i])
        else:
            acc_idx_parts.append(
                torch.arange(acc.shape[dim_i], device=acc.device)
            )
            wt_idx_parts.append(
                torch.arange(wt.shape[dim_i], device=wt.device)
            )

    acc_mesh = torch.meshgrid(*acc_idx_parts, indexing="ij")
    wt_mesh = torch.meshgrid(*wt_idx_parts, indexing="ij")
    acc[tuple(acc_mesh)] += param.float() * weight
    wt[tuple(wt_mesh)] += weight


# ═══════════════════════════════════════════════════════════════════════════
# Internal helpers (legacy dict-based)
# ═══════════════════════════════════════════════════════════════════════════


def _decompose_param(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    out: Dict[BlockKey, torch.Tensor],
) -> None:
    """Decompose a parameter tensor into blocks and store in ``out``."""
    ndim = param.dim()
    assert ndim == len(pt_spec.dims), (
        f"Param has {ndim} dims but pool type {pt_spec.name!r} "
        f"expects {len(pt_spec.dims)}"
    )

    # Compute ranges for each dimension
    dim_ranges: List[List[Tuple[int, int, int]]] = []  # [(start, end, block_idx), ...]
    for d, dspec in enumerate(pt_spec.dims):
        if dspec.block_size is None or dspec.block_size >= dspec.full_size:
            # Not blocked — whole dimension is one block
            dim_ranges.append([(0, param.shape[d], 0)])
        else:
            bs = dspec.block_size
            n = dspec.n_blocks
            ranges = []
            for i in range(n):
                s = i * bs
                e = min(s + bs, param.shape[d])
                ranges.append((s, e, i))
            dim_ranges.append(ranges)

    # Enumerate all block combinations
    _enum_decompose(param, dim_ranges, 0, [], [], layer_idx, out, pt_spec)


def _enum_decompose(
    param: torch.Tensor,
    dim_ranges: List[List[Tuple[int, int, int]]],
    dim: int,
    slices: list,
    idx_parts: list,
    layer_idx: Optional[int],
    out: Dict[BlockKey, torch.Tensor],
    pt_spec: PoolTypeSpec,
) -> None:
    """Recursively enumerate block combinations and store."""
    if dim == param.dim():
        # Build block key
        if pt_spec.is_layered and layer_idx is not None:
            key: BlockKey = (layer_idx, *idx_parts)
        else:
            key = tuple(idx_parts) if idx_parts else ()
        out[key] = param[tuple(slices)].clone()
        return

    for s, e, idx in dim_ranges[dim]:
        _enum_decompose(
            param,
            dim_ranges,
            dim + 1,
            slices + [slice(s, e)],
            idx_parts + [idx],
            layer_idx,
            out,
            pt_spec,
        )


def _client_blocks_per_dim(
    pt_spec: PoolTypeSpec,
    spec: ClientSpec,
) -> List[int]:
    """How many blocks does the client need along each dimension?"""
    result = []
    for dspec in pt_spec.dims:
        if dspec.role == ParamDim.HIDDEN:
            result.append(spec.n_h * dspec.scale)
        elif dspec.role == ParamDim.INTERMEDIATE:
            result.append(spec.n_i * dspec.scale)
        elif dspec.role == ParamDim.FIXED:
            # Not blocked — always 1
            result.append(1)
        else:
            result.append(1)
    return result


def _assemble_blocks(
    pool: Dict[BlockKey, torch.Tensor],
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
) -> torch.Tensor:
    """Gather selected blocks and concatenate into a full tensor.

    For a 2D param with sel_per_dim = [[0,1], [0,1]]:
    Gathers blocks (layer, 0, 0), (layer, 0, 1), (layer, 1, 0), (layer, 1, 1)
    and concatenates row-wise then col-wise.

    Uses flat gather + stack + permute + reshape instead of recursive
    concatenation to avoid O(N^2) Python call overhead for small G values.
    """
    ndim = len(pt_spec.dims)

    if ndim == 0:
        # Scalar — shouldn't happen, but handle gracefully
        key = (layer_idx,) if pt_spec.is_layered and layer_idx is not None else ()
        return pool[key].clone()

    return _flat_assemble(pool, pt_spec, layer_idx, sel_per_dim)


def _flat_assemble(
    pool: Dict[BlockKey, torch.Tensor],
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
) -> torch.Tensor:
    """Assemble sub-tensor from pool blocks without recursion.

    Strategy: fetch all blocks in row-major order of the sel_per_dim
    product, stack into a grid, then permute + reshape to interleave
    selection dims with block dims.

    For sel_per_dim=[[0,1],[0,1]], block_shape=(G,G,3,3):
      - Fetch 4 blocks, stack → (4, G, G, 3, 3)
      - Reshape → (2, 2, G, G, 3, 3)
      - Permute → (2, G, 2, G, 3, 3)     [interleave sel_i, blk_i]
      - Reshape → (2*G, 2*G, 3, 3)
    """
    ndim = len(pt_spec.dims)
    n_sel = [len(s) for s in sel_per_dim]
    block_shape = pt_spec.block_shape  # e.g. (G, G, 3, 3)
    is_layered = pt_spec.is_layered and layer_idx is not None

    # Fast path: single block (all dims have exactly 1 selection)
    total_blocks = 1
    for n in n_sel:
        total_blocks *= n
    if total_blocks == 1:
        indices = tuple(s[0] for s in sel_per_dim)
        key: BlockKey = (layer_idx, *indices) if is_layered else (indices if indices else ())
        return pool[key].clone()

    # Fetch all blocks in row-major order of itertools.product(*sel_per_dim)
    blocks = []
    for indices in itertools.product(*sel_per_dim):
        if is_layered:
            key = (layer_idx, *indices)
        else:
            key = tuple(indices) if indices else ()
        blocks.append(pool[key])

    # Stack → (total_blocks, *block_shape), then reshape → (*n_sel, *block_shape)
    stacked = torch.stack(blocks)  # (total_blocks, *block_shape)
    grid = stacked.reshape(*n_sel, *block_shape)  # (n0, n1, ..., bs0, bs1, ...)

    # Build permutation: interleave selection dims with block dims.
    # Grid layout:   [sel_0, sel_1, ..., sel_{k-1}, blk_0, blk_1, ..., blk_{k-1}]
    # Target layout: [sel_0, blk_0, sel_1, blk_1, ..., sel_{k-1}, blk_{k-1}]
    perm = []
    final_shape = []
    for i in range(ndim):
        perm.append(i)           # sel_i (grid dim i)
        perm.append(ndim + i)    # blk_i (grid dim ndim + i)
        final_shape.append(n_sel[i] * block_shape[i])

    result = grid.permute(*perm).contiguous().reshape(*final_shape)
    return result


def _recursive_concat_legacy(
    pool: Dict[BlockKey, torch.Tensor],
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    dim: int,
    idx_so_far: list,
) -> torch.Tensor:
    """Legacy recursive gather+concat (kept for verification)."""
    ndim = len(pt_spec.dims)

    if dim == ndim:
        if pt_spec.is_layered and layer_idx is not None:
            key: BlockKey = (layer_idx, *idx_so_far)
        else:
            key = tuple(idx_so_far) if idx_so_far else ()
        return pool[key].clone()

    parts = []
    for bidx in sel_per_dim[dim]:
        sub = _recursive_concat_legacy(
            pool, pt_spec, layer_idx, sel_per_dim, dim + 1, idx_so_far + [bidx],
        )
        parts.append(sub)

    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=dim)


def _submit_blocks(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    pool_type_name: str,
    agg_buf: Dict[str, Dict[BlockKey, Tuple[torch.Tensor, float, int, int]]],
    current_round: int = 0,
) -> None:
    """Decompose an updated param back into blocks and accumulate.

    Uses flat reshape + permute to split the param into a block grid,
    then iterates over block positions to accumulate into the agg buffer.
    """
    if pool_type_name not in agg_buf:
        agg_buf[pool_type_name] = {}

    _flat_submit(
        param, pt_spec, layer_idx, sel_per_dim,
        weight, pool_type_name, agg_buf, current_round,
    )


def _flat_submit(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    pool_type_name: str,
    agg_buf: Dict[str, Dict[BlockKey, Tuple[torch.Tensor, float, int, int]]],
    current_round: int = 0,
) -> None:
    """Decompose param into blocks and accumulate, without recursion.

    Strategy: reshape param into (n_sel_0, bs_0, n_sel_1, bs_1, ...),
    permute to group all sel dims first then all block dims, giving a
    grid of shape (*n_sel, *block_shape). Then iterate over block
    positions and accumulate.

    If the param shape does not match the expected n_sel * block_shape
    (can happen when sel_per_dim is re-computed with a different selector
    than the one used during assembly), falls back to offset-based slicing
    for backward compatibility.
    """
    ndim = len(pt_spec.dims)
    block_shape = pt_spec.block_shape
    n_sel = [len(s) for s in sel_per_dim]
    is_layered = pt_spec.is_layered and layer_idx is not None
    buf = agg_buf[pool_type_name]

    # Check if reshape is valid: param must have exactly n_sel[i]*bs[i] along each dim
    reshape_ok = param.dim() == ndim
    if reshape_ok:
        for i in range(ndim):
            if param.shape[i] != n_sel[i] * block_shape[i]:
                reshape_ok = False
                break

    if not reshape_ok:
        # Fallback: offset-based slicing (same logic as legacy recursive approach)
        _flat_submit_offset_fallback(
            param, pt_spec, layer_idx, sel_per_dim,
            weight, pool_type_name, agg_buf, current_round,
        )
        return

    # Reshape param: (n_sel_0, bs_0, n_sel_1, bs_1, ...)
    interleaved_shape = []
    for i in range(ndim):
        interleaved_shape.append(n_sel[i])
        interleaved_shape.append(block_shape[i])

    # Permute from interleaved to grouped:
    # (n_sel_0, bs_0, n_sel_1, bs_1, ...) → (n_sel_0, n_sel_1, ..., bs_0, bs_1, ...)
    # Even indices (0,2,4,...) are sel dims; odd indices (1,3,5,...) are block dims
    perm = list(range(0, 2 * ndim, 2)) + list(range(1, 2 * ndim, 2))

    grid = param.reshape(*interleaved_shape).permute(*perm).contiguous()
    # grid shape: (n_sel_0, n_sel_1, ..., bs_0, bs_1, ...)

    # Iterate over block positions and accumulate
    for grid_indices in itertools.product(*[range(n) for n in n_sel]):
        block_indices = tuple(sel_per_dim[d][grid_indices[d]] for d in range(ndim))
        if is_layered:
            key: BlockKey = (layer_idx, *block_indices)
        else:
            key = tuple(block_indices) if block_indices else ()

        block_data = grid[grid_indices].clone().float()
        weighted = block_data * weight

        if key in buf:
            acc, wt, n_cont, first_rnd = buf[key]
            buf[key] = (acc + weighted, wt + weight, n_cont + 1, first_rnd)
        else:
            buf[key] = (weighted, weight, 1, current_round)


def _flat_submit_offset_fallback(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    pool_type_name: str,
    agg_buf: Dict[str, Dict[BlockKey, Tuple[torch.Tensor, float, int, int]]],
    current_round: int = 0,
) -> None:
    """Offset-based block extraction fallback (no reshape, iterative slicing).

    Used when param shape does not match n_sel * block_shape, e.g. when
    sel_per_dim was re-computed with a different selector than the one
    used for assembly.
    """
    ndim = len(pt_spec.dims)
    block_shape = pt_spec.block_shape
    n_sel = [len(s) for s in sel_per_dim]
    is_layered = pt_spec.is_layered and layer_idx is not None
    buf = agg_buf[pool_type_name]

    # Precompute per-dim block sizes (for offset calculation)
    dim_block_sizes = []
    for i in range(ndim):
        dspec = pt_spec.dims[i]
        dim_block_sizes.append(
            dspec.block_size if dspec.block_size is not None else dspec.full_size
        )

    for grid_indices in itertools.product(*[range(n) for n in n_sel]):
        block_indices = tuple(sel_per_dim[d][grid_indices[d]] for d in range(ndim))
        if is_layered:
            key: BlockKey = (layer_idx, *block_indices)
        else:
            key = tuple(block_indices) if block_indices else ()

        slices = tuple(
            slice(grid_indices[d] * dim_block_sizes[d],
                  grid_indices[d] * dim_block_sizes[d] + dim_block_sizes[d])
            for d in range(ndim)
        )
        block_data = param[slices].clone().float()
        weighted = block_data * weight

        if key in buf:
            acc, wt, n_cont, first_rnd = buf[key]
            buf[key] = (acc + weighted, wt + weight, n_cont + 1, first_rnd)
        else:
            buf[key] = (weighted, weight, 1, current_round)


def _recursive_submit_legacy(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    dim: int,
    idx_so_far: list,
    offset_so_far: list,
    weight: float,
    pool_type_name: str,
    agg_buf: Dict[str, Dict[BlockKey, Tuple[torch.Tensor, float, int, int]]],
    current_round: int = 0,
) -> None:
    """Legacy recursive decompose+accumulate (kept for verification)."""
    ndim = len(pt_spec.dims)

    if dim == ndim:
        if pt_spec.is_layered and layer_idx is not None:
            key: BlockKey = (layer_idx, *idx_so_far)
        else:
            key = tuple(idx_so_far) if idx_so_far else ()

        slices = tuple(
            slice(off, off + sz) for off, sz in zip(offset_so_far, pt_spec.block_shape)
        )
        block_data = param[slices].clone().float()

        buf = agg_buf[pool_type_name]
        if key in buf:
            acc, wt, n_cont, first_rnd = buf[key]
            buf[key] = (acc + block_data * weight, wt + weight, n_cont + 1, first_rnd)
        else:
            buf[key] = (block_data * weight, weight, 1, current_round)
        return

    dspec = pt_spec.dims[dim]
    bs = dspec.block_size if dspec.block_size is not None else dspec.full_size
    offset = 0
    for bidx in sel_per_dim[dim]:
        _recursive_submit_legacy(
            param, pt_spec, layer_idx, sel_per_dim, dim + 1,
            idx_so_far + [bidx], offset_so_far + [offset],
            weight, pool_type_name, agg_buf, current_round,
        )
        offset += bs


# ------------------------------------------------------------------
# Importance-aware submit helpers (Eqs.17-22)
# ------------------------------------------------------------------
# These mirror _submit_blocks / _recursive_submit but store each
# client contribution separately (as a list element) so that
# aggregate(mode='importance_sync') can compute per-client deltas,
# magnitudes, and softmax re-weighting.
# ------------------------------------------------------------------


def _submit_blocks_importance(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    pool_type_name: str,
    imp_buf: Dict[str, Dict[BlockKey, List[Tuple[torch.Tensor, float]]]],
) -> None:
    """Decompose an updated param into blocks and append to importance buffer.

    Uses flat reshape + permute to split the param into a block grid,
    then iterates over block positions to append to the importance buffer.
    """
    if pool_type_name not in imp_buf:
        imp_buf[pool_type_name] = {}

    _flat_submit_importance(
        param, pt_spec, layer_idx, sel_per_dim,
        weight, pool_type_name, imp_buf,
    )


def _flat_submit_importance(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    pool_type_name: str,
    imp_buf: Dict[str, Dict[BlockKey, List[Tuple[torch.Tensor, float]]]],
) -> None:
    """Decompose param into blocks and append to importance buffer, without recursion.

    Falls back to offset-based slicing if param shape does not match
    the expected n_sel * block_shape.
    """
    ndim = len(pt_spec.dims)
    block_shape = pt_spec.block_shape
    n_sel = [len(s) for s in sel_per_dim]
    is_layered = pt_spec.is_layered and layer_idx is not None
    buf = imp_buf[pool_type_name]

    # Check if reshape is valid
    reshape_ok = param.dim() == ndim
    if reshape_ok:
        for i in range(ndim):
            if param.shape[i] != n_sel[i] * block_shape[i]:
                reshape_ok = False
                break

    if not reshape_ok:
        _flat_submit_importance_offset_fallback(
            param, pt_spec, layer_idx, sel_per_dim,
            weight, pool_type_name, imp_buf,
        )
        return

    # Reshape param: (n_sel_0, bs_0, n_sel_1, bs_1, ...)
    interleaved_shape = []
    for i in range(ndim):
        interleaved_shape.append(n_sel[i])
        interleaved_shape.append(block_shape[i])

    # Permute from interleaved to grouped:
    # (n_sel_0, bs_0, n_sel_1, bs_1, ...) → (n_sel_0, n_sel_1, ..., bs_0, bs_1, ...)
    perm = list(range(0, 2 * ndim, 2)) + list(range(1, 2 * ndim, 2))

    grid = param.reshape(*interleaved_shape).permute(*perm).contiguous()

    for grid_indices in itertools.product(*[range(n) for n in n_sel]):
        block_indices = tuple(sel_per_dim[d][grid_indices[d]] for d in range(ndim))
        if is_layered:
            key: BlockKey = (layer_idx, *block_indices)
        else:
            key = tuple(block_indices) if block_indices else ()

        block_data = grid[grid_indices].clone().float()

        if key not in buf:
            buf[key] = []
        buf[key].append((block_data, weight))


def _flat_submit_importance_offset_fallback(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    weight: float,
    pool_type_name: str,
    imp_buf: Dict[str, Dict[BlockKey, List[Tuple[torch.Tensor, float]]]],
) -> None:
    """Offset-based importance block extraction fallback."""
    ndim = len(pt_spec.dims)
    n_sel = [len(s) for s in sel_per_dim]
    is_layered = pt_spec.is_layered and layer_idx is not None
    buf = imp_buf[pool_type_name]

    dim_block_sizes = []
    for i in range(ndim):
        dspec = pt_spec.dims[i]
        dim_block_sizes.append(
            dspec.block_size if dspec.block_size is not None else dspec.full_size
        )

    for grid_indices in itertools.product(*[range(n) for n in n_sel]):
        block_indices = tuple(sel_per_dim[d][grid_indices[d]] for d in range(ndim))
        if is_layered:
            key: BlockKey = (layer_idx, *block_indices)
        else:
            key = tuple(block_indices) if block_indices else ()

        slices = tuple(
            slice(grid_indices[d] * dim_block_sizes[d],
                  grid_indices[d] * dim_block_sizes[d] + dim_block_sizes[d])
            for d in range(ndim)
        )
        block_data = param[slices].clone().float()

        if key not in buf:
            buf[key] = []
        buf[key].append((block_data, weight))


def _recursive_submit_importance_legacy(
    param: torch.Tensor,
    pt_spec: PoolTypeSpec,
    layer_idx: Optional[int],
    sel_per_dim: List[List[int]],
    dim: int,
    idx_so_far: list,
    offset_so_far: list,
    weight: float,
    pool_type_name: str,
    imp_buf: Dict[str, Dict[BlockKey, List[Tuple[torch.Tensor, float]]]],
) -> None:
    """Legacy recursive decompose+append for importance (kept for verification)."""
    ndim = len(pt_spec.dims)

    if dim == ndim:
        if pt_spec.is_layered and layer_idx is not None:
            key: BlockKey = (layer_idx, *idx_so_far)
        else:
            key = tuple(idx_so_far) if idx_so_far else ()

        slices = tuple(
            slice(off, off + sz) for off, sz in zip(offset_so_far, pt_spec.block_shape)
        )
        block_data = param[slices].clone().float()

        buf = imp_buf[pool_type_name]
        if key not in buf:
            buf[key] = []
        buf[key].append((block_data, weight))
        return

    dspec = pt_spec.dims[dim]
    bs = dspec.block_size if dspec.block_size is not None else dspec.full_size
    offset = 0
    for bidx in sel_per_dim[dim]:
        _recursive_submit_importance_legacy(
            param, pt_spec, layer_idx, sel_per_dim, dim + 1,
            idx_so_far + [bidx], offset_so_far + [offset],
            weight, pool_type_name, imp_buf,
        )
        offset += bs


def _remap_layer_in_name(
    param_name: str,
    old_layer: int,
    new_layer: int,
) -> str:
    """Replace the layer index in a parameter name.

    Handles multiple naming conventions:
      - ``layer_{i}``   (BERT: 'bert.encoder.layers.layer_5.attention...')
      - ``block_{i}``   (ViT:  'blocks.block_5.attn...')
      - ``stage_{i}``   (ResNet/VGG)
      - Any ``<prefix>_{i}`` pattern

    Uses regex to match ``<word>_{old_layer}`` and replace with
    ``<word>_{new_layer}``, only for the first occurrence.
    """
    import re

    # Match a word followed by underscore and the exact old layer number,
    # ensuring the number is not part of a larger number (word boundary).
    pattern = re.compile(r"(\b\w+)_" + str(old_layer) + r"\b")
    result, n_subs = pattern.subn(r"\1_" + str(new_layer), param_name, count=1)
    if n_subs == 0:
        # Fallback: try without word boundary on the right (e.g. end of string)
        return param_name.replace(f"_{old_layer}", f"_{new_layer}", 1)
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Legacy compatibility — PoolConfig and old ModulePool
# ═══════════════════════════════════════════════════════════════════════════
# These are kept so that fmp_train.py and other architecture builders
# (ResNet, VGG, ViT) continue to work without modification.


@dataclass
class PoolConfig:
    """Configuration for the module pool (legacy API)."""

    granularity: int = 16
    arch: str = "resnet18"
    arch_cfg: Dict[str, Any] = field(default_factory=dict)


class ModulePool:
    """Architecture-agnostic server-side parameter pool (legacy API).

    Kept for backward compatibility with ResNet/VGG/ViT code paths.
    The new BERT code path uses BlockPool directly.
    """

    def __init__(self, global_model: nn.Module, cfg: PoolConfig) -> None:
        self.model = global_model
        self.cfg = cfg
        self.G = cfg.granularity
        self._agg_buf: Dict[str, Dict[tuple, Tuple[torch.Tensor, float]]] = {}

    def extract(self, sub_model: nn.Module) -> Dict[str, torch.Tensor]:
        full_sd = self.model.state_dict()
        sub_sd_template = sub_model.state_dict()
        sub_sd: Dict[str, torch.Tensor] = {}
        for name, sub_param in sub_sd_template.items():
            if name not in full_sd:
                raise KeyError(
                    f"Sub-model parameter {name!r} not found in global model."
                )
            full_param = full_sd[name]
            sliced = self._prefix_slice(full_param, sub_param.shape)
            sub_sd[name] = sliced.clone()
        return sub_sd

    def submit(self, updated_sd: Dict[str, torch.Tensor], weight: float = 1.0) -> None:
        for name, new_param in updated_sd.items():
            block_writes = self._param_to_blocks(new_param)
            if name not in self._agg_buf:
                self._agg_buf[name] = {}
            for bk, tensor in block_writes.items():
                if bk in self._agg_buf[name]:
                    acc, cnt = self._agg_buf[name][bk]
                    self._agg_buf[name][bk] = (
                        acc + tensor.float() * weight,
                        cnt + weight,
                    )
                else:
                    self._agg_buf[name][bk] = (tensor.float() * weight, weight)

    def aggregate(self) -> None:
        full_sd = self.model.state_dict()
        for name, blocks in self._agg_buf.items():
            param = full_sd[name]
            for bk, (acc, cnt) in blocks.items():
                avg = acc / cnt
                self._write_block(param, bk, avg)
            full_sd[name] = param
        self.model.load_state_dict(full_sd)
        self._agg_buf.clear()

    @staticmethod
    def _prefix_slice(full: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
        if full.shape == target_shape:
            return full
        if full.dim() == 0:
            return full
        slices = tuple(slice(0, s) for s in target_shape)
        return full[slices]

    def _param_to_blocks(self, param: torch.Tensor) -> Dict[tuple, torch.Tensor]:
        G = self.G
        if param.dim() == 0:
            return {(0,): param}
        dim_ranges = []
        for d in range(param.dim()):
            size = param.shape[d]
            if size <= G:
                dim_ranges.append([(0, size)])
            else:
                n_blocks = math.ceil(size / G)
                ranges = []
                for i in range(n_blocks):
                    s = i * G
                    e = min(s + G, size)
                    ranges.append((s, e))
                dim_ranges.append(ranges)
        blocks: Dict[tuple, torch.Tensor] = {}
        self._enumerate_blocks(param, dim_ranges, 0, (), [], blocks)
        return blocks

    def _enumerate_blocks(
        self,
        param: torch.Tensor,
        dim_ranges: List[List[Tuple[int, int]]],
        dim: int,
        key_so_far: tuple,
        slices_so_far: list,
        blocks: Dict[tuple, torch.Tensor],
    ) -> None:
        if dim == param.dim():
            blocks[key_so_far] = param[tuple(slices_so_far)]
            return
        for i, (s, e) in enumerate(dim_ranges[dim]):
            self._enumerate_blocks(
                param,
                dim_ranges,
                dim + 1,
                key_so_far + (i,),
                slices_so_far + [slice(s, e)],
                blocks,
            )

    def _write_block(self, param: torch.Tensor, bk: tuple, avg: torch.Tensor) -> None:
        G = self.G
        if param.dim() == 0:
            param.copy_(avg.to(param.dtype))
            return
        slices = []
        for d, idx in enumerate(bk):
            size = param.shape[d]
            if size <= G:
                slices.append(slice(0, size))
            else:
                s = idx * G
                e = min(s + G, size)
                slices.append(slice(s, e))
        param[tuple(slices)] = avg.to(param.dtype)
