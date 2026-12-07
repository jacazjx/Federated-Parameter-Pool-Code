"""Tests for BlockSelector.select() context parameter.

Verifies that:
- All existing selectors accept context without breaking.
- BalancedSelector tracks counts per (n_total, context) bucket, so
  different block positions don't pollute each other's statistics.
- Legacy callers (no context) continue to work as before.
"""
import pytest
import torch

from fmp.module_pool import (
    PrefixSelector,
    RandomSelector,
    UniformSelector,
    BalancedSelector,
)


# ────────────────────────────────────────────────────────────────────
# All selectors accept context without error
# ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("selector", [
    PrefixSelector(),
    RandomSelector(seed=0),
    UniformSelector(),
    BalancedSelector(seed=0),
])
def test_select_with_context_no_error(selector):
    result = selector.select(2, 8, context="resnet_moe:block=3")
    assert len(result) == 2
    assert all(0 <= i < 8 for i in result)


@pytest.mark.parametrize("selector", [
    PrefixSelector(),
    RandomSelector(seed=0),
    UniformSelector(),
    BalancedSelector(seed=0),
])
def test_select_without_context_no_error(selector):
    """Legacy callers (no context) must still work."""
    result = selector.select(2, 8)
    assert len(result) == 2


# ────────────────────────────────────────────────────────────────────
# BalancedSelector: per-context bucket isolation
# ────────────────────────────────────────────────────────────────────

def test_balanced_selector_per_context_buckets():
    """Different contexts must use separate counters."""
    sel = BalancedSelector(seed=42)

    # Call for block-0 many times
    for _ in range(20):
        sel.select(2, 8, context="resnet_moe:block=0")

    # Call for block-1 zero times (fresh bucket)
    # The counts for block-0 and block-1 must be independent
    key0 = (8, "resnet_moe:block=0")
    key1 = (8, "resnet_moe:block=1")

    assert key0 in sel.counts, "block=0 bucket should exist"
    assert key1 not in sel.counts, "block=1 bucket should not exist yet"

    sel.select(2, 8, context="resnet_moe:block=1")
    assert key1 in sel.counts, "block=1 bucket should exist after first call"

    # block-0 counts should be much higher than block-1
    c0_total = sel.counts[key0].sum().item()
    c1_total = sel.counts[key1].sum().item()
    assert c0_total > c1_total, (
        f"block-0 ({c0_total}) should have more total selections than block-1 ({c1_total})"
    )


def test_balanced_selector_legacy_key():
    """Without context, bucket key is plain n_total (legacy behaviour)."""
    sel = BalancedSelector(seed=7)
    sel.select(2, 8)
    assert 8 in sel.counts, "Legacy key should be n_total=8"


def test_balanced_selector_reset_clears_all():
    sel = BalancedSelector(seed=1)
    sel.select(2, 8, context="ctx_a")
    sel.select(2, 8, context="ctx_b")
    sel.select(2, 8)
    assert len(sel.counts) == 3
    sel.reset_counts()
    assert len(sel.counts) == 0


def test_balanced_selector_context_uniform_coverage():
    """With many calls per context, all arms should be selected roughly equally."""
    sel = BalancedSelector(seed=0)
    ctx = "resnet_moe:block=5"
    n_total = 8
    n_want  = 4
    n_calls = 200

    for _ in range(n_calls):
        sel.select(n_want, n_total, context=ctx)

    key    = (n_total, ctx)
    counts = sel.counts[key].float()
    # Expected per arm: n_calls * n_want / n_total = 100
    # Allow ±30% tolerance
    expected = n_calls * n_want / n_total
    for arm_idx, c in enumerate(counts.tolist()):
        assert abs(c - expected) / expected < 0.30, (
            f"arm {arm_idx}: count={c}, expected≈{expected}, too far off"
        )
