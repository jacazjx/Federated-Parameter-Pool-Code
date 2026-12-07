"""Task 4: ResNetMoEPoolWrapper — aggregate(async) tests.

Semantics under test:
- min_updates=2 → submit once → no update yet; submit twice → update happens.
- max_staleness=2, round gap > 2 → force-aggregate even with < min_updates.
- Unaggregated entries survive across rounds (buffer not cleared prematurely).
- After async aggregate, strict-load + forward must still work.
"""
import copy

import pytest
import torch

from fmp.module_pool import PrefixSelector
from fmp.fmp_resnet_moe import (
    build_resnet_moe_backbone,
    build_resnet_moe_submodel,
    resnet_moe_variant_spec,
    ResNetMoEPoolWrapper,
)


NUM_CLASSES = 10
IMG_SIZE    = 32
NOISE_STD   = 0.05


def _make_pool():
    backbone = build_resnet_moe_backbone(num_classes=NUM_CLASSES)
    return ResNetMoEPoolWrapper.from_model(backbone)


def _snapshot_fc_weight(pool):
    return pool.shared["fc.weight"].clone()


def _simulate_update(sd):
    return {k: v + torch.randn_like(v) * NOISE_STD for k, v in sd.items()}


# ────────────────────────────────────────────────────────────────────
# min_updates=2 semantics
# ────────────────────────────────────────────────────────────────────

def test_async_single_submit_no_update():
    """1 submission with min_updates=2 → pool values must NOT change."""
    pool     = _make_pool()
    spec     = resnet_moe_variant_spec("tiny")
    selector = PrefixSelector()

    fc_before = _snapshot_fc_weight(pool)

    sd, plan = pool.assemble_with_plan(spec, block_selector=selector)
    pool.submit(_simulate_update(sd), spec=spec, weight=1.0,
                selection_plan=plan, current_round=1)

    pool.aggregate(mode="async", min_updates=2, max_staleness=0, current_round=1)

    fc_after = _snapshot_fc_weight(pool)
    assert torch.allclose(fc_before, fc_after), (
        "Pool fc.weight changed after only 1 submission with min_updates=2"
    )
    # Buffer must still hold the pending update
    assert len(pool._agg_shared) > 0, "Pending update should remain in agg_shared buffer"


def test_async_two_submits_triggers_update():
    """2 submissions with min_updates=2 → pool values MUST change."""
    pool     = _make_pool()
    spec     = resnet_moe_variant_spec("tiny")
    selector = PrefixSelector()

    fc_before = _snapshot_fc_weight(pool)

    for i in range(2):
        sd, plan = pool.assemble_with_plan(spec, block_selector=selector)
        pool.submit(_simulate_update(sd), spec=spec, weight=1.0,
                    selection_plan=plan, current_round=1)

    pool.aggregate(mode="async", min_updates=2, max_staleness=0, current_round=1)

    fc_after = _snapshot_fc_weight(pool)
    assert not torch.allclose(fc_before, fc_after), (
        "Pool fc.weight did not change after 2 submissions with min_updates=2"
    )


def test_async_after_update_strict_load():
    """After async aggregate fires, assemble → strict load → forward must work."""
    pool     = _make_pool()
    spec     = resnet_moe_variant_spec("small")
    selector = PrefixSelector()

    for _ in range(2):
        sd, plan = pool.assemble_with_plan(spec, block_selector=selector)
        pool.submit(_simulate_update(sd), spec=spec, weight=1.0,
                    selection_plan=plan, current_round=1)

    pool.aggregate(mode="async", min_updates=2, max_staleness=0, current_round=1)

    # Must still be assembleable + strict-loadable + forwardable
    for variant in ["tiny", "small", "base"]:
        v_spec    = resnet_moe_variant_spec(variant)
        sub_model = build_resnet_moe_submodel(NUM_CLASSES, v_spec)
        sd        = pool.assemble(v_spec)
        sub_model.load_state_dict(sd, strict=True)
        out = sub_model(torch.randn(2, 3, IMG_SIZE, IMG_SIZE))
        assert out.shape == (2, NUM_CLASSES)


# ────────────────────────────────────────────────────────────────────
# max_staleness semantics
# ────────────────────────────────────────────────────────────────────

def test_async_max_staleness_force_aggregate():
    """max_staleness=2 → after 3 rounds without 2nd submit, pool MUST update."""
    pool     = _make_pool()
    spec     = resnet_moe_variant_spec("tiny")
    selector = PrefixSelector()

    fc_before = _snapshot_fc_weight(pool)

    # Only one submission at round 1
    sd, plan = pool.assemble_with_plan(spec, block_selector=selector)
    pool.submit(_simulate_update(sd), spec=spec, weight=1.0,
                selection_plan=plan, current_round=1)

    # Aggregate round 1 — staleness=0, min_updates=2 → no fire
    pool.aggregate(mode="async", min_updates=2, max_staleness=2, current_round=1)
    assert torch.allclose(fc_before, _snapshot_fc_weight(pool)), \
        "Should not have updated at round 1"

    # Aggregate round 3 — staleness = 3-1 = 2 >= max_staleness=2 → force fire
    pool.aggregate(mode="async", min_updates=2, max_staleness=2, current_round=3)

    fc_after = _snapshot_fc_weight(pool)
    assert not torch.allclose(fc_before, fc_after), (
        "Pool should have force-aggregated at round 3 due to max_staleness=2"
    )


def test_async_buffer_survives_until_threshold():
    """Pending updates survive aggregate calls that don't meet threshold."""
    pool     = _make_pool()
    spec     = resnet_moe_variant_spec("tiny")
    selector = PrefixSelector()

    sd, plan = pool.assemble_with_plan(spec, block_selector=selector)
    pool.submit(_simulate_update(sd), spec=spec, weight=1.0,
                selection_plan=plan, current_round=1)

    # 5 aggregate calls, none should fire (min_updates=3, no staleness)
    for rnd in range(1, 6):
        pool.aggregate(mode="async", min_updates=3, max_staleness=0, current_round=rnd)

    assert len(pool._agg_shared) > 0, \
        "Buffer should survive when min_updates=3 is never met"


# ────────────────────────────────────────────────────────────────────
# Multi-round async with multiple clients
# ────────────────────────────────────────────────────────────────────

def test_async_multi_round_no_crash():
    """Run 5 async rounds with mixed tiers; no error at any point."""
    pool     = _make_pool()
    selector = PrefixSelector()
    variants = ["tiny", "small", "base"]

    for rnd in range(1, 6):
        for variant in variants:
            spec     = resnet_moe_variant_spec(variant)
            sd, plan = pool.assemble_with_plan(spec, block_selector=selector)
            pool.submit(_simulate_update(sd), spec=spec, weight=10.0,
                        selection_plan=plan, current_round=rnd)
        pool.aggregate(mode="async", min_updates=2, max_staleness=5, current_round=rnd)

    # All tiers must still strict-load after async rounds
    for variant in ["tiny", "small", "base", "large"]:
        v_spec    = resnet_moe_variant_spec(variant)
        sub_model = build_resnet_moe_submodel(NUM_CLASSES, v_spec)
        sd        = pool.assemble(v_spec)
        sub_model.load_state_dict(sd, strict=True)
