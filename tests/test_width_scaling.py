"""Tests for Width-Aware Aggregation Scaling.

When a client with ``width_ratio`` submits a block update, the delta is
scaled by ``width_ratio ** alpha`` before accumulation.  These tests
verify correctness of that scaling path in both the ``BlockPool.submit``
(module_pool.py) and ``ResNetBlockPoolWrapper.submit_with_plan``
(fmp_resnet.py) code paths.

Run:
    cd /home/jacazjx/workspace/papers/FMP && \
        python -m pytest tests/test_width_scaling.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import pytest
import torch
import torch.nn as nn

from fmp.fmp_resnet import (
    G,
    ResNetBlockPoolWrapper,
    build_resnet_backbone,
    build_resnet_schema,
    build_resnet_submodel,
    resnet_variant_spec,
)
from fmp.module_pool import PrefixSelector

NUM_CLASSES = 10
SEED = 42


# ═══════════════════════════════════════════════════════════════════════════
# Shared fixtures
# ═══════════════════════════════════════════════════════════════════════════


@pytest.fixture(scope="module")
def shared_backbone():
    """A single deterministic backbone reused by all tests that need to
    compare two pools starting from the same initial state."""
    torch.manual_seed(SEED)
    return build_resnet_backbone(num_classes=NUM_CLASSES)


@pytest.fixture(scope="module")
def schema():
    return build_resnet_schema(num_classes=NUM_CLASSES)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _pool_from_backbone(backbone: nn.Module, schema) -> ResNetBlockPoolWrapper:
    """Create a pool from an existing backbone (deterministic, shareable)."""
    return ResNetBlockPoolWrapper.from_model(backbone, schema)


def _fresh_pool() -> ResNetBlockPoolWrapper:
    """Create a standalone pool (non-deterministic backbone)."""
    sch = build_resnet_schema(num_classes=NUM_CLASSES)
    bb = build_resnet_backbone(num_classes=NUM_CLASSES)
    return ResNetBlockPoolWrapper.from_model(bb, sch)


def _assemble_and_perturb(
    wrapper: ResNetBlockPoolWrapper,
    spec,
    noise_scale: float = 0.01,
    seed: int = SEED,
):
    """Assemble a sub-model, add deterministic noise, return originals + modified."""
    sub_sd, plan = wrapper.assemble_with_plan_coupled(
        spec, block_selector=PrefixSelector()
    )
    original_sd = {k: v.clone() for k, v in sub_sd.items()}

    torch.manual_seed(seed)
    modified_sd = {
        k: (v + noise_scale * torch.randn_like(v)) if v.is_floating_point() else v.clone()
        for k, v in sub_sd.items()
    }
    return original_sd, modified_sd, plan


def _pool_state_snapshot(wrapper: ResNetBlockPoolWrapper):
    """Deep copy of the pool's internal full-param tensors."""
    assert wrapper.pool._full_params_built, "Pool must have full params built"
    return {k: v.clone() for k, v in wrapper.pool._full_params.items()}


# ═══════════════════════════════════════════════════════════════════════════
# Test 1: alpha=0 produces identical results to baseline (no scaling)
# ═══════════════════════════════════════════════════════════════════════════


def test_alpha_zero_identical_to_baseline(shared_backbone, schema):
    """alpha=0.0 should produce bit-for-bit identical results to a submit
    that never passes width_scaling_alpha at all (the default)."""
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)

    # --- Pool A: submit with explicit alpha=0.0 ---
    pool_a = _pool_from_backbone(shared_backbone, schema)
    _, modified_sd_a, plan_a = _assemble_and_perturb(pool_a, tiny_spec)
    pool_a.submit_with_plan(
        modified_sd_a,
        spec=tiny_spec,
        selection_plan=plan_a,
        weight=1.0,
        width_scaling_alpha=0.0,
    )
    pool_a.aggregate(mode="sync")
    state_a = _pool_state_snapshot(pool_a)

    # --- Pool B: submit without width_scaling_alpha (default=0.0) ---
    pool_b = _pool_from_backbone(shared_backbone, schema)
    _, modified_sd_b, plan_b = _assemble_and_perturb(pool_b, tiny_spec)
    pool_b.submit_with_plan(
        modified_sd_b,
        spec=tiny_spec,
        selection_plan=plan_b,
        weight=1.0,
    )
    pool_b.aggregate(mode="sync")
    state_b = _pool_state_snapshot(pool_b)

    # Bit-for-bit identical
    assert set(state_a.keys()) == set(state_b.keys()), "Key sets differ"
    for key in state_a:
        assert torch.equal(state_a[key], state_b[key]), (
            f"Pool state differs at {key} when alpha=0 vs default"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Test 2: alpha=0.5 scales tiny delta correctly
# ═══════════════════════════════════════════════════════════════════════════


def test_alpha_half_scales_tiny_delta(shared_backbone, schema):
    """With alpha=0.5 and width_ratio=0.25, the effective scale factor is
    0.25^0.5 = 0.5.  After aggregate, the pool state should equal
    old + 0.5 * delta (not old + delta)."""
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    assert tiny_spec.width_ratio == 0.25, "Tiny should have width_ratio=0.25"
    expected_scale = 0.25 ** 0.5  # = 0.5

    # --- Pool with scaling (alpha=0.5) ---
    pool_scaled = _pool_from_backbone(shared_backbone, schema)
    old_pool_state = _pool_state_snapshot(pool_scaled)
    _, modified_sd, plan = _assemble_and_perturb(pool_scaled, tiny_spec)

    pool_scaled.submit_with_plan(
        modified_sd,
        spec=tiny_spec,
        selection_plan=plan,
        weight=1.0,
        width_scaling_alpha=0.5,
    )
    pool_scaled.aggregate(mode="sync")
    new_pool_state_scaled = _pool_state_snapshot(pool_scaled)

    # --- Pool without scaling (alpha=0) ---
    pool_unscaled = _pool_from_backbone(shared_backbone, schema)
    _, modified_sd_u, plan_u = _assemble_and_perturb(pool_unscaled, tiny_spec)

    pool_unscaled.submit_with_plan(
        modified_sd_u,
        spec=tiny_spec,
        selection_plan=plan_u,
        weight=1.0,
        width_scaling_alpha=0.0,
    )
    pool_unscaled.aggregate(mode="sync")
    new_pool_state_unscaled = _pool_state_snapshot(pool_unscaled)

    # For blocks that were updated (touched by tiny spec), the delta
    # from the scaled pool should be exactly `expected_scale` times
    # the delta from the unscaled pool.
    n_checked = 0
    for key in old_pool_state:
        old_val = old_pool_state[key].float()
        new_scaled = new_pool_state_scaled[key].float()
        new_unscaled = new_pool_state_unscaled[key].float()

        delta_unscaled = new_unscaled - old_val
        delta_scaled = new_scaled - old_val

        # Only check elements with a meaningful delta (avoid division
        # instability for near-zero denominators).
        changed_mask = delta_unscaled.abs() > 1e-6
        if changed_mask.any():
            actual_ratio = delta_scaled[changed_mask] / delta_unscaled[changed_mask]
            # Float32 rounding through scale-then-aggregate can produce
            # relative errors up to ~1%, so we use rtol=0.01 (1%).
            assert torch.allclose(
                actual_ratio,
                torch.full_like(actual_ratio, expected_scale),
                rtol=1e-2,
                atol=1e-6,
            ), (
                f"At {key}: expected ratio {expected_scale}, got "
                f"min={actual_ratio.min().item():.6f}, max={actual_ratio.max().item():.6f}"
            )
            n_checked += 1

    assert n_checked > 0, "No blocks were actually updated -- test is vacuous"


# ═══════════════════════════════════════════════════════════════════════════
# Test 3: width_ratio=1.0 (large) is not scaled regardless of alpha
# ═══════════════════════════════════════════════════════════════════════════


def test_large_not_scaled_regardless_of_alpha(shared_backbone, schema):
    """For width_ratio=1.0 (large tier), the update is never scaled,
    so alpha=0.5 and alpha=0.0 must produce identical results."""
    large_spec = resnet_variant_spec("large", num_classes=NUM_CLASSES)
    assert large_spec.width_ratio == 1.0, "Large should have width_ratio=1.0"

    # --- Pool A: alpha=0.5 ---
    pool_a = _pool_from_backbone(shared_backbone, schema)
    _, modified_sd_a, plan_a = _assemble_and_perturb(pool_a, large_spec)
    pool_a.submit_with_plan(
        modified_sd_a,
        spec=large_spec,
        selection_plan=plan_a,
        weight=1.0,
        width_scaling_alpha=0.5,
    )
    pool_a.aggregate(mode="sync")
    state_a = _pool_state_snapshot(pool_a)

    # --- Pool B: alpha=0.0 ---
    pool_b = _pool_from_backbone(shared_backbone, schema)
    _, modified_sd_b, plan_b = _assemble_and_perturb(pool_b, large_spec)
    pool_b.submit_with_plan(
        modified_sd_b,
        spec=large_spec,
        selection_plan=plan_b,
        weight=1.0,
        width_scaling_alpha=0.0,
    )
    pool_b.aggregate(mode="sync")
    state_b = _pool_state_snapshot(pool_b)

    # Bit-for-bit identical
    for key in state_a:
        assert torch.equal(state_a[key], state_b[key]), (
            f"Large-tier pool state differs at {key} between alpha=0.5 and alpha=0.0 "
            f"-- width_ratio=1.0 should never be scaled"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Test 4: Multi-tier submit and aggregate
# ═══════════════════════════════════════════════════════════════════════════


def test_multitier_submit_aggregate(shared_backbone, schema):
    """Submit from tiny (width_ratio=0.25) and large (width_ratio=1.0) with
    alpha=0.5, then verify the aggregated pool reflects the expected scaling.

    For blocks touched by both tiers: tiny delta is scaled by 0.5, large
    delta is unscaled; the aggregated result is a weighted average of these
    two contributions.
    """
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    large_spec = resnet_variant_spec("large", num_classes=NUM_CLASSES)
    alpha = 0.5

    # --- Pool with width-scaling ---
    pool = _pool_from_backbone(shared_backbone, schema)
    old_state = _pool_state_snapshot(pool)

    # Tiny client
    _, mod_tiny, plan_tiny = _assemble_and_perturb(pool, tiny_spec, seed=10)
    pool.submit_with_plan(
        mod_tiny,
        spec=tiny_spec,
        selection_plan=plan_tiny,
        weight=100.0,
        width_scaling_alpha=alpha,
    )

    # Large client
    _, mod_large, plan_large = _assemble_and_perturb(pool, large_spec, seed=20)
    pool.submit_with_plan(
        mod_large,
        spec=large_spec,
        selection_plan=plan_large,
        weight=200.0,
        width_scaling_alpha=alpha,
    )

    pool.aggregate(mode="sync")
    new_state = _pool_state_snapshot(pool)

    # --- Reference pool without scaling (alpha=0) ---
    pool_ref = _pool_from_backbone(shared_backbone, schema)

    _, mod_tiny_ref, plan_tiny_ref = _assemble_and_perturb(
        pool_ref, tiny_spec, seed=10
    )
    pool_ref.submit_with_plan(
        mod_tiny_ref,
        spec=tiny_spec,
        selection_plan=plan_tiny_ref,
        weight=100.0,
        width_scaling_alpha=0.0,
    )

    _, mod_large_ref, plan_large_ref = _assemble_and_perturb(
        pool_ref, large_spec, seed=20
    )
    pool_ref.submit_with_plan(
        mod_large_ref,
        spec=large_spec,
        selection_plan=plan_large_ref,
        weight=200.0,
        width_scaling_alpha=0.0,
    )

    pool_ref.aggregate(mode="sync")
    new_state_ref = _pool_state_snapshot(pool_ref)

    # After aggregate, all variants must load and forward correctly
    for variant_name in ["tiny", "large"]:
        spec = resnet_variant_spec(variant_name, num_classes=NUM_CLASSES)
        sub_model = build_resnet_submodel(NUM_CLASSES, spec)
        sub_sd, _ = pool.assemble_with_plan_coupled(spec)
        sub_model.load_state_dict(sub_sd, strict=True)
        dummy = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            out = sub_model(dummy)
        assert out.shape == (2, NUM_CLASSES), (
            f"Forward failed for {variant_name} after multi-tier aggregate"
        )

    # Verify element-wise that:
    # (a) some elements differ (tiny-covered region where scaling matters)
    # (b) some elements agree (large-only region, width_ratio=1.0 never scaled)
    # We compare at element level because full_params tensors mix both regions.
    n_elements_differ = 0
    n_elements_agree = 0
    for key in old_state:
        old_v = old_state[key].float()
        new_v = new_state[key].float()
        ref_v = new_state_ref[key].float()

        delta_scaled = new_v - old_v
        delta_ref = ref_v - old_v

        # Only consider elements that were actually updated
        updated_mask = delta_ref.abs() > 1e-9
        if not updated_mask.any():
            continue

        close_mask = (delta_scaled - delta_ref).abs() < 1e-6
        n_elements_agree += (updated_mask & close_mask).sum().item()
        n_elements_differ += (updated_mask & ~close_mask).sum().item()

    assert n_elements_differ > 0, (
        "Expected some elements to differ due to tiny scaling"
    )
    assert n_elements_agree > 0, (
        "Expected some large-only elements to be identical"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Test 5: Validation -- NaN and inf alpha raise ValueError
# ═══════════════════════════════════════════════════════════════════════════


def test_nan_alpha_raises_value_error():
    """Submitting with width_scaling_alpha=NaN must raise ValueError."""
    pool = _fresh_pool()
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    _, modified_sd, plan = _assemble_and_perturb(pool, tiny_spec)

    with pytest.raises(ValueError, match="width_scaling_alpha must be finite"):
        pool.submit_with_plan(
            modified_sd,
            spec=tiny_spec,
            selection_plan=plan,
            weight=1.0,
            width_scaling_alpha=float("nan"),
        )


def test_inf_alpha_raises_value_error():
    """Submitting with width_scaling_alpha=inf must raise ValueError."""
    pool = _fresh_pool()
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    _, modified_sd, plan = _assemble_and_perturb(pool, tiny_spec)

    with pytest.raises(ValueError, match="width_scaling_alpha must be finite"):
        pool.submit_with_plan(
            modified_sd,
            spec=tiny_spec,
            selection_plan=plan,
            weight=1.0,
            width_scaling_alpha=float("inf"),
        )


def test_neg_inf_alpha_raises_value_error():
    """Submitting with width_scaling_alpha=-inf must raise ValueError."""
    pool = _fresh_pool()
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    _, modified_sd, plan = _assemble_and_perturb(pool, tiny_spec)

    with pytest.raises(ValueError, match="width_scaling_alpha must be finite"):
        pool.submit_with_plan(
            modified_sd,
            spec=tiny_spec,
            selection_plan=plan,
            weight=1.0,
            width_scaling_alpha=float("-inf"),
        )


# ═══════════════════════════════════════════════════════════════════════════
# Test 5b: Validation on the BlockPool.submit path (module_pool.py)
# ═══════════════════════════════════════════════════════════════════════════


def test_blockpool_submit_nan_alpha_raises():
    """BlockPool.submit (non-coupled path) also validates alpha."""
    pool = _fresh_pool()
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    sub_sd = pool.assemble(tiny_spec)

    with pytest.raises(ValueError, match="width_scaling_alpha must be finite"):
        pool.pool.submit(
            sub_sd,
            spec=tiny_spec,
            weight=1.0,
            width_scaling_alpha=float("nan"),
        )


def test_blockpool_submit_inf_alpha_raises():
    """BlockPool.submit (non-coupled path) also validates alpha."""
    pool = _fresh_pool()
    tiny_spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    sub_sd = pool.assemble(tiny_spec)

    with pytest.raises(ValueError, match="width_scaling_alpha must be finite"):
        pool.pool.submit(
            sub_sd,
            spec=tiny_spec,
            weight=1.0,
            width_scaling_alpha=float("inf"),
        )


if __name__ == "__main__":
    # Manual run support
    torch.manual_seed(SEED)
    bb = build_resnet_backbone(num_classes=NUM_CLASSES)
    sch = build_resnet_schema(num_classes=NUM_CLASSES)

    test_alpha_zero_identical_to_baseline(bb, sch)
    print("PASSED: test_alpha_zero_identical_to_baseline")

    test_alpha_half_scales_tiny_delta(bb, sch)
    print("PASSED: test_alpha_half_scales_tiny_delta")

    test_large_not_scaled_regardless_of_alpha(bb, sch)
    print("PASSED: test_large_not_scaled_regardless_of_alpha")

    test_multitier_submit_aggregate(bb, sch)
    print("PASSED: test_multitier_submit_aggregate")

    test_nan_alpha_raises_value_error()
    print("PASSED: test_nan_alpha_raises_value_error")

    test_inf_alpha_raises_value_error()
    print("PASSED: test_inf_alpha_raises_value_error")

    test_neg_inf_alpha_raises_value_error()
    print("PASSED: test_neg_inf_alpha_raises_value_error")

    test_blockpool_submit_nan_alpha_raises()
    print("PASSED: test_blockpool_submit_nan_alpha_raises")

    test_blockpool_submit_inf_alpha_raises()
    print("PASSED: test_blockpool_submit_inf_alpha_raises")

    print("\nALL WIDTH SCALING TESTS PASSED")
