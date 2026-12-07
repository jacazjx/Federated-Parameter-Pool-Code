"""Task 2: ResNetMoEPoolWrapper — assemble_with_plan strict-load tests.

For each (tier × selector) combination:
1. Build backbone → from_model → pool
2. assemble_with_plan(spec, selector) → (state_dict, plan)
3. build_resnet_moe_submodel → load_state_dict(strict=True)  ← must NOT fail
4. forward must produce correct output shape

Selectors covered: PrefixSelector, RandomSelector, UniformSelector, BalancedSelector.
"""
import pytest
import torch

from fmp.module_pool import (
    PrefixSelector, RandomSelector, UniformSelector, BalancedSelector,
)
from fmp.fmp_resnet_moe import (
    build_resnet_moe_backbone,
    build_resnet_moe_submodel,
    resnet_moe_variant_spec,
    ResNetMoEPoolWrapper,
    STAGE_CHANNELS,
    E_MAX,
    MOE_VARIANTS,
)


NUM_CLASSES = 10
IMG_SIZE    = 32


@pytest.fixture(scope="module")
def backbone():
    return build_resnet_moe_backbone(num_classes=NUM_CLASSES)


@pytest.fixture(scope="module")
def pool(backbone):
    return ResNetMoEPoolWrapper.from_model(backbone)


# ────────────────────────────────────────────────────────────────────
# Pool structure sanity
# ────────────────────────────────────────────────────────────────────

def test_pool_total_params(pool):
    """Pool should store strictly more params than the backbone sub-models."""
    tiny_spec  = resnet_moe_variant_spec("tiny")
    large_spec = resnet_moe_variant_spec("large")
    tiny_model  = build_resnet_moe_submodel(NUM_CLASSES, tiny_spec)
    large_model = build_resnet_moe_submodel(NUM_CLASSES, large_spec)
    n_pool  = pool.total_params()
    n_large = sum(p.numel() for p in large_model.parameters())
    assert n_pool >= n_large, f"Pool ({n_pool}) should be >= large model ({n_large})"


def test_pool_expert_count(pool):
    """Pool must have E_MAX experts at every flat block index."""
    from fmp.fmp_resnet_moe import BACKBONE_DEPTHS, _flat_block_offset_moe
    offsets     = _flat_block_offset_moe(BACKBONE_DEPTHS)
    total_blocks = sum(BACKBONE_DEPTHS)
    for flat_idx in range(total_blocks):
        for e in range(E_MAX):
            assert (flat_idx, e) in pool.experts, (
                f"Missing expert ({flat_idx}, {e}) in pool"
            )


# ────────────────────────────────────────────────────────────────────
# assemble_with_plan → strict load → forward   (all tiers × selectors)
# ────────────────────────────────────────────────────────────────────

SELECTORS = {
    "prefix":   PrefixSelector(),
    "random":   RandomSelector(seed=42),
    "uniform":  UniformSelector(),
    "balanced": BalancedSelector(seed=42),
}

_param_ids = [
    (v, s)
    for v in ["tiny", "small", "base", "large"]
    for s in SELECTORS.keys()
]


@pytest.mark.parametrize("variant,sel_name", _param_ids)
def test_assemble_strict_load_forward(pool, variant, sel_name):
    """assemble_with_plan → strict load → forward must all succeed."""
    selector = SELECTORS[sel_name]
    spec      = resnet_moe_variant_spec(variant, num_classes=NUM_CLASSES)
    sub_model = build_resnet_moe_submodel(NUM_CLASSES, spec)

    sd, plan = pool.assemble_with_plan(spec, block_selector=selector)

    # Strict load — this is the key invariant
    sub_model.load_state_dict(sd, strict=True)

    # Forward
    x   = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    out = sub_model(x)
    assert out.shape == (2, NUM_CLASSES), (
        f"{variant}/{sel_name}: expected (2, {NUM_CLASSES}), got {out.shape}"
    )


# ────────────────────────────────────────────────────────────────────
# selection_plan correctness
# ────────────────────────────────────────────────────────────────────

def test_plan_keys_present(pool):
    spec = resnet_moe_variant_spec("tiny")
    _, plan = pool.assemble_with_plan(spec)
    assert "flat_block_idxs" in plan, "plan missing flat_block_idxs"
    assert "expert_sel" in plan, "plan missing expert_sel"


def test_plan_expert_count(pool):
    """Plan must select exactly n_experts experts per block."""
    for variant in MOE_VARIANTS:
        spec      = resnet_moe_variant_spec(variant)
        n_experts = spec.n_h
        _, plan   = pool.assemble_with_plan(spec)
        for flat_idx in plan["flat_block_idxs"]:
            sel = plan["expert_sel"][flat_idx]
            assert len(sel) == n_experts, (
                f"{variant}: block {flat_idx} has {len(sel)} selected, expected {n_experts}"
            )


def test_plan_expert_indices_valid(pool):
    """All selected expert indices must be in [0, E_MAX)."""
    spec = resnet_moe_variant_spec("small")
    _, plan = pool.assemble_with_plan(spec, block_selector=RandomSelector(seed=7))
    for flat_idx, sel in plan["expert_sel"].items():
        for idx in sel:
            assert 0 <= idx < E_MAX, (
                f"Invalid expert index {idx} at block {flat_idx}"
            )


def test_plan_flat_block_count(pool):
    """Plan must list exactly sum(depths) flat blocks."""
    for variant in MOE_VARIANTS:
        spec   = resnet_moe_variant_spec(variant)
        depths = spec.resnet_stage_depths
        _, plan = pool.assemble_with_plan(spec)
        assert len(plan["flat_block_idxs"]) == sum(depths), (
            f"{variant}: expected {sum(depths)} blocks, got {len(plan['flat_block_idxs'])}"
        )


# ────────────────────────────────────────────────────────────────────
# assemble() convenience method
# ────────────────────────────────────────────────────────────────────

def test_assemble_convenience(pool):
    """assemble() (no plan) should also produce a strict-loadable state_dict."""
    spec      = resnet_moe_variant_spec("base")
    sub_model = build_resnet_moe_submodel(NUM_CLASSES, spec)
    sd = pool.assemble(spec)
    sub_model.load_state_dict(sd, strict=True)


# ────────────────────────────────────────────────────────────────────
# Different selectors must give different expert choices
# ────────────────────────────────────────────────────────────────────

def test_random_selector_varies(pool):
    """RandomSelector with different seeds should give different plans."""
    spec = resnet_moe_variant_spec("small")
    _, plan1 = pool.assemble_with_plan(spec, block_selector=RandomSelector(seed=1))
    _, plan2 = pool.assemble_with_plan(spec, block_selector=RandomSelector(seed=2))
    # Expect at least one block to differ (probability ≈ 1)
    any_diff = any(
        plan1["expert_sel"][fi] != plan2["expert_sel"][fi]
        for fi in plan1["flat_block_idxs"]
    )
    assert any_diff, "RandomSelector with different seeds gave identical plans"
