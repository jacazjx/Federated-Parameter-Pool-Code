"""Tests for ResNet coupled block selection plan.

Tests that assemble_with_plan_coupled() produces structurally correct
selection plans where:
- Intra-stage conv weights: row/col use the same index set (coupled)
- Cross-stage conv1/downsample: both hidden dims use the same mapping-table block view
- Norm params: tied to corresponding conv output selection
- Random/Uniform/Balanced selectors: assemble → strict load → forward works

Run:
    cd mycode && python -m pytest tests/test_resnet_coupled_selection_plan.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import torch
import pytest

from fmp.fmp_resnet import (
    build_resnet_schema,
    build_resnet_backbone,
    build_resnet_submodel,
    resnet_variant_spec,
    ResNetBlockPoolWrapper,
)
from fmp.fmp_train import FMPConfig, _build_pool
from fmp.module_pool import (
    AdaptiveGNormSelectorS1,
    FixedImportanceSelector,
    PrefixSelector,
    RandomSelector,
    UniformSelector,
    BalancedSelector,
)


NUM_CLASSES = 10


# ───────────────────────────────────────────────────────────────────────────
# Shared fixture
# ───────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def pool():
    schema = build_resnet_schema(num_classes=NUM_CLASSES)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)
    return ResNetBlockPoolWrapper.from_model(backbone, schema)


# ───────────────────────────────────────────────────────────────────────────
# Test 1: Plan structure invariants
# ───────────────────────────────────────────────────────────────────────────


def _selected_base_slot_ranges(plan, layer_idx: int):
    stage_idx = plan["layer_stage_map"][layer_idx]
    stage_meta = plan["stage_metadata"][stage_idx]
    layer_sel = plan["layer_selections"][layer_idx]
    return [
        stage_meta["block_to_base_slot_range"][block_idx] for block_idx in layer_sel
    ]


def test_coupled_plan_intra_stage_coupled(pool):
    """Intra-stage conv weights: row and col selection must be identical."""
    spec = resnet_variant_spec("base", num_classes=NUM_CLASSES)
    _, plan = pool.assemble_with_plan_coupled(
        spec, block_selector=RandomSelector(seed=7)
    )

    param_sel = plan["param_selections"]

    # layer1 (stage0) intra-stage conv1 and conv2: both dims same
    for conv in ["conv1", "conv2"]:
        key = f"layer1.0.{conv}.weight"
        assert key in param_sel, f"Expected {key} in param_selections"
        sel = param_sel[key]
        assert sel[0] == sel[1], (
            f"{key}: row selection {sel[0]} != col selection {sel[1]}"
        )

    # Also check a non-first-block intra-stage conv in stage1
    # layer2.1.conv2.weight (b=1, intra-stage)
    key = "layer2.1.conv2.weight"
    assert key in param_sel, f"Expected {key} in param_selections"
    sel = param_sel[key]
    assert sel[0] == sel[1], f"{key}: row selection {sel[0]} != col selection {sel[1]}"


def _prev_stage_sel(plan, stage_idx):
    """Return the last block selection made for stage_idx - 1.

    With constant G, cross-stage conv input dim (stage s-1) must use the last
    selection of the previous stage, NOT the current layer's selection.
    """
    prev_stage = stage_idx - 1
    # Find the last selected layer that belongs to prev_stage
    prev_layers = sorted(
        k for k, s in plan["layer_stage_map"].items() if s == prev_stage
    )
    if prev_layers:
        return plan["layer_selections"][prev_layers[-1]]
    # Fallback: stem selection (for stage-0 → stage-1 when no stage-0 layers selected)
    return plan["context_selections"]["resnet_coupled:stem"]


def test_coupled_plan_cross_stage_output_uses_current_layer_sel(pool):
    """Cross-stage conv1 output dim (dim0) uses current layer's selection.
    Input dim (dim1) uses the PREVIOUS stage's last selection (constant G fix)."""
    spec = resnet_variant_spec("large", num_classes=NUM_CLASSES)
    _, plan = pool.assemble_with_plan_coupled(
        spec, block_selector=RandomSelector(seed=3)
    )

    param_sel = plan["param_selections"]

    cross_stage_convs = {
        "layer2.0.conv1.weight": 2,  # stage 1 (input from stage 0)
        "layer3.0.conv1.weight": 4,  # stage 2 (input from stage 1)
        "layer4.0.conv1.weight": 6,  # stage 3 (input from stage 2)
    }
    for key, layer_idx in cross_stage_convs.items():
        assert key in param_sel, f"Expected {key} in param_selections"
        sel = param_sel[key]
        stage_idx = plan["layer_stage_map"][layer_idx]
        stage_meta = plan["stage_metadata"][stage_idx]

        # Output dim (dim0): same as current layer selection
        assert sel[0] == plan["layer_selections"][layer_idx], (
            f"{key} output dim mismatch"
        )
        # Input dim (dim1): previous stage's last selection (DIFFERENT from dim0)
        expected_input_sel = _prev_stage_sel(plan, stage_idx)
        assert sel[1] == expected_input_sel, (
            f"{key} input dim should be prev stage sel {expected_input_sel}, "
            f"got {sel[1]}"
        )
        # The two dims must differ (different stage sizes → different block counts)
        assert len(sel[0]) != len(sel[1]) or sel[0] != sel[1], (
            f"{key}: cross-stage dims should use different selections"
        )

        # Output range correctness
        expected_out_ranges = _selected_base_slot_ranges(plan, layer_idx)
        assert len(expected_out_ranges) == stage_meta["local_block_count"]
        assert all(
            end - start == plan["current_G"] for start, end in expected_out_ranges
        )


def test_coupled_plan_downsample_cross_stage_dim_uses_prev_stage_sel(pool):
    """Downsample conv output uses current layer sel; input uses prev stage sel."""
    spec = resnet_variant_spec("large", num_classes=NUM_CLASSES)
    _, plan = pool.assemble_with_plan_coupled(
        spec, block_selector=RandomSelector(seed=9)
    )

    param_sel = plan["param_selections"]

    downsample_convs = {
        "layer2.0.downsample.0.weight": 2,
        "layer3.0.downsample.0.weight": 4,
        "layer4.0.downsample.0.weight": 6,
    }
    for key, layer_idx in downsample_convs.items():
        assert key in param_sel, f"Expected {key} in param_selections"
        sel = param_sel[key]
        stage_idx = plan["layer_stage_map"][layer_idx]
        stage_meta = plan["stage_metadata"][stage_idx]

        # Output (dim0): current layer selection
        assert sel[0] == plan["layer_selections"][layer_idx], (
            f"{key} output dim mismatch"
        )
        # Input (dim1): previous stage's last selection
        expected_input_sel = _prev_stage_sel(plan, stage_idx)
        assert sel[1] == expected_input_sel, (
            f"{key} input dim mismatch; expected prev stage sel"
        )

        # Output range sanity check
        expected_ranges = _selected_base_slot_ranges(plan, layer_idx)
        assert len(expected_ranges) == stage_meta["local_block_count"]
        assert all(end - start == plan["current_G"] for start, end in expected_ranges)
        assert expected_ranges == [
            stage_meta["block_to_base_slot_range"][block_idx] for block_idx in sel[0]
        ]


def test_coupled_plan_norm_tied_to_conv(pool):
    """Norm (in1/in2) selection equals corresponding conv output (dim0)."""
    spec = resnet_variant_spec("base", num_classes=NUM_CLASSES)
    _, plan = pool.assemble_with_plan_coupled(
        spec, block_selector=RandomSelector(seed=5)
    )

    param_sel = plan["param_selections"]

    # in1 selection must equal conv1 output dim (dim0)
    conv1_out_sel = param_sel["layer1.0.conv1.weight"][0]
    in1_sel = param_sel["layer1.0.in1.weight"][0]
    assert conv1_out_sel == in1_sel, (
        f"layer1.0 conv1 out_sel {conv1_out_sel} != in1 sel {in1_sel}"
    )

    # in2 selection must equal conv2 output dim (dim0)
    conv2_out_sel = param_sel["layer1.0.conv2.weight"][0]
    in2_sel = param_sel["layer1.0.in2.weight"][0]
    assert conv2_out_sel == in2_sel, (
        f"layer1.0 conv2 out_sel {conv2_out_sel} != in2 sel {in2_sel}"
    )

    # Downsample norm: tied to downsample conv output (dim0)
    key_ds_conv = "layer2.0.downsample.0.weight"
    key_ds_in_w = "layer2.0.downsample.1.weight"
    assert key_ds_conv in param_sel, f"Expected {key_ds_conv} in param_selections"
    assert key_ds_in_w in param_sel, f"Expected {key_ds_in_w} in param_selections"
    ds_conv_out = param_sel[key_ds_conv][0]
    ds_in_sel = param_sel[key_ds_in_w][0]
    assert ds_conv_out == ds_in_sel, (
        f"layer2.0 downsample conv out_sel {ds_conv_out} != norm sel {ds_in_sel}"
    )


# ───────────────────────────────────────────────────────────────────────────
# Test 2: Strict load + forward for multiple selectors and variants
# ───────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "selector_cls,selector_kwargs",
    [
        (RandomSelector, {"seed": 0}),
        (UniformSelector, {}),
        (BalancedSelector, {"seed": 0}),
    ],
)
@pytest.mark.parametrize("variant", ["tiny", "base", "large"])
def test_strict_load_forward_coupled(pool, selector_cls, selector_kwargs, variant):
    """assemble_with_plan_coupled → strict load → forward must succeed."""
    spec = resnet_variant_spec(variant, num_classes=NUM_CLASSES)
    blk_sel = selector_cls(**selector_kwargs)

    sub_sd, plan = pool.assemble_with_plan_coupled(spec, block_selector=blk_sel)

    sub_model = build_resnet_submodel(NUM_CLASSES, spec)

    # Strict load — raises RuntimeError on mismatch
    sub_model.load_state_dict(sub_sd, strict=True)

    # Forward pass
    dummy = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        out = sub_model(dummy)
    assert out.shape == (2, NUM_CLASSES), (
        f"Expected ({2}, {NUM_CLASSES}), got {out.shape}"
    )


# ───────────────────────────────────────────────────────────────────────────
# Test 3: Submit + aggregate roundtrip
# ───────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "selector_name,selector",
    [
        ("random", RandomSelector(seed=0)),
        ("uniform", UniformSelector()),
        ("balanced", BalancedSelector(seed=0)),
    ],
)
def test_submit_aggregate_roundtrip_sync(selector_name, selector):
    """assemble → sim-train → submit_with_plan → aggregate(sync) → forward."""
    schema = build_resnet_schema(num_classes=NUM_CLASSES)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)
    pool_local = ResNetBlockPoolWrapper.from_model(backbone, schema)
    dummy = torch.randn(2, 3, 32, 32)

    spec = resnet_variant_spec("base", num_classes=NUM_CLASSES)
    sub_sd, plan = pool_local.assemble_with_plan_coupled(spec, block_selector=selector)

    # Simulate local training: add tiny noise
    for key in sub_sd:
        if sub_sd[key].is_floating_point():
            sub_sd[key] = sub_sd[key] + torch.randn_like(sub_sd[key]) * 0.01

    pool_local.submit_with_plan(sub_sd, spec=spec, selection_plan=plan, weight=100.0)

    pool_local.aggregate(mode="sync")

    # After aggregate, all variants must be loadable and forwardable
    for variant in ["tiny", "base", "large"]:
        spec = resnet_variant_spec(variant, num_classes=NUM_CLASSES)
        sub_model = build_resnet_submodel(NUM_CLASSES, spec)
        sub_sd, _ = pool_local.assemble_with_plan_coupled(spec)
        sub_model.load_state_dict(sub_sd, strict=True)
        with torch.no_grad():
            out = sub_model(dummy)
        assert out.shape == (2, NUM_CLASSES), (
            f"After sync aggregate, {selector_name}/{variant} forward failed: shape={out.shape}"
        )


def test_submit_aggregate_roundtrip_async():
    """assemble → submit_with_plan → aggregate(async) → forward."""
    schema = build_resnet_schema(num_classes=NUM_CLASSES)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)
    pool_local = ResNetBlockPoolWrapper.from_model(backbone, schema)

    sel = RandomSelector(seed=1)
    spec = resnet_variant_spec("base", num_classes=NUM_CLASSES)

    for _ in range(5):
        sub_sd, plan = pool_local.assemble_with_plan_coupled(spec, block_selector=sel)
        for k in sub_sd:
            if sub_sd[k].is_floating_point():
                sub_sd[k] = sub_sd[k] + torch.randn_like(sub_sd[k]) * 0.01
        pool_local.submit_with_plan(sub_sd, spec=spec, selection_plan=plan, weight=50.0)

    pool_local.aggregate(mode="async", min_updates=3)

    sub_model = build_resnet_submodel(NUM_CLASSES, spec)
    sub_sd, _ = pool_local.assemble_with_plan_coupled(spec)
    sub_model.load_state_dict(sub_sd, strict=True)
    dummy = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        out = sub_model(dummy)
    assert out.shape == (2, NUM_CLASSES)


def test_submit_round_trip_with_mapping_table():
    """submit_with_plan should use layer_selections (server-authoritative) over param_selections."""
    block_size_G = 4
    schema = build_resnet_schema(num_classes=NUM_CLASSES, block_size_G=block_size_G)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)
    pool_local = ResNetBlockPoolWrapper.from_model(backbone, schema)
    spec = resnet_variant_spec(
        "base", num_classes=NUM_CLASSES, block_size_G=block_size_G
    )

    sub_sd, plan = pool_local.assemble_with_plan_coupled(
        spec, block_selector=RandomSelector(seed=11)
    )

    # Use an intra-stage param (same-stage conv2) to avoid cross-stage complexity.
    # layer1.0.conv2.weight is intra-stage (both dims = stage-0 channels).
    target_param = "layer1.0.conv2.weight"
    mapping = schema.param_map[target_param]
    assert mapping.layer_idx is not None
    stage_idx = plan["layer_stage_map"][mapping.layer_idx]
    stage_meta = plan["stage_metadata"][stage_idx]
    selected_blocks = plan["layer_selections"][mapping.layer_idx]

    expected_base_ranges = [
        stage_meta["block_to_base_slot_range"][block_idx]
        for block_idx in selected_blocks
    ]
    expected_pool_blocks = []
    for start, end in expected_base_ranges:
        expected_pool_blocks.extend(range(start // block_size_G, end // block_size_G))

    wrong_blocks = [
        (block_idx + 1) % stage_meta["n_g_blocks_total"]
        for block_idx in selected_blocks
    ]
    assert wrong_blocks != selected_blocks

    # Corrupt param_selections — submit_with_plan should ignore and use layer_selections
    plan["param_selections"][target_param] = [wrong_blocks, wrong_blocks, [0], [0]]

    update_value = 3.0
    updated_sd = {target_param: torch.full_like(sub_sd[target_param], update_value)}
    pool_local.submit_with_plan(updated_sd, spec=spec, selection_plan=plan, weight=1.0)

    agg_blocks = pool_local.pool._agg_buf[mapping.pool_type]
    expected_keys = {
        (mapping.layer_idx, out_idx, in_idx, 0, 0)
        for out_idx in expected_pool_blocks
        for in_idx in expected_pool_blocks
    }

    assert set(agg_blocks) == expected_keys
    for key in expected_keys:
        acc, wt, n_cont, first_round = agg_blocks[key]
        assert torch.all(acc == update_value)
        assert wt == 1.0
        assert n_cont == 1
        assert first_round == 0


# ───────────────────────────────────────────────────────────────────────────
# Test 4: eval path regression
# ───────────────────────────────────────────────────────────────────────────


def test_run_fmp_resnet_coupled_eval_uses_coupled_assemble_only(monkeypatch):
    """Eval for resnet_coupled must use coupled assembly and never plain assemble."""
    import torch
    from torch.utils.data import TensorDataset
    from fmp.fmp_train import FMPConfig, run_fmp

    assemble_calls = []
    coupled_calls = []

    original_assemble = ResNetBlockPoolWrapper.assemble
    original_coupled = ResNetBlockPoolWrapper.assemble_with_plan_coupled

    def spy_assemble(self, spec, block_selector=None, layer_selector=None):
        assemble_calls.append((spec.width_ratio, type(block_selector).__name__))
        return original_assemble(self, spec, block_selector, layer_selector)

    def spy_coupled(self, spec, block_selector=None, layer_selector=None):
        coupled_calls.append((spec.width_ratio, type(block_selector).__name__))
        return original_coupled(self, spec, block_selector, layer_selector)

    monkeypatch.setattr(ResNetBlockPoolWrapper, "assemble", spy_assemble)
    monkeypatch.setattr(
        ResNetBlockPoolWrapper, "assemble_with_plan_coupled", spy_coupled
    )

    train_ds = TensorDataset(
        torch.randn(40, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (40,)),
    )
    test_ds = TensorDataset(
        torch.randn(20, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (20,)),
    )
    partition = [list(range(i * 5, (i + 1) * 5)) for i in range(8)]

    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=8,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=42,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        # random selector: after training, eval MUST use coupled-prefix, not plain prefix
        block_selector="random",
        device_types=[
            {"variant": "tiny", "proportion": 0.5},
            {"variant": "large", "proportion": 0.5},
        ],
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=partition,
    )

    assert len(history) == 1
    assert assemble_calls == []
    prefix_eval_calls = [call for call in coupled_calls if call[1] == "PrefixSelector"]
    assert prefix_eval_calls == [(0.25, "PrefixSelector"), (1.0, "PrefixSelector")]

    row = history[0]
    # Both variants must be evaluated; verify keys exist and values are finite
    for variant in ["tiny", "large"]:
        assert f"acc_{variant}" in row
        assert 0.0 <= row[f"acc_{variant}"] <= 1.0, (
            f"acc_{variant}={row[f'acc_{variant}']} out of [0,1]"
        )


def test_run_fmp_adapt_g_s1_injects_importance_before_selection(monkeypatch):
    import torch
    from torch.utils.data import TensorDataset
    import fmp.fmp_resnet as fmp_resnet_mod
    from fmp.fmp_train import FMPConfig, run_fmp

    events = []

    original_set_importance = fmp_resnet_mod.set_adaptive_g_importance
    original_select = AdaptiveGNormSelectorS1.select

    def spy_set_importance(pool_wrapper, selector, context_prefix="resnet_coupled"):
        events.append("importance")
        return original_set_importance(pool_wrapper, selector, context_prefix)

    def spy_select(self, n_want, n_total, context=None):
        if context and context.startswith("resnet_coupled:"):
            events.append(("select", context, "importance" in events))
        return original_select(self, n_want, n_total, context)

    monkeypatch.setattr(fmp_resnet_mod, "set_adaptive_g_importance", spy_set_importance)
    monkeypatch.setattr(AdaptiveGNormSelectorS1, "select", spy_select)

    train_ds = TensorDataset(
        torch.randn(40, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (40,)),
    )
    test_ds = TensorDataset(
        torch.randn(20, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (20,)),
    )
    partition = [list(range(i * 5, (i + 1) * 5)) for i in range(8)]

    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=8,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=7,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="adapt_g_s1",
        block_size_G=16,
        device_types=[
            {"variant": "tiny", "proportion": 0.5},
            {"variant": "large", "proportion": 0.5},
        ],
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=partition,
    )

    assert len(history) == 1
    assert "importance" in events
    first_select = next(event for event in events if isinstance(event, tuple))
    assert first_select[2] is True


def test_run_fmp_adapt_g_s1_eval_uses_adaptive_selector_not_prefix(monkeypatch):
    import torch
    from torch.utils.data import TensorDataset
    from fmp.fmp_train import FMPConfig, run_fmp

    coupled_calls = []
    original_coupled = ResNetBlockPoolWrapper.assemble_with_plan_coupled

    def spy_coupled(self, spec, block_selector=None, layer_selector=None):
        coupled_calls.append((spec.width_ratio, type(block_selector).__name__))
        return original_coupled(self, spec, block_selector, layer_selector)

    monkeypatch.setattr(
        ResNetBlockPoolWrapper, "assemble_with_plan_coupled", spy_coupled
    )

    train_ds = TensorDataset(
        torch.randn(40, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (40,)),
    )
    test_ds = TensorDataset(
        torch.randn(20, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (20,)),
    )
    partition = [list(range(i * 5, (i + 1) * 5)) for i in range(8)]

    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=8,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=9,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="adapt_g_s1",
        block_size_G=16,
        device_types=[
            {"variant": "tiny", "proportion": 0.5},
            {"variant": "large", "proportion": 0.5},
        ],
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=partition,
    )

    assert len(history) == 1
    eval_calls = coupled_calls[-2:]
    assert eval_calls == [
        (0.25, "AdaptiveGNormSelectorS1"),
        (1.0, "AdaptiveGNormSelectorS1"),
    ]


def test_run_fmp_norm_topk_eval_uses_fixed_selector_not_prefix(monkeypatch):
    import torch
    from torch.utils.data import TensorDataset
    from fmp.fmp_train import FMPConfig, run_fmp

    coupled_calls = []
    original_coupled = ResNetBlockPoolWrapper.assemble_with_plan_coupled

    def spy_coupled(self, spec, block_selector=None, layer_selector=None):
        coupled_calls.append((spec.width_ratio, type(block_selector).__name__))
        return original_coupled(self, spec, block_selector, layer_selector)

    monkeypatch.setattr(
        ResNetBlockPoolWrapper, "assemble_with_plan_coupled", spy_coupled
    )

    train_ds = TensorDataset(
        torch.randn(40, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (40,)),
    )
    test_ds = TensorDataset(
        torch.randn(20, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (20,)),
    )
    partition = [list(range(i * 5, (i + 1) * 5)) for i in range(8)]

    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=8,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=11,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="norm_topk",
        distill_scheme_b=True,
        block_size_G=16,
        device_types=[
            {
                "variant": "w1",
                "width_ratio": 0.25,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 0.5,
            },
            {
                "variant": "w4",
                "width_ratio": 1.0,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 0.5,
            },
        ],
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=partition,
    )

    assert len(history) == 1
    eval_calls = coupled_calls[-2:]
    assert eval_calls == [
        (0.25, "FixedImportanceSelector"),
        (1.0, "FixedImportanceSelector"),
    ]


def test_adaptive_g_selector_uses_context_current_g_for_mapping_ranges():
    schema = build_resnet_schema(num_classes=NUM_CLASSES, block_size_G=1)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)
    pool_local = ResNetBlockPoolWrapper.from_model(backbone, schema)
    selector = AdaptiveGNormSelectorS1(
        init_current_G=4,
        min_current_G=4,
        max_current_G=4,
    )
    strong_first_group = [8.0] * 4 + [1.0] * 60
    selector.set_block_importance("resnet_coupled:stem", strong_first_group)
    selector.set_block_importance("resnet_coupled:head", strong_first_group)
    for layer_idx in range(schema.n_layers):
        selector.set_block_importance(
            f"resnet_coupled:layer{layer_idx}",
            strong_first_group,
        )

    spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES, block_size_G=1)
    _, plan = pool_local.assemble_with_plan_coupled(spec, block_selector=selector)

    layer_meta = plan["context_metadata"]["resnet_coupled:layer0"]
    assert layer_meta["current_G"] == 4
    assert layer_meta["local_block_count"] == 4
    assert plan["layer_selections"][0] == [0, 1, 2, 3]
    assert layer_meta["block_to_base_slot_range"][0] == (0, 4)
    assert layer_meta["block_to_base_slot_range"][3] == (12, 16)


def test_adaptive_g_submit_maps_cleanly_when_current_g_is_finer_than_configured_g():
    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        block_selector="adapt_g_s1",
        block_size_G=16,
    )
    pool_local = _build_pool(cfg)
    pool_local = cast(ResNetBlockPoolWrapper, pool_local)
    selector = AdaptiveGNormSelectorS1(
        init_current_G=2,
        min_current_G=2,
        max_current_G=2,
    )
    strong_first_groups = [8.0] * 16 + [1.0] * 48
    selector.set_block_importance("resnet_coupled:stem", strong_first_groups)
    selector.set_block_importance("resnet_coupled:head", strong_first_groups)
    for layer_idx in range(pool_local.pool.schema.n_layers):
        selector.set_block_importance(
            f"resnet_coupled:layer{layer_idx}",
            strong_first_groups,
        )

    spec = resnet_variant_spec("tiny", num_classes=NUM_CLASSES, block_size_G=16)
    sub_sd, plan = pool_local.assemble_with_plan_coupled(spec, block_selector=selector)

    target_param = "layer1.0.conv1.weight"
    update_value = 5.0
    updated_sd = {target_param: torch.full_like(sub_sd[target_param], update_value)}
    pool_local.submit_with_plan(updated_sd, spec=spec, selection_plan=plan, weight=1.0)

    mapping = pool_local.pool.schema.param_map[target_param]
    agg_blocks = pool_local.pool._agg_buf[mapping.pool_type]
    expected_hidden = list(range(16))
    expected_keys = {
        (mapping.layer_idx, out_idx, in_idx, 0, 0)
        for out_idx in expected_hidden
        for in_idx in expected_hidden
    }

    assert plan["context_metadata"]["resnet_coupled:layer0"]["current_G"] == 2
    assert plan["param_selections"][target_param][0] == expected_hidden
    assert plan["param_selections"][target_param][1] == expected_hidden
    assert set(agg_blocks) == expected_keys
