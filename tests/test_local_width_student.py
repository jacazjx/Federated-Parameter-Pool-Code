from __future__ import annotations

from collections import Counter
import math
import sys
from pathlib import Path
from typing import Any, cast

import torch
import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from fmp.distill import (
    compute_student_channel_indices,
    compute_student_channel_indices_from_importance,
    get_local_width_student_variants,
    sample_local_width_student_variant,
    student_forward_through_teacher,
)
from fmp.fmp_train import _project_importance_snapshot_to_client_teacher
from fmp.fmp_resnet import (
    ResNetBlockPoolWrapper,
    _vectorized_normalized_block_l2_scores,
    build_resnet_schema,
    build_resnet_submodel,
    resnet_variant_spec,
    set_fixed_selector_importance,
)
from fmp.module_pool import FixedImportanceSelector


def _teacher_for(variant: str, *, block_size_G: int) -> torch.nn.Module:
    teacher_spec = resnet_variant_spec(
        variant, num_classes=10, block_size_G=block_size_G
    )
    return build_resnet_submodel(10, teacher_spec, block_size_G=block_size_G)


def _selection_to_channel_indices(
    context_meta: dict[str, Any], selection: list[int]
) -> torch.Tensor:
    channels: list[int] = []
    for block_idx in selection:
        start, end = context_meta["block_to_base_slot_range"][block_idx]
        channels.extend(range(start, end))
    return torch.tensor(channels, dtype=torch.long)


def _reference_plan_and_snapshot(
    teacher: torch.nn.Module,
    student_variant: str,
    *,
    block_size_G: int,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    selector = FixedImportanceSelector()
    schema = build_resnet_schema(num_classes=10, block_size_G=block_size_G)
    pool = ResNetBlockPoolWrapper.from_model(teacher, schema)
    set_fixed_selector_importance(pool, selector)

    student_spec = resnet_variant_spec(
        student_variant, num_classes=10, block_size_G=block_size_G
    )
    _, selection_plan = pool.assemble_with_plan_coupled(
        student_spec, block_selector=selector
    )

    ref_plan: dict[str, Any] = {
        "stem": _selection_to_channel_indices(
            selection_plan["context_metadata"]["resnet_coupled:stem"],
            selection_plan["context_selections"]["resnet_coupled:stem"],
        ),
        "head": None,
        "layers": {},
        "stage_depths": list(student_spec.resnet_stage_depths),
    }
    for flat_idx, selection in selection_plan["layer_selections"].items():
        ref_plan["layers"][flat_idx] = _selection_to_channel_indices(
            selection_plan["context_metadata"][f"resnet_coupled:layer{flat_idx}"],
            selection,
        )

    stage_offset = 0
    last_student_flat_idx = 0
    teacher_depths = cast(list[int], getattr(teacher, "stage_depths"))
    for teacher_depth, student_depth in zip(
        teacher_depths, student_spec.resnet_stage_depths
    ):
        if student_depth > 0:
            last_student_flat_idx = stage_offset + student_depth - 1
        stage_offset += teacher_depth
    ref_plan["head"] = ref_plan["layers"][last_student_flat_idx].clone()
    return ref_plan, selector.state_dict()["importance"]


def _reference_normalized_block_l2_scores(
    blocks: list[torch.Tensor],
) -> torch.Tensor:
    return torch.tensor(
        [block.float().norm() / math.sqrt(max(block.numel(), 1)) for block in blocks],
        dtype=torch.float32,
    )


def test_legal_width_student_variants_for_w_group() -> None:
    assert get_local_width_student_variants("w4") == ["w1", "w2", "w3"]
    assert get_local_width_student_variants("w3") == ["w1", "w2"]
    assert get_local_width_student_variants("w2") == ["w1"]
    assert get_local_width_student_variants("w1") == []


def test_legal_width_student_variants_for_legacy_width_aliases() -> None:
    assert get_local_width_student_variants("large") == ["tiny", "small", "base"]
    assert get_local_width_student_variants("base") == ["tiny", "small"]
    assert get_local_width_student_variants("small") == ["tiny"]
    assert get_local_width_student_variants("tiny") == []


def test_legal_width_student_variants_for_wd_group() -> None:
    assert get_local_width_student_variants("wd4") == ["wd1", "wd2", "wd3"]
    assert get_local_width_student_variants("wd3") == ["wd1"]
    assert get_local_width_student_variants("wd2") == ["wd1"]
    assert get_local_width_student_variants("wd1") == []


def test_d_group_has_no_width_student_variants() -> None:
    assert get_local_width_student_variants("d1") == []
    assert get_local_width_student_variants("d4") == []


def test_sampling_is_uniform_over_legal_width_students() -> None:
    g = torch.Generator().manual_seed(123)
    draws = [sample_local_width_student_variant("w4", generator=g) for _ in range(600)]
    counts = Counter(draws)

    assert set(counts) == {"w1", "w2", "w3"}
    for variant in ["w1", "w2", "w3"]:
        assert 150 <= counts[variant] <= 250


def test_sampling_returns_none_when_no_width_student_exists() -> None:
    g = torch.Generator().manual_seed(123)

    assert sample_local_width_student_variant("w1", generator=g) is None
    assert sample_local_width_student_variant("wd1", generator=g) is None
    assert sample_local_width_student_variant("d3", generator=g) is None


def test_compute_student_channel_indices_from_w4_teacher() -> None:
    """compute_student_channel_indices should return a coupled view plan.

    The plan must expose independent selections for stem, head, and each flat
    BasicBlock context, rather than one shared selection per stage.
    """
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    indices = compute_student_channel_indices(teacher, "w2", block_size_G=16)
    student_spec = resnet_variant_spec("w2", num_classes=10, block_size_G=16)

    assert indices is not None, "w2 < w4 so indices should be returned"
    assert set(indices) == {"stem", "head", "layers", "stage_depths"}
    assert indices["stage_depths"] == student_spec.resnet_stage_depths
    assert set(indices["layers"]) == set(range(8))
    # w2 has half the channels of w4 in each stage
    assert indices["stem"].shape[0] == student_spec.resnet_stage_channels[0]
    assert indices["head"].shape[0] == student_spec.resnet_stage_channels[-1]
    for flat_idx in range(8):
        stage_idx = flat_idx // 2
        assert (
            indices["layers"][flat_idx].shape[0]
            == student_spec.resnet_stage_channels[stage_idx]
        )


def test_compute_student_channel_indices_from_wd3_teacher() -> None:
    """compute_student_channel_indices for WD group: wd1 student from wd3 teacher."""
    teacher_spec = resnet_variant_spec("wd3", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    indices = compute_student_channel_indices(teacher, "wd1", block_size_G=16)

    assert indices is not None, "wd1 < wd3 so indices should be returned"
    assert set(indices) == {"stem", "head", "layers", "stage_depths"}
    student_spec = resnet_variant_spec("wd1", num_classes=10, block_size_G=16)
    assert indices["stage_depths"] == student_spec.resnet_stage_depths
    assert indices["stem"].shape[0] == student_spec.resnet_stage_channels[0]
    assert indices["head"].shape[0] == student_spec.resnet_stage_channels[-1]
    total_layers = sum(teacher.stage_depths)
    assert set(indices["layers"]) == set(range(total_layers))
    stage_edges = []
    acc = 0
    for depth in teacher.stage_depths:
        acc += depth
        stage_edges.append(acc)
    for flat_idx in range(total_layers):
        stage_idx = next(i for i, edge in enumerate(stage_edges) if flat_idx < edge)
        assert (
            indices["layers"][flat_idx].shape[0]
            == student_spec.resnet_stage_channels[stage_idx]
        )


def test_compute_student_channel_indices_rejects_student_deeper_than_teacher() -> None:
    teacher_spec = resnet_variant_spec("wd3", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    with pytest.raises(ValueError, match="exceeds teacher depth"):
        compute_student_channel_indices(teacher, "wd2", block_size_G=16)


def test_compute_student_channel_indices_aligns_head_with_last_student_layer() -> None:
    teacher_spec = resnet_variant_spec("wd4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    indices = compute_student_channel_indices(teacher, "wd2", block_size_G=16)

    assert indices is not None
    assert indices["stage_depths"] == [2, 2, 1, 1]
    assert torch.equal(indices["head"], indices["layers"][6])


def test_compute_student_channel_indices_from_importance_matches_reference_g1() -> None:
    teacher = _teacher_for("w4", block_size_G=1)
    ref_plan, snapshot = _reference_plan_and_snapshot(
        teacher,
        "w1",
        block_size_G=1,
    )

    plan = compute_student_channel_indices_from_importance(
        teacher,
        "w1",
        block_size_G=1,
        importance_snapshot=snapshot,
    )

    assert plan is not None
    assert torch.equal(plan["stem"], ref_plan["stem"])
    assert torch.equal(plan["head"], ref_plan["head"])
    assert plan["stage_depths"] == ref_plan["stage_depths"]
    for flat_idx in ref_plan["layers"]:
        assert torch.equal(plan["layers"][flat_idx], ref_plan["layers"][flat_idx])


def test_compute_student_channel_indices_from_importance_matches_reference_g16() -> (
    None
):
    teacher = _teacher_for("w4", block_size_G=16)
    ref_plan, snapshot = _reference_plan_and_snapshot(
        teacher,
        "w1",
        block_size_G=16,
    )

    plan = compute_student_channel_indices_from_importance(
        teacher,
        "w1",
        block_size_G=16,
        importance_snapshot=snapshot,
    )

    assert plan is not None
    assert torch.equal(plan["stem"], ref_plan["stem"])
    assert torch.equal(plan["head"], ref_plan["head"])
    assert plan["stage_depths"] == ref_plan["stage_depths"]
    for flat_idx in ref_plan["layers"]:
        assert torch.equal(plan["layers"][flat_idx], ref_plan["layers"][flat_idx])


def test_projected_local_importance_snapshot_matches_w3_local_width() -> None:
    teacher = _teacher_for("w4", block_size_G=16)
    selector = FixedImportanceSelector()
    schema = build_resnet_schema(num_classes=10, block_size_G=16)
    pool = ResNetBlockPoolWrapper.from_model(teacher, schema)
    set_fixed_selector_importance(pool, selector)

    client_spec = resnet_variant_spec("w3", num_classes=10, block_size_G=16)
    _, selection_plan = pool.assemble_with_plan_coupled(
        client_spec,
        block_selector=selector,
    )

    projected = _project_importance_snapshot_to_client_teacher(selector, selection_plan)

    assert len(projected["resnet_coupled:stem"]) == 3
    for flat_idx in range(sum(client_spec.resnet_stage_depths)):
        stage_idx = flat_idx // 2
        expected_groups = client_spec.resnet_stage_channels[stage_idx] // 16
        assert len(projected[f"resnet_coupled:layer{flat_idx}"]) == expected_groups


def test_compute_student_channel_indices_from_importance_rejects_missing_context() -> (
    None
):
    teacher = _teacher_for("w4", block_size_G=1)
    _, snapshot = _reference_plan_and_snapshot(
        teacher,
        "w1",
        block_size_G=1,
    )
    snapshot.pop("resnet_coupled:layer0")

    with pytest.raises(
        ValueError, match="missing importance context: resnet_coupled:layer0"
    ):
        compute_student_channel_indices_from_importance(
            teacher,
            "w1",
            block_size_G=1,
            importance_snapshot=snapshot,
        )


def test_compute_student_channel_indices_from_importance_rejects_wrong_length() -> None:
    teacher = _teacher_for("w4", block_size_G=1)
    _, snapshot = _reference_plan_and_snapshot(
        teacher,
        "w1",
        block_size_G=1,
    )
    snapshot["resnet_coupled:stem"] = snapshot["resnet_coupled:stem"][:-1]

    with pytest.raises(
        ValueError,
        match=r"importance context 'resnet_coupled:stem' length mismatch: expected 64, got 63",
    ):
        compute_student_channel_indices_from_importance(
            teacher,
            "w1",
            block_size_G=1,
            importance_snapshot=snapshot,
        )


def test_compute_student_channel_indices_returns_none_when_no_width_reduction() -> None:
    """When teacher is w1 (smallest), no narrower student exists → returns None."""
    teacher_spec = resnet_variant_spec("w1", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    indices = compute_student_channel_indices(teacher, "w1", block_size_G=16)

    assert indices is None, "same-width student should yield None"


def test_student_forward_through_teacher_produces_logits() -> None:
    """student_forward_through_teacher should return valid logits (B, C) from
    shared teacher parameters using channel indices."""
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    indices = compute_student_channel_indices(teacher, "w2", block_size_G=16)
    assert indices is not None

    x = torch.randn(2, 3, 32, 32)
    logits = student_forward_through_teacher(teacher, x, indices)

    assert logits.shape == (2, 10), f"Expected (2, 10) but got {logits.shape}"
    assert logits.requires_grad, "Output should be differentiable"


def test_compute_student_channel_indices_selects_per_layer_independently() -> None:
    """Each BasicBlock gets its own independent importance-based selection,
    not a single shared selection per stage."""
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    # Manipulate layer1's two blocks to have different dominant channel groups.
    # Block 0: boost channels 0-15 (group 0)
    # Block 1: boost channels 48-63 (group 3)
    with torch.no_grad():
        teacher.layer1[0].conv1.weight[:16] *= 100.0
        teacher.layer1[1].conv1.weight[48:64] *= 100.0

    indices = compute_student_channel_indices(teacher, "w2", block_size_G=16)

    assert indices is not None
    # w2 selects 2 of 4 channel groups in stage 1.
    # Layer 0 should include group 0 (boosted). Layer 1 should include group 3.
    layer0_groups = set(indices["layers"][0].tolist()[::16])  # first channel of each G
    layer1_groups = set(indices["layers"][1].tolist()[::16])
    assert 0 in layer0_groups, "Layer 0 should select boosted group 0"
    assert 48 in layer1_groups, "Layer 1 should select boosted group 3"
    # They should differ since different groups were boosted
    assert layer0_groups != layer1_groups, "Layers should have independent selections"


def test_student_forward_through_teacher_routes_gradients_to_selected_teacher_slices() -> (
    None
):
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)
    teacher.train()

    view_plan = {
        "stem": torch.arange(0, 32, dtype=torch.long),
        "head": torch.arange(0, 256, dtype=torch.long),
        "stage_depths": [2, 2, 2, 2],
        "layers": {
            0: torch.arange(32, 64, dtype=torch.long),
            1: torch.arange(32, 64, dtype=torch.long),
            2: torch.arange(0, 64, dtype=torch.long),
            3: torch.arange(0, 64, dtype=torch.long),
            4: torch.arange(0, 128, dtype=torch.long),
            5: torch.arange(0, 128, dtype=torch.long),
            6: torch.arange(0, 256, dtype=torch.long),
            7: torch.arange(0, 256, dtype=torch.long),
        },
    }

    x = torch.randn(4, 3, 32, 32)
    logits = student_forward_through_teacher(teacher, x, view_plan)
    logits.sum().backward()

    layer1 = cast(torch.nn.Sequential, getattr(teacher, "layer1"))
    block0 = cast(Any, layer1[0])
    layer0_grad = block0.conv1.weight.grad
    assert layer0_grad is not None
    assert layer0_grad[32:64, 0:32].abs().sum().item() > 0.0
    assert layer0_grad[:32, :32].abs().sum().item() == 0.0

    fc_grad = teacher.fc.weight.grad
    assert fc_grad is not None
    assert fc_grad[:, :256].abs().sum().item() > 0.0
    assert fc_grad[:, 256:512].abs().sum().item() == 0.0


def test_student_forward_through_teacher_uses_previous_context_transitions() -> None:
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)
    teacher.train()

    view_plan = {
        "stem": torch.arange(0, 16, dtype=torch.long),
        "head": torch.arange(0, 256, dtype=torch.long),
        "stage_depths": [2, 2, 2, 2],
        "layers": {
            0: torch.arange(16, 32, dtype=torch.long),
            1: torch.arange(32, 48, dtype=torch.long),
            2: torch.arange(0, 64, dtype=torch.long),
            3: torch.arange(0, 64, dtype=torch.long),
            4: torch.arange(0, 128, dtype=torch.long),
            5: torch.arange(0, 128, dtype=torch.long),
            6: torch.arange(0, 256, dtype=torch.long),
            7: torch.arange(0, 256, dtype=torch.long),
        },
    }

    x = torch.randn(4, 3, 32, 32)
    logits = student_forward_through_teacher(teacher, x, view_plan)
    logits.sum().backward()

    layer1 = cast(torch.nn.Sequential, getattr(teacher, "layer1"))
    block0 = cast(Any, layer1[0])
    block1 = cast(Any, layer1[1])

    block0_grad = block0.conv1.weight.grad
    assert block0_grad is not None
    assert block0_grad[16:32, 0:16].abs().sum().item() > 0.0
    assert block0_grad[16:32, 16:32].abs().sum().item() == 0.0

    block1_grad = block1.conv1.weight.grad
    assert block1_grad is not None
    assert block1_grad[32:48, 16:32].abs().sum().item() > 0.0
    assert block1_grad[32:48, 32:48].abs().sum().item() == 0.0


def test_student_forward_through_teacher_skips_flat_indices_for_early_exit() -> None:
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    class RecordingDict(dict[int, torch.Tensor]):
        def __init__(self, data: dict[int, torch.Tensor]) -> None:
            super().__init__(data)
            self.accessed: list[int] = []

        def __getitem__(self, key: int) -> torch.Tensor:
            self.accessed.append(key)
            return super().__getitem__(key)

    layer_indices = RecordingDict(
        {
            0: torch.arange(64, dtype=torch.long),
            1: torch.arange(64, dtype=torch.long),
            2: torch.arange(128, dtype=torch.long),
            3: torch.arange(128, dtype=torch.long),
            4: torch.arange(256, dtype=torch.long),
            5: torch.arange(256, dtype=torch.long),
            6: torch.arange(512, dtype=torch.long),
            7: torch.arange(512, dtype=torch.long),
        }
    )
    view_plan = {
        "stem": torch.arange(64, dtype=torch.long),
        "head": torch.arange(512, dtype=torch.long),
        "stage_depths": [2, 2, 2, 2],
        "layers": layer_indices,
    }

    logits = student_forward_through_teacher(
        teacher,
        torch.randn(2, 3, 32, 32),
        view_plan,
        early_exit_depths={0: 1},
    )

    assert logits.shape == (2, 10)
    assert layer_indices.accessed == [0, 2, 3, 4, 5, 6, 7]


def test_student_forward_through_teacher_uses_last_executed_stage_for_fc_under_early_exit() -> (
    None
):
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)
    teacher.train()

    view_plan = {
        "stem": torch.arange(0, 64, dtype=torch.long),
        "head": torch.arange(0, 256, dtype=torch.long),
        "stage_depths": [2, 2, 2, 2],
        "layers": {
            0: torch.arange(0, 64, dtype=torch.long),
            1: torch.arange(0, 64, dtype=torch.long),
            2: torch.arange(0, 128, dtype=torch.long),
            3: torch.arange(0, 128, dtype=torch.long),
            4: torch.arange(0, 256, dtype=torch.long),
            5: torch.arange(0, 256, dtype=torch.long),
            6: torch.arange(256, 512, dtype=torch.long),
            7: torch.arange(0, 256, dtype=torch.long),
        },
    }

    logits = student_forward_through_teacher(
        teacher,
        torch.randn(4, 3, 32, 32),
        view_plan,
        early_exit_depths={3: 1},
    )
    logits.sum().backward()

    fc_grad = teacher.fc.weight.grad
    assert fc_grad is not None
    assert fc_grad[:, 256:512].abs().sum().item() > 0.0
    assert fc_grad[:, 0:256].abs().sum().item() == 0.0


def test_student_forward_through_teacher_uses_previous_stage_for_cross_stage_transition() -> (
    None
):
    teacher_spec = resnet_variant_spec("w4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)
    teacher.train()

    view_plan = {
        "stem": torch.arange(0, 16, dtype=torch.long),
        "head": torch.arange(0, 256, dtype=torch.long),
        "stage_depths": [2, 2, 2, 2],
        "layers": {
            0: torch.arange(16, 32, dtype=torch.long),
            1: torch.arange(32, 48, dtype=torch.long),
            2: torch.arange(64, 96, dtype=torch.long),
            3: torch.arange(96, 128, dtype=torch.long),
            4: torch.arange(0, 128, dtype=torch.long),
            5: torch.arange(0, 128, dtype=torch.long),
            6: torch.arange(0, 256, dtype=torch.long),
            7: torch.arange(0, 256, dtype=torch.long),
        },
    }

    logits = student_forward_through_teacher(
        teacher,
        torch.randn(4, 3, 32, 32),
        view_plan,
    )
    logits.sum().backward()

    layer2 = cast(torch.nn.Sequential, getattr(teacher, "layer2"))
    block0 = cast(Any, layer2[0])

    cross_grad = block0.conv1.weight.grad
    assert cross_grad is not None
    assert cross_grad[64:96, 32:48].abs().sum().item() > 0.0
    assert cross_grad[64:96, 64:80].abs().sum().item() == 0.0

    ds_conv = cast(Any, block0.downsample[0])
    ds_grad = ds_conv.weight.grad
    assert ds_grad is not None
    assert ds_grad[64:96, 32:48].abs().sum().item() > 0.0
    assert ds_grad[64:96, 64:80].abs().sum().item() == 0.0


def test_student_forward_through_teacher_respects_student_stage_depths() -> None:
    teacher_spec = resnet_variant_spec("wd4", num_classes=10, block_size_G=16)
    teacher = build_resnet_submodel(10, teacher_spec, block_size_G=16)

    class RecordingDict(dict[int, torch.Tensor]):
        def __init__(self, data: dict[int, torch.Tensor]) -> None:
            super().__init__(data)
            self.accessed: list[int] = []

        def __getitem__(self, key: int) -> torch.Tensor:
            self.accessed.append(key)
            return super().__getitem__(key)

    layer_indices = RecordingDict(
        {
            flat_idx: torch.arange(
                teacher.stage_channels[flat_idx // 2], dtype=torch.long
            )
            for flat_idx in range(8)
        }
    )
    view_plan = {
        "stem": torch.arange(teacher.stage_channels[0], dtype=torch.long),
        "head": torch.arange(teacher.stage_channels[-1], dtype=torch.long),
        "stage_depths": [1, 1, 1, 1],
        "layers": layer_indices,
    }

    logits = student_forward_through_teacher(
        teacher,
        torch.randn(2, 3, 32, 32),
        view_plan,
    )

    assert logits.shape == (2, 10)
    assert layer_indices.accessed == [0, 2, 4, 6]


def test_vectorized_block_importance_matches_reference_scores() -> None:
    teacher = _teacher_for("w4", block_size_G=16)
    schema = build_resnet_schema(num_classes=10, block_size_G=16)
    pool = ResNetBlockPoolWrapper.from_model(teacher, schema).pool

    conv_blocks = list(pool.pools["s1_conv1_same_w"].values())[:4]
    norm_blocks = list(pool.pools["s1_in1_w"].values())[:4]

    conv_ref = _reference_normalized_block_l2_scores(conv_blocks)
    norm_ref = _reference_normalized_block_l2_scores(norm_blocks)

    conv_scores = _vectorized_normalized_block_l2_scores(conv_blocks)
    norm_scores = _vectorized_normalized_block_l2_scores(norm_blocks)

    assert torch.allclose(conv_scores.cpu(), conv_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(norm_scores.cpu(), norm_ref, atol=1e-6, rtol=1e-6)

    if torch.cuda.is_available():
        conv_cuda_scores = _vectorized_normalized_block_l2_scores(
            [block.cuda() for block in conv_blocks]
        )
        norm_cuda_scores = _vectorized_normalized_block_l2_scores(
            [block.cuda() for block in norm_blocks]
        )

        assert conv_cuda_scores.is_cuda
        assert norm_cuda_scores.is_cuda
        assert torch.allclose(conv_cuda_scores.cpu(), conv_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(norm_cuda_scores.cpu(), norm_ref, atol=1e-6, rtol=1e-6)
