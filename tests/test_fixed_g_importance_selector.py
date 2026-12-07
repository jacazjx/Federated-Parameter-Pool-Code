from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from fmp.module_pool import FixedImportanceSelector
from fmp.fmp_resnet import (
    ResNetBlockPoolWrapper,
    build_resnet_backbone,
    build_resnet_schema,
    resnet_variant_spec,
    set_fixed_selector_importance,
)


def test_fixed_selector_returns_topk_by_importance() -> None:
    sel = FixedImportanceSelector()
    sel.set_block_importance("ctx", [0.1, 4.0, 2.0, 3.0])

    assert sel.select(2, 4, context="ctx") == [1, 3]


def test_fixed_selector_breaks_ties_by_lower_index() -> None:
    sel = FixedImportanceSelector()
    sel.set_block_importance("ctx", [1.0, 5.0, 5.0, 4.0])

    assert sel.select(2, 4, context="ctx") == [1, 2]


def test_fixed_selector_falls_back_to_prefix_without_scores() -> None:
    sel = FixedImportanceSelector()

    assert sel.select(3, 5, context="missing") == [0, 1, 2]


def test_fixed_selector_state_dict_round_trip_has_no_adaptive_state() -> None:
    sel = FixedImportanceSelector()
    sel.set_block_importance("ctx", [0.5, 1.5, 3.0, 2.0])

    sd = sel.state_dict()

    assert "current_G" not in sd

    restored = FixedImportanceSelector()
    restored.load_state_dict(sd)

    assert restored.select(2, 4, context="ctx") == [2, 3]


@pytest.fixture(scope="module")
def scored_resnet_pool():
    schema = build_resnet_schema(num_classes=10, block_size_G=16)
    backbone = build_resnet_backbone(num_classes=10)
    with torch.no_grad():
        for parameter in backbone.parameters():
            parameter.zero_()
        for norm in backbone.modules():
            if isinstance(norm, torch.nn.BatchNorm2d):
                norm.weight[3 * norm.num_features // 4 :].fill_(1)
        backbone.fc.weight[:, 3 * backbone.fc.in_features // 4 :].fill_(1)
    pool = ResNetBlockPoolWrapper.from_model(backbone, schema)
    sel = FixedImportanceSelector(smoothing="norm_clip", smoothing_params={"clip_ratio": 0.5})
    set_fixed_selector_importance(pool, sel)
    return pool, sel, backbone.state_dict()


@pytest.mark.parametrize(("variant", "width_ratio", "blocks"), [
    ("w1", 0.25, [3]), ("w4", 1.0, [0, 1, 2, 3]),
])
def test_resnet_fixed_selector_registers_one_score_per_schema_block(
    scored_resnet_pool, variant, width_ratio, blocks,
) -> None:
    pool, sel, backbone = scored_resnet_pool
    spec = resnet_variant_spec(variant, num_classes=10, block_size_G=16)
    assert spec.width_ratio == width_ratio
    subnet, plan = pool.assemble_with_plan_coupled(spec, block_selector=sel)
    scores = sel.state_dict()["importance"]
    context_stage = {f"resnet_coupled:layer{i}": i // 2 for i in range(8)}
    context_stage.update({"resnet_coupled:stem": 0, "resnet_coupled:head": 3})

    assert set(scores) == set(plan["context_selections"]) == set(context_stage)
    for context, stage in context_stage.items():
        metadata = plan["context_metadata"][context]
        assert len(scores[context]) == metadata["n_g_blocks_total"] == 4
        assert plan["context_selections"][context] == blocks
        block_width = 16 * 2 ** stage
        assert [metadata["block_to_base_slot_range"][idx] for idx in blocks] == [
            (idx * block_width, (idx + 1) * block_width) for idx in blocks
        ]

    offset = 64 - spec.resnet_stage_channels[0]
    assert torch.equal(subnet["in1.weight"], backbone["in1.weight"][offset:])
    for layer in range(8):
        stage, block = divmod(layer, 2)
        key = f"layer{stage + 1}.{block}.in1.weight"
        offset = backbone[key].numel() - spec.resnet_stage_channels[stage]
        assert torch.equal(subnet[key], backbone[key][offset:])
    offset = 512 - spec.resnet_stage_channels[-1]
    assert torch.equal(subnet["fc.weight"], backbone["fc.weight"][:, offset:])
