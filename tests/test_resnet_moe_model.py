"""Task 1: ResNet-MoE model build / forward / backward tests.

All tiers must:
- Build successfully
- Produce output shape (B, num_classes)
- Have stage_channels == [16, 32, 64, 128] (fixed width)
- Support backward pass
"""
import pytest
import torch

# These imports should FAIL before fmp_resnet_moe.py is implemented
from fmp.fmp_resnet_moe import (
    FMPResNetMoE,
    MoEBasicBlock,
    ResidualExpert,
    build_resnet_moe_backbone,
    build_resnet_moe_submodel,
    resnet_moe_variant_spec,
    STAGE_CHANNELS,
    E_MAX,
    MOE_VARIANTS,
    BACKBONE_DEPTHS,
)


# ────────────────────────────────────────────────────────────────────
# Constants sanity
# ────────────────────────────────────────────────────────────────────

def test_constants():
    assert STAGE_CHANNELS == [16, 32, 64, 128], "Fixed-width invariant violated"
    assert E_MAX == 8, "E_MAX should be 8 for large variant"
    assert BACKBONE_DEPTHS == [3, 4, 6, 3], "Backbone depths should be ResNet-34 style"
    assert set(MOE_VARIANTS.keys()) == {"tiny", "small", "base", "large"}


# ────────────────────────────────────────────────────────────────────
# ResidualExpert
# ────────────────────────────────────────────────────────────────────

def test_residual_expert_same_stage():
    """Same-stage expert: in_planes == planes, stride=1."""
    e = ResidualExpert(64, 64, stride=1)
    x = torch.randn(2, 64, 8, 8)
    out = e(x)
    assert out.shape == (2, 64, 8, 8)


def test_residual_expert_cross_stage():
    """Cross-stage expert: in_planes != planes, stride=2."""
    e = ResidualExpert(64, 128, stride=2)
    x = torch.randn(2, 64, 16, 16)
    out = e(x)
    assert out.shape == (2, 128, 8, 8)


# ────────────────────────────────────────────────────────────────────
# MoEBasicBlock
# ────────────────────────────────────────────────────────────────────

def test_moe_block_same_stage():
    """MoEBasicBlock with same in/out channels."""
    blk = MoEBasicBlock(64, 64, stride=1, n_experts=4)
    x = torch.randn(2, 64, 8, 8)
    out = blk(x)
    assert out.shape == (2, 64, 8, 8)
    # No downsample for same-stage same-channel block
    assert blk.downsample is None


def test_moe_block_cross_stage():
    """MoEBasicBlock with channel change (downsample needed)."""
    blk = MoEBasicBlock(64, 128, stride=2, n_experts=4)
    x = torch.randn(2, 64, 16, 16)
    out = blk(x)
    assert out.shape == (2, 128, 8, 8)
    assert blk.downsample is not None


def test_moe_block_uses_mean_fusion():
    """Mean fusion: perturbing one expert should change output."""
    blk = MoEBasicBlock(64, 64, stride=1, n_experts=4)
    x = torch.randn(2, 64, 8, 8)
    with torch.no_grad():
        out1 = blk(x)
        # Zero out first expert's conv1 weights
        blk.experts[0].conv1.weight.zero_()
        out2 = blk(x)
    # Outputs should differ (expert 0 was zeroed)
    assert not torch.allclose(out1, out2)


# ────────────────────────────────────────────────────────────────────
# FMPResNetMoE
# ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("variant", ["tiny", "small", "base", "large"])
def test_stage_channels_fixed(variant):
    """All tiers must report fixed stage_channels."""
    spec = resnet_moe_variant_spec(variant)
    model = build_resnet_moe_submodel(num_classes=10, spec=spec)
    assert model.stage_channels == [16, 32, 64, 128], (
        f"{variant}: stage_channels should be fixed [16,32,64,128], "
        f"got {model.stage_channels}"
    )


@pytest.mark.parametrize("variant", ["tiny", "small", "base", "large"])
def test_forward_all_tiers(variant):
    """All tiers: output shape (B, num_classes)."""
    spec = resnet_moe_variant_spec(variant)
    model = build_resnet_moe_submodel(num_classes=10, spec=spec)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    assert out.shape == (2, 10), (
        f"{variant}: expected (2, 10), got {out.shape}"
    )


@pytest.mark.parametrize("variant", ["tiny", "small", "base", "large"])
def test_backward_all_tiers(variant):
    """All tiers: backward pass produces gradients."""
    spec = resnet_moe_variant_spec(variant)
    model = build_resnet_moe_submodel(num_classes=10, spec=spec)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    loss = out.sum()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"{variant}: no grad for {name}"


def test_backbone_build():
    """Backbone has E_MAX experts and BACKBONE_DEPTHS."""
    backbone = build_resnet_moe_backbone(num_classes=10)
    assert backbone.n_experts == E_MAX
    assert backbone.stage_depths == BACKBONE_DEPTHS
    assert backbone.stage_channels == [16, 32, 64, 128]
    x = torch.randn(2, 3, 32, 32)
    out = backbone(x)
    assert out.shape == (2, 10)


def test_expert_count_per_variant():
    """Each variant has the correct n_experts."""
    expected = {"tiny": 2, "small": 2, "base": 4, "large": 8}
    for variant, n_exp in expected.items():
        spec = resnet_moe_variant_spec(variant)
        assert spec.n_h == n_exp, f"{variant}: n_h={spec.n_h}, expected {n_exp}"
        model = build_resnet_moe_submodel(10, spec)
        assert model.n_experts == n_exp


def test_depth_per_variant():
    """Each variant has the correct per-stage depths."""
    expected = {
        "tiny":  [1, 1, 1, 1],
        "small": [2, 2, 2, 2],
        "base":  [2, 2, 2, 2],
        "large": [3, 4, 6, 3],
    }
    for variant, depths in expected.items():
        spec = resnet_moe_variant_spec(variant)
        model = build_resnet_moe_submodel(10, spec)
        assert model.stage_depths == depths, (
            f"{variant}: stage_depths={model.stage_depths}, expected {depths}"
        )


def test_variant_spec_invalid():
    with pytest.raises(ValueError, match="Unknown"):
        resnet_moe_variant_spec("xxlarge")
