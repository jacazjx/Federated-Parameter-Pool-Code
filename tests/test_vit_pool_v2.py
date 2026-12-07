"""Tests for ViT BlockPool v2 — decompose, assemble, submit, aggregate.

Run:
    cd mycode && python -m pytest tests/test_vit_pool_v2.py -v
    # or:
    cd mycode && python tests/test_vit_pool_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure  is on sys.path
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import torch
import torch.nn as nn

from fmp.fmp_vit import (
    G,
    LARGE_D,
    LARGE_L,
    VIT_VARIANT_BLOCKS,
    ViTBlockPoolWrapper,
    build_vit_backbone,
    build_vit_schema,
    build_vit_submodel,
    vit_variant_spec,
    _split_qkv_state_dict,
    _fuse_qkv_state_dict,
)
from fmp.module_pool import PrefixSelector, PrefixLayerSelector, UniformLayerSelector

NUM_CLASSES = 10
IMG_SIZE = 64
PATCH_SIZE = 8
DEVICE = "cpu"


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_0_qkv_split_fuse_roundtrip():
    """Test that splitting and fusing qkv is lossless."""
    print("\n=== Test 0: QKV split/fuse roundtrip ===")
    backbone = build_vit_backbone(num_classes=NUM_CLASSES, img_size=IMG_SIZE, patch_size=PATCH_SIZE)
    sd = backbone.state_dict()

    split_sd = _split_qkv_state_dict(sd)
    fused_sd = _fuse_qkv_state_dict(split_sd)

    # Check all keys match
    assert set(sd.keys()) == set(fused_sd.keys()), (
        f"Key mismatch: {set(sd.keys()) - set(fused_sd.keys())} / "
        f"{set(fused_sd.keys()) - set(sd.keys())}"
    )

    # Check all values match
    for key in sd:
        assert torch.equal(sd[key], fused_sd[key]), f"Value mismatch for {key}"

    # Check split has expected virtual keys
    for i in range(LARGE_L):
        prefix = f"blocks.block_{i}.attn"
        for part in ["_q_weight", "_k_weight", "_v_weight", "_q_bias", "_k_bias", "_v_bias"]:
            assert f"{prefix}.{part}" in split_sd, f"Missing {prefix}.{part}"
        # Original fused keys should be gone
        assert f"{prefix}.qkv.weight" not in split_sd
        assert f"{prefix}.qkv.bias" not in split_sd

    print("  QKV split/fuse roundtrip: OK")


def test_1_decompose_and_reassemble():
    """Decompose ViT-Large -> reassemble all 4 variants."""
    print("\n=== Test 1: Decompose and Reassemble ===")

    schema = build_vit_schema(num_classes=NUM_CLASSES, img_size=IMG_SIZE, patch_size=PATCH_SIZE)
    backbone = build_vit_backbone(num_classes=NUM_CLASSES, img_size=IMG_SIZE, patch_size=PATCH_SIZE)

    pool = ViTBlockPoolWrapper.from_model(backbone, schema)
    pool_params = pool.total_params()
    backbone_params = sum(p.numel() for p in backbone.parameters()) + sum(
        b.numel() for b in backbone.buffers()
    )
    print(f"  Pool params:     {pool_params:,}")
    print(f"  Backbone params: {backbone_params:,}")

    dummy_input = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)

    for variant_name in ["tiny", "small", "base", "large"]:
        spec = vit_variant_spec(variant_name, num_classes=NUM_CLASSES)
        sub_model = build_vit_submodel(
            num_classes=NUM_CLASSES, spec=spec,
            img_size=IMG_SIZE, patch_size=PATCH_SIZE,
        )
        sub_sd = pool.assemble(spec)

        # Load with strict=True
        sub_model.load_state_dict(sub_sd, strict=True)
        n_params = _count_params(sub_model)

        # Forward pass
        with torch.no_grad():
            out = sub_model(dummy_input)
        assert out.shape == (2, NUM_CLASSES), f"Expected (2, {NUM_CLASSES}), got {out.shape}"

        print(f"  {variant_name:>8s}: n_h={spec.n_h:>2d}, n_layers={spec.n_layers:>2d}, "
              f"params={n_params:>10,}, output={out.shape}, strict=True OK")

    print("  All 4 variants: decompose -> assemble -> forward PASSED")


def test_2_multi_client_aggregate():
    """Multi-client submit + aggregate (async and sync)."""
    print("\n=== Test 2: Multi-client Aggregate ===")

    schema = build_vit_schema(num_classes=NUM_CLASSES, img_size=IMG_SIZE, patch_size=PATCH_SIZE)
    backbone = build_vit_backbone(num_classes=NUM_CLASSES, img_size=IMG_SIZE, patch_size=PATCH_SIZE)
    pool = ViTBlockPoolWrapper.from_model(backbone, schema)

    # Simulate 3 clients
    clients = [
        ("tiny", 100.0),
        ("base", 200.0),
        ("large", 150.0),
    ]

    for mode in ["async", "sync"]:
        print(f"\n  --- Mode: {mode} ---")
        # Re-create pool for clean state
        pool = ViTBlockPoolWrapper.from_model(backbone, schema)

        for variant_name, weight in clients:
            spec = vit_variant_spec(variant_name, num_classes=NUM_CLASSES)
            sub_sd = pool.assemble(spec)

            # Simulate training: add small noise
            for k in sub_sd:
                sub_sd[k] = sub_sd[k] + torch.randn_like(sub_sd[k]) * 0.01

            pool.submit(sub_sd, spec=spec, weight=weight)
            print(f"    Submitted {variant_name} (weight={weight})")

        pool.aggregate(mode=mode)
        print(f"    Aggregated ({mode})")

        # Verify all variants still work
        dummy_input = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        for variant_name in ["tiny", "small", "base", "large"]:
            spec = vit_variant_spec(variant_name, num_classes=NUM_CLASSES)
            sub_model = build_vit_submodel(
                num_classes=NUM_CLASSES, spec=spec,
                img_size=IMG_SIZE, patch_size=PATCH_SIZE,
            )
            sub_sd = pool.assemble(spec)
            sub_model.load_state_dict(sub_sd, strict=True)
            with torch.no_grad():
                out = sub_model(dummy_input)
            assert out.shape == (2, NUM_CLASSES)
            print(f"    {variant_name:>8s}: forward OK after {mode} aggregate")

    print("  Multi-client aggregate: PASSED")


def test_3_layer_selection():
    """Verify layer selection strategies work with ViT pool."""
    print("\n=== Test 3: Layer Selection ===")

    schema = build_vit_schema(num_classes=NUM_CLASSES, img_size=IMG_SIZE, patch_size=PATCH_SIZE)
    backbone = build_vit_backbone(num_classes=NUM_CLASSES, img_size=IMG_SIZE, patch_size=PATCH_SIZE)
    pool = ViTBlockPoolWrapper.from_model(backbone, schema)

    # Test PrefixLayerSelector
    prefix_sel = PrefixLayerSelector()
    layers_2 = prefix_sel.select(2, 24)
    print(f"  Prefix 2-of-24: {layers_2}")
    assert layers_2 == [0, 1]

    # Test UniformLayerSelector
    uniform_sel = UniformLayerSelector()
    layers_2u = uniform_sel.select(2, 24)
    print(f"  Uniform 2-of-24: {layers_2u}")
    assert layers_2u == [0, 23]

    layers_4u = uniform_sel.select(4, 24)
    print(f"  Uniform 4-of-24: {layers_4u}")

    layers_12u = uniform_sel.select(12, 24)
    print(f"  Uniform 12-of-24: {layers_12u}")

    # Assemble tiny with prefix vs uniform
    spec_tiny = vit_variant_spec("tiny", num_classes=NUM_CLASSES)
    # Tiny has n_layers=12, so from 24 -> pick 12

    # Prefix: layers [0..11]
    sd_prefix = pool.assemble(spec_tiny, layer_selector=PrefixLayerSelector())
    sub_prefix = build_vit_submodel(
        num_classes=NUM_CLASSES, spec=spec_tiny,
        img_size=IMG_SIZE, patch_size=PATCH_SIZE,
    )
    sub_prefix.load_state_dict(sd_prefix, strict=True)

    # Uniform: layers [0, 2, 4, ..., 22]
    sd_uniform = pool.assemble(spec_tiny, layer_selector=UniformLayerSelector())
    sub_uniform = build_vit_submodel(
        num_classes=NUM_CLASSES, spec=spec_tiny,
        img_size=IMG_SIZE, patch_size=PATCH_SIZE,
    )
    sub_uniform.load_state_dict(sd_uniform, strict=True)

    dummy_input = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        out_p = sub_prefix(dummy_input)
        out_u = sub_uniform(dummy_input)
    assert out_p.shape == (2, NUM_CLASSES)
    assert out_u.shape == (2, NUM_CLASSES)
    print(f"  Prefix tiny forward: OK, shape={out_p.shape}")
    print(f"  Uniform tiny forward: OK, shape={out_u.shape}")

    # Verify layer_1 weights differ (prefix uses pool layer 1, uniform uses pool layer ~2)
    # For 12-of-24 uniform, layers should be [0,2,4,6,8,10,12,14,16,18,20,22]
    # So sub_model layer_1 gets pool layer 2 for uniform, pool layer 1 for prefix
    key = "blocks.block_1.attn.qkv.weight"
    w_prefix = sd_prefix[key]
    w_uniform = sd_uniform[key]
    assert not torch.equal(w_prefix, w_uniform), (
        "Prefix and Uniform layer_1 should differ (different pool layers)"
    )
    print(f"  Layer_1 weights differ between prefix and uniform: CONFIRMED")

    # Test submit/aggregate with uniform selector
    pool2 = ViTBlockPoolWrapper.from_model(backbone, schema)
    spec_tiny = vit_variant_spec("tiny", num_classes=NUM_CLASSES)
    sd_u = pool2.assemble(spec_tiny, layer_selector=UniformLayerSelector())
    for k in sd_u:
        sd_u[k] = sd_u[k] + torch.randn_like(sd_u[k]) * 0.01
    pool2.submit(sd_u, spec=spec_tiny, weight=100.0, layer_selector=UniformLayerSelector())
    pool2.aggregate(mode="async")
    sd_after = pool2.assemble(spec_tiny, layer_selector=UniformLayerSelector())
    sub_after = build_vit_submodel(
        num_classes=NUM_CLASSES, spec=spec_tiny,
        img_size=IMG_SIZE, patch_size=PATCH_SIZE,
    )
    sub_after.load_state_dict(sd_after, strict=True)
    with torch.no_grad():
        out_after = sub_after(dummy_input)
    assert out_after.shape == (2, NUM_CLASSES)
    print(f"  Uniform submit/aggregate/reassemble: OK")

    print("  Layer selection: PASSED")


if __name__ == "__main__":
    test_0_qkv_split_fuse_roundtrip()
    test_1_decompose_and_reassemble()
    test_2_multi_client_aggregate()
    test_3_layer_selection()
    print("\n" + "=" * 60)
    print("ALL VIT POOL V2 TESTS PASSED")
    print("=" * 60)
