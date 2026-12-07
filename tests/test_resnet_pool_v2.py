"""Tests for ResNet BlockPool v2 — decompose, assemble, submit, aggregate.

Run:
    cd mycode && python -m pytest tests/test_resnet_pool_v2.py -v
    # or:
    cd mycode && python tests/test_resnet_pool_v2.py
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

from fmp.fmp_resnet import (
    G,
    LARGE_WIDTHS,
    LARGE_DEPTHS,
    LARGE_N_H,
    STAGE_SCALES,
    TOTAL_LAYERS,
    NUM_STAGES,
    RESNET_VARIANT_BLOCKS,
    FMPResNet,
    ResNetBlockPoolWrapper,
    ResNetLayerSelector,
    build_resnet_schema,
    build_resnet_backbone,
    build_resnet_submodel,
    resnet_variant_spec,
)
from fmp.module_pool import PrefixSelector, PrefixLayerSelector

NUM_CLASSES = 10
DEVICE = "cpu"


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _count_all(model: nn.Module) -> int:
    """Count all params + buffers (InstanceNorm has no running stats)."""
    total = sum(p.numel() for p in model.parameters())
    total += sum(b.numel() for b in model.buffers())
    return total


def test_0_model_variants():
    """Test that all 4 ResNet variants build and forward correctly."""
    print("\n=== Test 0: ResNet Variant Models ===")

    dummy_input = torch.randn(2, 3, 32, 32)

    for variant_name in ["tiny", "small", "base", "large"]:
        spec = resnet_variant_spec(variant_name, num_classes=NUM_CLASSES)
        model = build_resnet_submodel(NUM_CLASSES, spec)
        n_params = _count_params(model)

        with torch.no_grad():
            out = model(dummy_input)
        assert out.shape == (2, NUM_CLASSES), f"Expected (2, {NUM_CLASSES}), got {out.shape}"

        stage_chs = [spec.n_h * G * STAGE_SCALES[s] for s in range(NUM_STAGES)]
        print(f"  {variant_name:>8s}: n_h={spec.n_h:>2d}, depths={spec.resnet_stage_depths}, "
              f"channels={stage_chs}, params={n_params:>10,}, output={out.shape}")

    # Backbone
    backbone = build_resnet_backbone(NUM_CLASSES)
    n_bb = _count_params(backbone)
    with torch.no_grad():
        out_bb = backbone(dummy_input)
    assert out_bb.shape == (2, NUM_CLASSES)
    print(f"  backbone: widths={LARGE_WIDTHS}, depths={LARGE_DEPTHS}, "
          f"params={n_bb:>10,}, output={out_bb.shape}")

    print("  All variants: build + forward OK")


def test_1_decompose_and_reassemble():
    """Decompose ResNet-Large -> reassemble all 4 variants."""
    print("\n=== Test 1: Decompose and Reassemble ===")

    schema = build_resnet_schema(num_classes=NUM_CLASSES)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)

    pool = ResNetBlockPoolWrapper.from_model(backbone, schema)
    pool_params = pool.total_params()
    print(f"  Schema: {len(schema.pool_types)} pool types, "
          f"{len(schema.param_map)} param mappings, "
          f"{schema.n_layers} layers")
    print(f"  Pool params:     {pool_params:,}")

    dummy_input = torch.randn(2, 3, 32, 32)

    for variant_name in ["tiny", "small", "base", "large"]:
        spec = resnet_variant_spec(variant_name, num_classes=NUM_CLASSES)
        sub_model = build_resnet_submodel(NUM_CLASSES, spec)
        sub_sd = pool.assemble(spec)

        # Check key sets match (sub_model state_dict should be subset)
        model_keys = set(sub_model.state_dict().keys())
        assembled_keys = set(sub_sd.keys())
        missing = model_keys - assembled_keys
        unexpected = assembled_keys - model_keys
        assert not missing, f"{variant_name}: Missing keys: {missing}"
        assert not unexpected, f"{variant_name}: Unexpected keys: {unexpected}"

        # Load with strict=True
        sub_model.load_state_dict(sub_sd, strict=True)
        n_params = _count_params(sub_model)

        # Forward pass
        with torch.no_grad():
            out = sub_model(dummy_input)
        assert out.shape == (2, NUM_CLASSES), f"Expected (2, {NUM_CLASSES}), got {out.shape}"

        print(f"  {variant_name:>8s}: n_h={spec.n_h:>2d}, depths={spec.resnet_stage_depths}, "
              f"params={n_params:>10,}, output={out.shape}, strict=True OK")

    print("  All 4 variants: decompose -> assemble -> forward PASSED")


def test_2_multi_client_aggregate():
    """Multi-client submit + aggregate (async and sync)."""
    print("\n=== Test 2: Multi-client Aggregate ===")

    schema = build_resnet_schema(num_classes=NUM_CLASSES)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)

    clients = [
        ("tiny", 100.0),
        ("base", 200.0),
        ("large", 150.0),
    ]

    for mode in ["async", "sync"]:
        print(f"\n  --- Mode: {mode} ---")
        pool = ResNetBlockPoolWrapper.from_model(backbone, schema)

        for variant_name, weight in clients:
            spec = resnet_variant_spec(variant_name, num_classes=NUM_CLASSES)
            sub_sd = pool.assemble(spec)

            # Simulate training: add small noise
            for k in sub_sd:
                if sub_sd[k].is_floating_point():
                    sub_sd[k] = sub_sd[k] + torch.randn_like(sub_sd[k]) * 0.01

            pool.submit(sub_sd, spec=spec, weight=weight)
            print(f"    Submitted {variant_name} (weight={weight})")

        pool.aggregate(mode=mode)
        print(f"    Aggregated ({mode})")

        # Verify all variants still work
        dummy_input = torch.randn(2, 3, 32, 32)
        for variant_name in ["tiny", "small", "base", "large"]:
            spec = resnet_variant_spec(variant_name, num_classes=NUM_CLASSES)
            sub_model = build_resnet_submodel(NUM_CLASSES, spec)
            sub_sd = pool.assemble(spec)
            sub_model.load_state_dict(sub_sd, strict=True)
            with torch.no_grad():
                out = sub_model(dummy_input)
            assert out.shape == (2, NUM_CLASSES)
            print(f"    {variant_name:>8s}: forward OK after {mode} aggregate")

    print("  Multi-client aggregate: PASSED")


def test_3_layer_selection():
    """Verify ResNet layer selection works correctly."""
    print("\n=== Test 3: Layer Selection ===")

    schema = build_resnet_schema(num_classes=NUM_CLASSES)
    backbone = build_resnet_backbone(num_classes=NUM_CLASSES)
    pool = ResNetBlockPoolWrapper.from_model(backbone, schema)

    # Test ResNetLayerSelector
    for variant_name in ["tiny", "small", "base", "large"]:
        spec = resnet_variant_spec(variant_name, num_classes=NUM_CLASSES)
        sel = ResNetLayerSelector(spec.resnet_stage_depths)
        layers = sel.select(spec.n_layers, TOTAL_LAYERS)
        print(f"  {variant_name:>8s}: depths={spec.resnet_stage_depths}, "
              f"n_layers={spec.n_layers}, selected={layers}")

        # Verify the layer count matches
        assert len(layers) == spec.n_layers, (
            f"Expected {spec.n_layers} layers, got {len(layers)}"
        )

    # Assemble tiny with different depths and verify correctness
    spec_tiny = resnet_variant_spec("tiny", num_classes=NUM_CLASSES)
    sub_model = build_resnet_submodel(NUM_CLASSES, spec_tiny)
    sub_sd = pool.assemble(spec_tiny)
    sub_model.load_state_dict(sub_sd, strict=True)

    dummy_input = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        out = sub_model(dummy_input)
    assert out.shape == (2, NUM_CLASSES)
    print(f"  Tiny assembled + forward: OK, shape={out.shape}")

    # Test that different depth variants get different weights
    spec_small = resnet_variant_spec("small", num_classes=NUM_CLASSES)
    sd_small = pool.assemble(spec_small)
    # Small has more layers than tiny, so it should have keys tiny doesn't
    small_keys = set(sd_small.keys())
    tiny_keys = set(sub_sd.keys())
    extra_keys = small_keys - tiny_keys
    assert len(extra_keys) > 0, "Small should have more keys than tiny"
    print(f"  Small has {len(extra_keys)} extra keys vs tiny: CONFIRMED")

    # Submit and aggregate with tiny
    pool2 = ResNetBlockPoolWrapper.from_model(backbone, schema)
    sd_t = pool2.assemble(spec_tiny)
    for k in sd_t:
        if sd_t[k].is_floating_point():
            sd_t[k] = sd_t[k] + torch.randn_like(sd_t[k]) * 0.01
    pool2.submit(sd_t, spec=spec_tiny, weight=100.0)
    pool2.aggregate(mode="async")
    sd_after = pool2.assemble(spec_tiny)
    sub_after = build_resnet_submodel(NUM_CLASSES, spec_tiny)
    sub_after.load_state_dict(sd_after, strict=True)
    with torch.no_grad():
        out_after = sub_after(dummy_input)
    assert out_after.shape == (2, NUM_CLASSES)
    print(f"  Tiny submit/aggregate/reassemble: OK")

    print("  Layer selection: PASSED")


if __name__ == "__main__":
    test_0_model_variants()
    test_1_decompose_and_reassemble()
    test_2_multi_client_aggregate()
    test_3_layer_selection()
    print("\n" + "=" * 60)
    print("ALL RESNET POOL V2 TESTS PASSED")
    print("=" * 60)
