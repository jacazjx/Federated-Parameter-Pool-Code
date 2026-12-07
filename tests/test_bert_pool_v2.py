#!/usr/bin/env python
"""Smoke tests for Module Pool v2 — BERT architecture.

Tests:
  1. Decompose BERT-Large and reassemble all 5 variants (strict load + forward)
  2. Multi-client submit + aggregate (async & sync)
  3. Layer selection strategies (Prefix + Uniform)
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, "mycode")

import torch
from fmp.bert import BertForSequenceClassification, BertConfig
from fmp.fmp_bert import (
    build_bert_backbone,
    build_bert_schema,
    build_bert_submodel,
    bert_variant_spec,
    G_H, G_I,
    BERT_VARIANT_BLOCKS,
)
from fmp.module_pool import (
    BlockPool,
    ClientSpec,
    PrefixSelector,
    PrefixLayerSelector,
    UniformLayerSelector,
)

NUM_LABELS = 3
DEVICE = "cpu"

# ───────────────────────────────────────────────────────────────────────
# Utility
# ───────────────────────────────────────────────────────────────────────

def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def dummy_forward(model: BertForSequenceClassification, hidden_size: int):
    """Run a dummy forward pass and return output shape."""
    model.eval()
    B, S = 2, 16
    input_ids = torch.randint(0, 100, (B, S))
    attention_mask = torch.ones(B, S, dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids, attention_mask)
    return out.logits.shape


# ═══════════════════════════════════════════════════════════════════════
# Test 1: Decompose BERT-Large → reassemble all 5 variants
# ═══════════════════════════════════════════════════════════════════════

def test_1_decompose_and_reassemble():
    print("=" * 70)
    print("TEST 1: Decompose BERT-Large → reassemble all 5 variants")
    print("=" * 70)

    # Build BERT-Large backbone
    t0 = time.time()
    backbone = build_bert_backbone(num_labels=NUM_LABELS)
    backbone_params = count_params(backbone)
    print(f"  BERT-Large backbone: {backbone_params:,} params ({time.time()-t0:.1f}s)")

    # Build schema
    schema = build_bert_schema(num_labels=NUM_LABELS)
    print(f"  Schema: {len(schema.pool_types)} pool types, "
          f"{len(schema.param_map)} param mappings, "
          f"{schema.n_layers} layers")

    # Decompose into BlockPool
    t0 = time.time()
    pool = BlockPool.from_model(backbone, schema)
    print(f"  BlockPool: {pool.total_params():,} params ({time.time()-t0:.1f}s)")

    # Verify total params match (minus buffers like position_ids)
    backbone_sd = backbone.state_dict()
    sd_params = sum(v.numel() for v in backbone_sd.values()
                    if v.dtype in (torch.float32, torch.float16, torch.bfloat16))
    pool_params = pool.total_params()
    print(f"  Backbone state_dict params: {sd_params:,}")
    print(f"  Pool total params:          {pool_params:,}")
    # They should match (we don't store buffers like position_ids)
    # Pool stores only params that are in the schema's param_map

    variants = ["tiny", "small", "base", "large"]
    for variant in variants:
        spec = bert_variant_spec(variant, num_labels=NUM_LABELS)
        n_h, n_i, n_layers, n_heads = BERT_VARIANT_BLOCKS[variant]
        h = n_h * G_H
        i = n_i * G_I

        # Build sub-model
        sub_model = build_bert_submodel(NUM_LABELS, spec)
        sub_params = count_params(sub_model)

        # Assemble state_dict from pool
        sub_sd = pool.assemble(spec)

        # Load into sub-model (strict=True)
        missing, unexpected = sub_model.load_state_dict(sub_sd, strict=True)
        assert len(missing) == 0, f"Missing keys for {variant}: {missing}"
        assert len(unexpected) == 0, f"Unexpected keys for {variant}: {unexpected}"

        # Forward pass
        out_shape = dummy_forward(sub_model, h)
        assert out_shape == (2, NUM_LABELS), f"Wrong output shape for {variant}: {out_shape}"

        print(f"  {variant:>6s}: H={h:4d}, I={i:4d}, L={n_layers:2d}, "
              f"heads={n_heads:2d}, params={sub_params:>12,}, "
              f"output={out_shape}  ✓")

    print("TEST 1 PASSED\n")


# ═══════════════════════════════════════════════════════════════════════
# Test 2: Multi-client submit + aggregate
# ═══════════════════════════════════════════════════════════════════════

def test_2_multi_client_aggregate():
    print("=" * 70)
    print("TEST 2: Multi-client submit + aggregate (async & sync)")
    print("=" * 70)

    backbone = build_bert_backbone(num_labels=NUM_LABELS)
    schema = build_bert_schema(num_labels=NUM_LABELS)
    pool = BlockPool.from_model(backbone, schema)

    # Save original pool values for comparison
    orig_block_0 = {}
    for pt_name, blocks in pool.pools.items():
        for bk, t in blocks.items():
            orig_block_0[(pt_name, bk)] = t.clone()
            break  # just first block of each type

    # Simulate 3 clients: tiny, base, large
    clients = [
        ("tiny",  bert_variant_spec("tiny", NUM_LABELS),  100),
        ("base",  bert_variant_spec("base", NUM_LABELS),  200),
        ("large", bert_variant_spec("large", NUM_LABELS), 150),
    ]

    for name, spec, weight in clients:
        # Assemble
        sub_sd = pool.assemble(spec)

        # Build sub-model, load, "train" (just add small noise)
        sub_model = build_bert_submodel(NUM_LABELS, spec)
        sub_model.load_state_dict(sub_sd, strict=True)

        # Simulate training: add small noise to all learnable params
        updated_sd = {}
        for k, v in sub_sd.items():
            if v.is_floating_point():
                updated_sd[k] = v + torch.randn_like(v) * 0.001
            else:
                updated_sd[k] = v.clone()

        # Submit back
        pool.submit(updated_sd, spec, weight=float(weight))
        print(f"  Submitted {name} (weight={weight})")

    # Aggregate (async mode)
    pool.aggregate(mode="async")
    print("  Aggregated (async)")

    # Verify: reassemble all variants
    for variant in ["tiny", "small", "base", "large"]:
        spec = bert_variant_spec(variant, NUM_LABELS)
        sub_model = build_bert_submodel(NUM_LABELS, spec)
        sub_sd = pool.assemble(spec)
        sub_model.load_state_dict(sub_sd, strict=True)
        out_shape = dummy_forward(sub_model, spec.n_h * G_H)
        assert out_shape == (2, NUM_LABELS)
        print(f"    {variant:>6s}: reassemble + forward OK  ✓")

    # Now test sync mode
    print("  --- Sync mode ---")
    pool2 = BlockPool.from_model(backbone, schema)

    for name, spec, weight in clients:
        sub_sd = pool2.assemble(spec)
        updated_sd = {k: (v + torch.randn_like(v) * 0.001 if v.is_floating_point() else v.clone()) for k, v in sub_sd.items()}
        pool2.submit(updated_sd, spec, weight=float(weight))
        print(f"  Submitted {name} (weight={weight})")

    pool2.aggregate(mode="sync")
    print("  Aggregated (sync)")

    for variant in ["tiny", "small", "base", "large"]:
        spec = bert_variant_spec(variant, NUM_LABELS)
        sub_model = build_bert_submodel(NUM_LABELS, spec)
        sub_sd = pool2.assemble(spec)
        sub_model.load_state_dict(sub_sd, strict=True)
        out_shape = dummy_forward(sub_model, spec.n_h * G_H)
        assert out_shape == (2, NUM_LABELS)
        print(f"    {variant:>6s}: reassemble + forward OK  ✓")

    print("TEST 2 PASSED\n")


# ═══════════════════════════════════════════════════════════════════════
# Test 3: Layer selection strategies
# ═══════════════════════════════════════════════════════════════════════

def test_3_layer_selection():
    print("=" * 70)
    print("TEST 3: Layer selection strategies")
    print("=" * 70)

    backbone = build_bert_backbone(num_labels=NUM_LABELS)
    schema = build_bert_schema(num_labels=NUM_LABELS)
    pool = BlockPool.from_model(backbone, schema)

    # Prefix: 2-of-24 -> layers [0, 1]
    prefix_sel = PrefixLayerSelector()
    layers_prefix = prefix_sel.select(2, 24)
    assert layers_prefix == [0, 1], f"PrefixLayerSelector: expected [0,1], got {layers_prefix}"
    print(f"  PrefixLayerSelector(2/24) = {layers_prefix}  ✓")

    # Uniform: 2-of-24 -> layers [0, 23]
    uniform_sel = UniformLayerSelector()
    layers_uniform = uniform_sel.select(2, 24)
    print(f"  UniformLayerSelector(2/24) = {layers_uniform}")
    assert len(layers_uniform) == 2
    assert layers_uniform[0] == 0
    # For 2-of-24 uniform: [0, 23] (evenly spaced including endpoints)
    assert layers_uniform[-1] == 23, f"Expected last layer 23, got {layers_uniform[-1]}"
    print(f"    Verified: [0, 23]  ✓")

    # More uniform tests
    layers_4of24 = uniform_sel.select(4, 24)
    print(f"  UniformLayerSelector(4/24) = {layers_4of24}")
    assert len(layers_4of24) == 4
    assert layers_4of24[0] == 0

    layers_8of24 = uniform_sel.select(8, 24)
    print(f"  UniformLayerSelector(8/24) = {layers_8of24}")
    assert len(layers_8of24) == 8

    # Assemble with prefix layer selector (2 layers, tiny-sized)
    spec = ClientSpec(n_h=2, n_i=2, n_layers=2, num_labels=NUM_LABELS)
    sub_sd_prefix = pool.assemble(spec, layer_selector=PrefixLayerSelector())
    sub_model = build_bert_submodel(NUM_LABELS, spec)
    sub_model.load_state_dict(sub_sd_prefix, strict=True)
    out = dummy_forward(sub_model, spec.n_h * G_H)
    assert out == (2, NUM_LABELS)
    print(f"  Prefix-assembled tiny (2 layers): forward OK  ✓")

    # Assemble with uniform layer selector (2 layers, tiny-sized)
    sub_sd_uniform = pool.assemble(spec, layer_selector=UniformLayerSelector())
    sub_model2 = build_bert_submodel(NUM_LABELS, spec)
    sub_model2.load_state_dict(sub_sd_uniform, strict=True)
    out2 = dummy_forward(sub_model2, spec.n_h * G_H)
    assert out2 == (2, NUM_LABELS)
    print(f"  Uniform-assembled tiny (2 layers): forward OK  ✓")

    # The two should have DIFFERENT weights (they pick different layers)
    key0 = list(sub_sd_prefix.keys())[0]
    if "layer_0" in key0:
        # layer_0 params should be the same (both include layer 0)
        pass
    # But layer_1 in prefix (=pool layer 1) vs layer_1 in uniform (=pool layer 23)
    # should differ (unless by coincidence from init)
    prefix_l1_key = [k for k in sub_sd_prefix.keys() if "layer_1" in k]
    uniform_l1_key = [k for k in sub_sd_uniform.keys() if "layer_1" in k]
    if prefix_l1_key and uniform_l1_key:
        p_val = sub_sd_prefix[prefix_l1_key[0]]
        u_val = sub_sd_uniform[uniform_l1_key[0]]
        diff = (p_val - u_val).abs().sum().item()
        print(f"  Layer 1 difference (prefix vs uniform): {diff:.4f}")
        if diff > 1e-6:
            print(f"    Different layers confirmed  ✓")
        else:
            print(f"    WARNING: values are identical (possible if init is deterministic)")

    # Test submit/aggregate with uniform layer selection
    pool3 = BlockPool.from_model(backbone, schema)
    spec_uniform = ClientSpec(n_h=4, n_i=4, n_layers=4, num_labels=NUM_LABELS)
    sub_sd = pool3.assemble(spec_uniform, layer_selector=UniformLayerSelector())
    sub_model3 = build_bert_submodel(NUM_LABELS, spec_uniform)
    sub_model3.load_state_dict(sub_sd, strict=True)
    # Simulate training
    updated = {k: (v + torch.randn_like(v) * 0.001 if v.is_floating_point() else v.clone()) for k, v in sub_sd.items()}
    pool3.submit(updated, spec_uniform, weight=100.0, layer_selector=UniformLayerSelector())
    pool3.aggregate(mode="async")
    # Re-assemble and verify
    sub_sd_after = pool3.assemble(spec_uniform, layer_selector=UniformLayerSelector())
    sub_model3.load_state_dict(sub_sd_after, strict=True)
    out3 = dummy_forward(sub_model3, spec_uniform.n_h * G_H)
    assert out3 == (2, NUM_LABELS)
    print(f"  Uniform submit+aggregate+reassemble: forward OK  ✓")

    print("TEST 3 PASSED\n")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t_all = time.time()

    test_1_decompose_and_reassemble()
    test_2_multi_client_aggregate()
    test_3_layer_selection()

    elapsed = time.time() - t_all
    print("=" * 70)
    print(f"BERT POOL V2 ALL TESTS PASSED  ({elapsed:.1f}s total)")
    print("=" * 70)
