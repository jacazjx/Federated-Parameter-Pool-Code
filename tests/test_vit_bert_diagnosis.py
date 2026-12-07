#!/usr/bin/env python
"""Isolated diagnostic tests for ViT and BERT — find crash causes.

Run with:
    cd mycode && python -m tests.test_vit_bert_diagnosis

Tests are independent and report pass/fail + memory usage at each step.
"""
from __future__ import annotations

import gc
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn

# Ensure  on path
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


def gpu_mem_mb() -> str:
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        return f"alloc={alloc:.0f}MB reserved={reserved:.0f}MB"
    return "no CUDA"


def cpu_mem_mb() -> str:
    try:
        import psutil
        p = psutil.Process()
        return f"RSS={p.memory_info().rss / 1024**2:.0f}MB"
    except ImportError:
        return "psutil not installed"


def mem_status() -> str:
    return f"GPU[{gpu_mem_mb()}] CPU[{cpu_mem_mb()}]"


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_test(name: str, fn):
    print(f"\n{'='*70}")
    print(f"TEST: {name}")
    print(f"{'='*70}")
    cleanup()
    print(f"  [before] {mem_status()}")
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        print(f"  [after]  {mem_status()}")
        print(f"  PASS ({elapsed:.1f}s)")
        return True, result
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  [after]  {mem_status()}")
        print(f"  FAIL ({elapsed:.1f}s): {type(e).__name__}: {e}")
        traceback.print_exc()
        return False, None
    finally:
        cleanup()


# =========================================================================
# Test 1: Dataset loading
# =========================================================================
def test_imagenet_dataset():
    """Test ImageNet-64 dataset loading."""
    from datasets.data_roots import resolve_dataset_root
    from fmp.datasets import load_dataset

    root = resolve_dataset_root("imagenet")
    print(f"  ImageNet root: {root}")
    print(f"  train dir exists: {(root / 'train').exists()}")
    print(f"  val dir exists: {(root / 'val').exists()}")

    bundle = load_dataset("imagenet", root, img_size=64)
    print(f"  train samples: {len(bundle.train)}")
    print(f"  test samples: {len(bundle.test)}")
    print(f"  num_classes: {bundle.num_classes}")

    # Test loading a single sample
    img, label = bundle.train[0]
    print(f"  sample shape: {img.shape}, label: {label}")
    assert img.shape == (3, 64, 64), f"Expected (3,64,64), got {img.shape}"

    # Test DataLoader with a small batch
    from torch.utils.data import DataLoader, Subset
    subset = Subset(bundle.train, list(range(32)))
    loader = DataLoader(subset, batch_size=8, num_workers=0)
    batch_img, batch_label = next(iter(loader))
    print(f"  batch shape: {batch_img.shape}, labels: {batch_label.shape}")
    return bundle


def test_mnli_dataset():
    """Test MNLI dataset loading."""
    from datasets.data_roots import resolve_dataset_root
    from fmp.datasets import load_dataset

    root = resolve_dataset_root("mnli")
    print(f"  MNLI root: {root}")

    bundle = load_dataset("mnli", root)
    print(f"  train samples: {len(bundle.train)}")
    print(f"  test samples: {len(bundle.test)}")
    print(f"  num_classes: {bundle.num_classes}")

    # Test loading a single sample
    sample = bundle.train[0]
    print(f"  sample keys: {list(sample.keys())}")
    print(f"  input_ids shape: {sample['input_ids'].shape}")

    # Test collate
    from torch.utils.data import DataLoader, Subset
    subset = Subset(bundle.train, list(range(16)))
    loader = DataLoader(subset, batch_size=4, collate_fn=bundle.collate_fn, num_workers=0)
    batch = next(iter(loader))
    print(f"  batch input_ids shape: {batch['input_ids'].shape}")
    print(f"  batch labels shape: {batch['labels'].shape}")
    return bundle


# =========================================================================
# Test 2: Model construction
# =========================================================================
def test_vit_lora_construction():
    """Test ViT LoRA model construction for all variants."""
    from fmp.fmp_vit_lora import build_vit_with_lora, VIT_VARIANT_CONFIGS

    results = {}
    for variant in ["tiny", "small", "base", "large"]:
        print(f"\n  --- ViT LoRA {variant} ---")
        cfg = VIT_VARIANT_CONFIGS[variant]
        print(f"    hidden={cfg['hidden']}, layers={cfg['layers']}, heads={cfg['heads']}")

        model = build_vit_with_lora(
            variant=variant,
            num_classes=1000,
            img_size=64,
            patch_size=8,
            use_pretrained=False,  # DO NOT load HF weights
        )

        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = total_params - trainable
        print(f"    total params: {total_params:,}")
        print(f"    trainable (LoRA): {trainable:,}")
        print(f"    frozen: {frozen:,}")
        results[variant] = model

    return results


def test_bert_lora_construction():
    """Test BERT LoRA model construction for all variants."""
    from fmp.fmp_bert_lora import build_bert_with_lora, BERT_VARIANT_CONFIGS

    results = {}
    for variant in ["tiny", "small", "base", "large"]:
        print(f"\n  --- BERT LoRA {variant} ---")
        cfg = BERT_VARIANT_CONFIGS[variant]
        print(f"    hidden={cfg['hidden']}, inter={cfg['inter']}, layers={cfg['layers']}")

        model = build_bert_with_lora(
            variant=variant,
            num_labels=3,
            use_pretrained=False,
        )

        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = total_params - trainable
        print(f"    total params: {total_params:,}")
        print(f"    trainable (LoRA): {trainable:,}")
        print(f"    frozen: {frozen:,}")
        results[variant] = model

    return results


def test_bert_full_construction():
    """Test full BERT model construction (non-LoRA) for all variants."""
    from fmp.fmp_bert import build_bert_backbone, build_bert_submodel, bert_variant_spec

    print("\n  --- BERT backbone (Large) ---")
    backbone = build_bert_backbone(num_labels=3, use_pretrained=False)
    total = sum(p.numel() for p in backbone.parameters())
    print(f"    backbone params: {total:,}")

    for variant in ["tiny", "small", "base", "large"]:
        print(f"\n  --- BERT full {variant} ---")
        spec = bert_variant_spec(variant, num_labels=3)
        print(f"    spec: n_h={spec.n_h}, n_i={spec.n_i}, n_layers={spec.n_layers}")
        model = build_bert_submodel(3, spec)
        total = sum(p.numel() for p in model.parameters())
        print(f"    params: {total:,}")


# =========================================================================
# Test 3: HuggingFace pretrained weight loading (CRITICAL — this is where crashes may happen)
# =========================================================================
def test_vit_hf_pretrained_loading():
    """Test loading HuggingFace pretrained weights into our ViT.

    CRITICAL: This tests whether shape mismatches between HF (patch16-224) and
    our model (patch8-64) cause errors.
    """
    from fmp.fmp_vit_lora import build_vit_with_lora, VIT_VARIANT_CONFIGS

    for variant in ["tiny", "small", "base"]:  # skip large to save time
        print(f"\n  --- ViT LoRA {variant} with pretrained ---")
        cfg = VIT_VARIANT_CONFIGS[variant]
        print(f"    HF model: {cfg['hf_model']}")
        print(f"    Our img_size=64, patch_size=8 → num_patches=64")
        print(f"    HF img_size=224, patch_size=16 → num_patches=196")
        print(f"    Expected: pos_embed shape mismatch (1,65,D) vs (1,197,D)")

        try:
            model = build_vit_with_lora(
                variant=variant,
                num_classes=1000,
                img_size=64,
                patch_size=8,
                use_pretrained=True,
            )
            print(f"    WARNING: Loading succeeded (shape mismatch silently ignored?)")
            # Check pos_embed
            print(f"    pos_embed shape: {model.pos_embed.shape}")
            print(f"    patch_embed.proj shape: {model.patch_embed.proj.weight.shape}")
        except Exception as e:
            print(f"    CAUGHT ERROR: {type(e).__name__}: {e}")
            print(f"    This confirms pretrained loading is broken for img_size!=224")


def test_bert_hf_pretrained_loading():
    """Test loading HuggingFace pretrained weights into our BERT LoRA."""
    from fmp.fmp_bert_lora import build_bert_with_lora, BERT_VARIANT_CONFIGS

    for variant in ["tiny", "small"]:  # small models first
        print(f"\n  --- BERT LoRA {variant} with pretrained ---")
        cfg = BERT_VARIANT_CONFIGS[variant]
        print(f"    HF model: {cfg['hf_model']}")

        try:
            model = build_bert_with_lora(
                variant=variant,
                num_labels=3,
                use_pretrained=True,
            )
            total = sum(p.numel() for p in model.parameters())
            print(f"    Success! params: {total:,}")
        except Exception as e:
            print(f"    CAUGHT ERROR: {type(e).__name__}: {e}")


# =========================================================================
# Test 4: GPU forward pass
# =========================================================================
def test_vit_lora_forward_gpu():
    """Test ViT LoRA forward pass on GPU for each variant."""
    from fmp.fmp_vit_lora import build_vit_with_lora

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    for variant in ["tiny", "small", "base", "large"]:
        cleanup()
        print(f"\n  --- ViT LoRA {variant} forward ---")
        model = build_vit_with_lora(
            variant=variant, num_classes=1000,
            img_size=64, patch_size=8, use_pretrained=False,
        )
        model.to(device)
        model.eval()
        print(f"    [model on GPU] {gpu_mem_mb()}")

        x = torch.randn(4, 3, 64, 64, device=device)
        with torch.no_grad():
            logits = model(x)
        print(f"    output shape: {logits.shape}")
        print(f"    [after forward] {gpu_mem_mb()}")
        assert logits.shape == (4, 1000), f"Expected (4,1000), got {logits.shape}"

        del model, x, logits
        cleanup()


def test_bert_lora_forward_gpu():
    """Test BERT LoRA forward pass on GPU for each variant."""
    from fmp.fmp_bert_lora import build_bert_with_lora

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for variant in ["tiny", "small", "base", "large"]:
        cleanup()
        print(f"\n  --- BERT LoRA {variant} forward ---")
        model = build_bert_with_lora(
            variant=variant, num_labels=3, use_pretrained=False,
        )
        model.to(device)
        model.eval()
        print(f"    [model on GPU] {gpu_mem_mb()}")

        input_ids = torch.randint(0, 30522, (4, 128), device=device)
        attn_mask = torch.ones(4, 128, device=device, dtype=torch.long)
        labels = torch.randint(0, 3, (4,), device=device)

        with torch.no_grad():
            outputs = model(input_ids, attn_mask, labels=labels)
        print(f"    loss: {outputs.loss.item():.4f}")
        print(f"    logits shape: {outputs.logits.shape}")
        print(f"    [after forward] {gpu_mem_mb()}")

        del model, input_ids, attn_mask, labels, outputs
        cleanup()


def test_bert_full_forward_gpu():
    """Test full BERT (non-LoRA) forward pass on GPU — start small, increase."""
    from fmp.fmp_bert import build_bert_submodel, bert_variant_spec

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for variant in ["tiny", "small", "base", "large"]:
        cleanup()
        print(f"\n  --- BERT full {variant} forward ---")
        spec = bert_variant_spec(variant, num_labels=3)
        model = build_bert_submodel(3, spec)
        model.to(device)
        model.eval()
        total = sum(p.numel() for p in model.parameters())
        print(f"    params: {total:,}")
        print(f"    [model on GPU] {gpu_mem_mb()}")

        input_ids = torch.randint(0, 30522, (4, 128), device=device)
        attn_mask = torch.ones(4, 128, device=device, dtype=torch.long)
        labels = torch.randint(0, 3, (4,), device=device)

        with torch.no_grad():
            outputs = model(input_ids, attn_mask, labels=labels)
        print(f"    loss: {outputs.loss.item():.4f}")
        print(f"    logits shape: {outputs.logits.shape}")
        print(f"    [after forward] {gpu_mem_mb()}")

        del model, input_ids, attn_mask, labels, outputs
        cleanup()


# =========================================================================
# Test 5: GPU backward pass (training simulation)
# =========================================================================
def test_vit_lora_backward_gpu():
    """Test ViT LoRA backward pass with realistic batch size."""
    from fmp.fmp_vit_lora import build_vit_with_lora

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for variant in ["tiny", "small", "base", "large"]:
        cleanup()
        print(f"\n  --- ViT LoRA {variant} backward (batch=50) ---")
        model = build_vit_with_lora(
            variant=variant, num_classes=1000,
            img_size=64, patch_size=8, use_pretrained=False,
        )
        model.to(device)
        model.train()
        print(f"    [model on GPU] {gpu_mem_mb()}")

        # Use the actual training batch size
        x = torch.randn(50, 3, 64, 64, device=device)
        y = torch.randint(0, 1000, (50,), device=device)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=5e-5, weight_decay=0.01,
        )

        opt.zero_grad()
        logits = model(x)
        loss = nn.CrossEntropyLoss()(logits, y)
        print(f"    [after forward] {gpu_mem_mb()}")
        loss.backward()
        print(f"    [after backward] {gpu_mem_mb()}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        print(f"    [after optim step] {gpu_mem_mb()}")
        print(f"    loss: {loss.item():.4f}")

        # Check some gradients exist
        lora_grads = sum(
            1 for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None and ("lora_A" in n or "lora_B" in n)
        )
        print(f"    LoRA params with grad: {lora_grads}")

        del model, x, y, opt, logits, loss
        cleanup()


def test_bert_lora_backward_gpu():
    """Test BERT LoRA backward pass with realistic batch size."""
    from fmp.fmp_bert_lora import build_bert_with_lora

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for variant in ["tiny", "small", "base", "large"]:
        cleanup()
        print(f"\n  --- BERT LoRA {variant} backward (batch=50) ---")
        model = build_bert_with_lora(
            variant=variant, num_labels=3, use_pretrained=False,
        )
        model.to(device)
        model.train()
        print(f"    [model on GPU] {gpu_mem_mb()}")

        input_ids = torch.randint(0, 30522, (50, 128), device=device)
        attn_mask = torch.ones(50, 128, device=device, dtype=torch.long)
        labels = torch.randint(0, 3, (50,), device=device)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=5e-5, weight_decay=0.01,
        )

        opt.zero_grad()
        outputs = model(input_ids, attn_mask, labels=labels)
        print(f"    [after forward] {gpu_mem_mb()}")
        outputs.loss.backward()
        print(f"    [after backward] {gpu_mem_mb()}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        print(f"    [after optim step] {gpu_mem_mb()}")
        print(f"    loss: {outputs.loss.item():.4f}")

        del model, input_ids, attn_mask, labels, opt, outputs
        cleanup()


def test_bert_full_backward_gpu():
    """Test full BERT backward pass — this is likely what crashes."""
    from fmp.fmp_bert import build_bert_submodel, bert_variant_spec

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for variant in ["tiny", "small", "base", "large"]:
        cleanup()
        print(f"\n  --- BERT full {variant} backward (batch=50) ---")
        spec = bert_variant_spec(variant, num_labels=3)
        model = build_bert_submodel(3, spec)
        model.to(device)
        model.train()
        total = sum(p.numel() for p in model.parameters())
        print(f"    params: {total:,}")
        print(f"    [model on GPU] {gpu_mem_mb()}")

        input_ids = torch.randint(0, 30522, (50, 128), device=device)
        attn_mask = torch.ones(50, 128, device=device, dtype=torch.long)
        labels = torch.randint(0, 3, (50,), device=device)

        opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

        opt.zero_grad()
        outputs = model(input_ids, attn_mask, labels=labels)
        print(f"    [after forward] {gpu_mem_mb()}")
        outputs.loss.backward()
        print(f"    [after backward] {gpu_mem_mb()}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        print(f"    [after optim step] {gpu_mem_mb()}")
        print(f"    loss: {outputs.loss.item():.4f}")

        del model, input_ids, attn_mask, labels, opt, outputs
        cleanup()


# =========================================================================
# Test 6: copy.deepcopy (this is used in local_train)
# =========================================================================
def test_deepcopy_memory():
    """Test memory impact of copy.deepcopy — used in _local_train_cv/nlp."""
    import copy
    from fmp.fmp_vit_lora import build_vit_with_lora
    from fmp.fmp_bert_lora import build_bert_with_lora

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ViT-Large LoRA
    cleanup()
    print(f"\n  --- deepcopy ViT-Large LoRA ---")
    model = build_vit_with_lora("large", num_classes=1000, img_size=64, patch_size=8, use_pretrained=False)
    model.to(device)
    print(f"    [original on GPU] {gpu_mem_mb()}")
    model_copy = copy.deepcopy(model)
    print(f"    [after deepcopy] {gpu_mem_mb()}")
    del model, model_copy
    cleanup()

    # BERT-Large LoRA
    print(f"\n  --- deepcopy BERT-Large LoRA ---")
    model = build_bert_with_lora("large", num_labels=3, use_pretrained=False)
    model.to(device)
    print(f"    [original on GPU] {gpu_mem_mb()}")
    model_copy = copy.deepcopy(model)
    print(f"    [after deepcopy] {gpu_mem_mb()}")
    del model, model_copy
    cleanup()


# =========================================================================
# Test 7: Pool construction + assemble/submit cycle
# =========================================================================
def test_vit_lora_pool_cycle():
    """Test ViT LoRA pool: construct → assemble → forward → submit → aggregate."""
    from fmp.fmp_vit_lora import ViTLoRAPool
    from fmp.module_pool import PrefixSelector

    print(f"\n  --- ViT LoRA Pool cycle ---")
    pool = ViTLoRAPool.from_scratch(img_size=64, patch_size=8)
    print(f"    Pool created. Total LoRA params: {pool.total_params():,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selector = PrefixSelector()

    for variant in ["tiny", "small", "base", "large"]:
        print(f"\n    --- assemble {variant} ---")
        model = pool.assemble(variant, block_selector=selector)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"      total={total:,}, trainable={trainable:,}")

        # Quick forward
        model.to(device)
        x = torch.randn(2, 3, 64, 64, device=device)
        with torch.no_grad():
            out = model(x)
        print(f"      forward OK, output shape: {out.shape}")

        # Submit back
        pool.submit(model, variant=variant, weight=1.0,
                    block_selector=selector, current_round=1)
        print(f"      submit OK")

        del model, x, out
        cleanup()

    # Aggregate
    pool.aggregate(mode="sync")
    print(f"\n    aggregate OK")


def test_bert_lora_pool_cycle():
    """Test BERT LoRA pool: construct → assemble → forward → submit → aggregate."""
    from fmp.fmp_bert_lora import BertLoRAPool
    from fmp.module_pool import PrefixSelector

    print(f"\n  --- BERT LoRA Pool cycle ---")
    pool = BertLoRAPool.from_scratch()
    print(f"    Pool created. Total LoRA params: {pool.total_params():,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selector = PrefixSelector()

    for variant in ["tiny", "small", "base", "large"]:
        print(f"\n    --- assemble {variant} ---")
        model = pool.assemble(variant, block_selector=selector)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"      total={total:,}, trainable={trainable:,}")

        # Quick forward
        model.to(device)
        input_ids = torch.randint(0, 30522, (2, 128), device=device)
        attn_mask = torch.ones(2, 128, device=device, dtype=torch.long)
        labels = torch.randint(0, 3, (2,), device=device)

        with torch.no_grad():
            out = model(input_ids, attn_mask, labels=labels)
        print(f"      forward OK, loss={out.loss.item():.4f}")

        # Submit back
        pool.submit(model, variant=variant, weight=1.0,
                    block_selector=selector, current_round=1)
        print(f"      submit OK")

        del model, input_ids, attn_mask, labels, out
        cleanup()

    pool.aggregate(mode="sync")
    print(f"\n    aggregate OK")


def test_bert_full_pool_cycle():
    """Test full BERT pool: construct → assemble → forward → submit → aggregate."""
    from fmp.fmp_bert import build_bert_schema, build_bert_backbone, build_bert_submodel, bert_variant_spec
    from fmp.module_pool import BlockPool, PrefixSelector

    print(f"\n  --- BERT full Pool cycle ---")
    schema = build_bert_schema(num_labels=3)
    backbone = build_bert_backbone(num_labels=3, use_pretrained=False)
    pool = BlockPool.from_model(backbone, schema)
    print(f"    Pool created. Total params: {pool.total_params():,}")
    del backbone
    cleanup()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selector = PrefixSelector()

    for variant in ["tiny", "small", "base", "large"]:
        cleanup()
        print(f"\n    --- assemble {variant} ---")
        spec = bert_variant_spec(variant, num_labels=3)
        print(f"      spec: n_h={spec.n_h}, n_i={spec.n_i}, n_layers={spec.n_layers}")

        sub_sd = pool.assemble(spec, block_selector=selector)
        print(f"      assemble OK, keys={len(sub_sd)}")

        model = build_bert_submodel(3, spec)
        model.load_state_dict(sub_sd, strict=True)
        model.to(device)
        print(f"      [model on GPU] {gpu_mem_mb()}")

        input_ids = torch.randint(0, 30522, (2, 128), device=device)
        attn_mask = torch.ones(2, 128, device=device, dtype=torch.long)
        labels = torch.randint(0, 3, (2,), device=device)

        with torch.no_grad():
            out = model(input_ids, attn_mask, labels=labels)
        print(f"      forward OK, loss={out.loss.item():.4f}")

        # Submit — use state dict from model
        updated_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        pool.submit(updated_sd, spec=spec, weight=1.0,
                    block_selector=selector, current_round=1)
        print(f"      submit OK")

        del model, sub_sd, updated_sd, input_ids, attn_mask, labels, out
        cleanup()

    pool.aggregate(mode="sync")
    print(f"\n    aggregate OK")


# =========================================================================
# Main
# =========================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("FMP ViT/BERT Diagnostic Tests")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("=" * 70)

    results = {}

    # Phase 1: Dataset loading
    print("\n\n" + "#" * 70)
    print("# PHASE 1: Dataset Loading")
    print("#" * 70)
    results["imagenet_dataset"] = run_test("ImageNet-64 dataset loading", test_imagenet_dataset)
    results["mnli_dataset"] = run_test("MNLI dataset loading", test_mnli_dataset)

    # Phase 2: Model construction (CPU only)
    print("\n\n" + "#" * 70)
    print("# PHASE 2: Model Construction (CPU)")
    print("#" * 70)
    results["vit_lora_construction"] = run_test("ViT LoRA construction", test_vit_lora_construction)
    results["bert_lora_construction"] = run_test("BERT LoRA construction", test_bert_lora_construction)
    results["bert_full_construction"] = run_test("BERT full construction", test_bert_full_construction)

    # Phase 3: HuggingFace pretrained loading (CRITICAL)
    print("\n\n" + "#" * 70)
    print("# PHASE 3: HuggingFace Pretrained Loading (CRITICAL)")
    print("#" * 70)
    results["vit_hf_pretrained"] = run_test("ViT HF pretrained loading", test_vit_hf_pretrained_loading)
    results["bert_hf_pretrained"] = run_test("BERT HF pretrained loading", test_bert_hf_pretrained_loading)

    # Phase 4: GPU forward pass
    print("\n\n" + "#" * 70)
    print("# PHASE 4: GPU Forward Pass")
    print("#" * 70)
    results["vit_lora_forward"] = run_test("ViT LoRA GPU forward", test_vit_lora_forward_gpu)
    results["bert_lora_forward"] = run_test("BERT LoRA GPU forward", test_bert_lora_forward_gpu)
    results["bert_full_forward"] = run_test("BERT full GPU forward", test_bert_full_forward_gpu)

    # Phase 5: GPU backward pass (training)
    print("\n\n" + "#" * 70)
    print("# PHASE 5: GPU Backward Pass (Training Simulation)")
    print("#" * 70)
    results["vit_lora_backward"] = run_test("ViT LoRA GPU backward", test_vit_lora_backward_gpu)
    results["bert_lora_backward"] = run_test("BERT LoRA GPU backward", test_bert_lora_backward_gpu)
    results["bert_full_backward"] = run_test("BERT full GPU backward", test_bert_full_backward_gpu)

    # Phase 6: Memory stress (deepcopy)
    print("\n\n" + "#" * 70)
    print("# PHASE 6: Deep Copy Memory Stress")
    print("#" * 70)
    results["deepcopy_memory"] = run_test("Deep copy memory", test_deepcopy_memory)

    # Phase 7: Full pool cycle
    print("\n\n" + "#" * 70)
    print("# PHASE 7: Pool Cycle (assemble → forward → submit → aggregate)")
    print("#" * 70)
    results["vit_lora_pool"] = run_test("ViT LoRA pool cycle", test_vit_lora_pool_cycle)
    results["bert_lora_pool"] = run_test("BERT LoRA pool cycle", test_bert_lora_pool_cycle)
    results["bert_full_pool"] = run_test("BERT full pool cycle", test_bert_full_pool_cycle)

    # Summary
    print("\n\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, (passed, _) in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")

    n_pass = sum(1 for passed, _ in results.values() if passed)
    n_total = len(results)
    print(f"\n  {n_pass}/{n_total} tests passed")

    if n_pass < n_total:
        sys.exit(1)
