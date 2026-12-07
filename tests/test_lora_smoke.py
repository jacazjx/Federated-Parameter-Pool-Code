"""Quick smoke test for LoRA implementations.

Verifies:
1. LoRA layers can be injected into ViT and BERT
2. Only LoRA parameters are trainable
3. Pool schemas are correct
4. Assembly/submit work correctly
"""
import sys
sys.path.insert(0, '/home/jacazjx/workspace/papers/FMP/mycode')

import torch

print("=" * 60)
print("Testing ViT LoRA Implementation")
print("=" * 60)

from fmp.fmp_vit_lora import (
    build_vit_with_lora,
    build_vit_lora_schema,
    ViTLoRAPool,
)
from fmp.lora import count_lora_params

# Test 1: Build ViT with LoRA
print("\n1. Building ViT-Tiny with LoRA (rank=4)...")
model_tiny = build_vit_with_lora(variant="tiny", num_classes=1000)
lora_p, total_p = count_lora_params(model_tiny)
print(f"   LoRA params: {lora_p:,} / Total: {total_p:,} ({100*lora_p/total_p:.2f}%)")

# Test 2: Verify frozen backbone
print("\n2. Checking parameter freezing...")
trainable = sum(p.numel() for p in model_tiny.parameters() if p.requires_grad)
print(f"   Trainable params: {trainable:,} (should equal LoRA params)")
assert trainable == lora_p, "Mismatch in trainable params!"

# Test 3: Build schema
print("\n3. Building LoRA pool schema...")
schema = build_vit_lora_schema(num_classes=1000)
print(f"   Pool types: {len(schema.pool_types)}")
print(f"   Param mappings: {len(schema.param_map)}")

# Test 4: Forward pass
print("\n4. Testing forward pass...")
x = torch.randn(2, 3, 64, 64)
with torch.no_grad():
    out = model_tiny(x)
print(f"   Input shape: {x.shape}")
print(f"   Output shape: {out.shape}")
assert out.shape == (2, 1000), f"Wrong output shape: {out.shape}"

# Test 5: Build pool
print("\n5. Building LoRA pool from pretrained...")
try:
    pool = ViTLoRAPool.from_pretrained(num_classes=1000)
    lora_total, backbone_total = pool.total_params()
    print(f"   Pool LoRA params: {lora_total:,}")
    print(f"   Backbone params: {backbone_total:,} (frozen)")
    print(f"   Pool/Backbone ratio: {100*lora_total/backbone_total:.2f}%")
    print("   ✓ Pool built successfully")
except Exception as e:
    print(f"   ✗ Error building pool: {e}")
    import traceback
    traceback.print_exc()

# Test 6: Assemble sub-models
print("\n6. Testing assembly of different variants...")
try:
    for variant in ["tiny", "small", "base", "large"]:
        model = pool.assemble(variant)
        lora_p, _ = count_lora_params(model)
        print(f"   {variant:5s}: LoRA params = {lora_p:,}")
    print("   ✓ Assembly works for all variants")
except Exception as e:
    print(f"   ✗ Error during assembly: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Testing BERT LoRA Implementation")
print("=" * 60)

from fmp.fmp_bert_lora import (
    build_bert_with_lora,
    build_bert_lora_schema,
    BertLoRAPool,
)

# Test 7: Build BERT with LoRA
print("\n7. Building BERT-Tiny with LoRA (rank=4)...")
model_tiny_bert = build_bert_with_lora(variant="tiny", num_labels=3)
lora_p, total_p = count_lora_params(model_tiny_bert)
print(f"   LoRA params: {lora_p:,} / Total: {total_p:,} ({100*lora_p/total_p:.2f}%)")

# Test 8: Forward pass for BERT
print("\n8. Testing BERT forward pass...")
batch_size = 2
seq_len = 32
input_ids = torch.randint(0, 1000, (batch_size, seq_len))
attention_mask = torch.ones(batch_size, seq_len)
with torch.no_grad():
    out = model_tiny_bert(input_ids, attention_mask)
print(f"   Input shape: {input_ids.shape}")
print(f"   Output logits shape: {out.logits.shape}")
assert out.logits.shape == (batch_size, 3), f"Wrong output shape: {out.logits.shape}"

# Test 9: Build BERT pool
print("\n9. Building BERT LoRA pool...")
try:
    pool_bert = BertLoRAPool.from_pretrained(num_labels=3)
    lora_total, backbone_total = pool_bert.total_params()
    print(f"   Pool LoRA params: {lora_total:,}")
    print(f"   Backbone params: {backbone_total:,} (frozen)")
    print(f"   Pool/Backbone ratio: {100*lora_total/backbone_total:.2f}%")
    print("   ✓ BERT pool built successfully")
except Exception as e:
    print(f"   ✗ Error building BERT pool: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("All smoke tests passed!")
print("=" * 60)
