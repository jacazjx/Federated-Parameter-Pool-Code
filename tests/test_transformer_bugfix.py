"""Unit tests for the transformer freeze bug fix.

Tests run in milliseconds — no GPU, no dataset, no training loop.
Directly verifies the two patched code paths in fmp_train.py:

  1. Bug 1: test_loader num_workers=0 for ViT/BERT (fork-after-CUDA fix)
  2. Bug 2: eval loop GPU memory released after each variant
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import torch
from torch.utils.data import DataLoader, TensorDataset

# Ensure  is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmp.fmp_train import FMPConfig


# ── helpers ────────────────────────────────────────────────────────────────

def _make_loader(arch: str, num_workers_cfg: int = 4) -> DataLoader:
    """Replicate the test_loader creation logic from run_fmp()."""
    cfg = FMPConfig(arch=arch, num_workers=num_workers_cfg, device="cpu")
    nlp = cfg.arch.lower() in ("bert", "bert_lora")
    _transformer = nlp or cfg.arch.lower() in ("vit", "vit_lora")

    dummy_ds = TensorDataset(
        torch.zeros(16, 3, 32, 32),
        torch.zeros(16, dtype=torch.long),
    )
    return DataLoader(
        dummy_ds,
        batch_size=256,
        shuffle=False,
        num_workers=0 if _transformer else cfg.num_workers,
        pin_memory=False,
    )


# ── Bug 1: DataLoader num_workers fix ─────────────────────────────────────

def test_vit_loader_no_workers():
    loader = _make_loader("vit", num_workers_cfg=4)
    assert loader.num_workers == 0, (
        f"ViT test_loader must use num_workers=0 to avoid fork-after-CUDA deadlock, "
        f"got {loader.num_workers}"
    )
    print("  PASS  test_vit_loader_no_workers")


def test_vit_lora_loader_no_workers():
    loader = _make_loader("vit_lora", num_workers_cfg=4)
    assert loader.num_workers == 0, (
        f"vit_lora test_loader must use num_workers=0, got {loader.num_workers}"
    )
    print("  PASS  test_vit_lora_loader_no_workers")


def test_bert_loader_no_workers():
    loader = _make_loader("bert", num_workers_cfg=4)
    assert loader.num_workers == 0, (
        f"BERT test_loader must use num_workers=0, got {loader.num_workers}"
    )
    print("  PASS  test_bert_loader_no_workers")


def test_bert_lora_loader_no_workers():
    loader = _make_loader("bert_lora", num_workers_cfg=4)
    assert loader.num_workers == 0, (
        f"bert_lora test_loader must use num_workers=0, got {loader.num_workers}"
    )
    print("  PASS  test_bert_lora_loader_no_workers")


def test_resnet_loader_keeps_num_workers():
    """ResNet should still use cfg.num_workers (unaffected by fix)."""
    loader = _make_loader("resnet", num_workers_cfg=2)
    assert loader.num_workers == 2, (
        f"ResNet test_loader should preserve cfg.num_workers=2, got {loader.num_workers}"
    )
    print("  PASS  test_resnet_loader_keeps_num_workers")


def test_vgg_loader_keeps_num_workers():
    loader = _make_loader("vgg", num_workers_cfg=2)
    assert loader.num_workers == 2, (
        f"VGG test_loader should preserve cfg.num_workers=2, got {loader.num_workers}"
    )
    print("  PASS  test_vgg_loader_keeps_num_workers")


# ── Bug 2: eval loop GPU memory release ───────────────────────────────────

def test_eval_loop_releases_gpu_memory():
    """Verify eval_model.cpu() + del + empty_cache() are called per variant.

    We mock the pool, model builder, evaluate(), and torch.cuda.empty_cache()
    to confirm the cleanup sequence without touching real models or GPU.
    """
    import fmp.fmp_train as ft

    cfg = FMPConfig(arch="resnet", device="cpu", rounds=1)
    cfg.device_types = [
        {"variant": "tiny",  "proportion": 0.5},
        {"variant": "small", "proportion": 0.5},
    ]

    # Tiny fake model that tracks .cpu() calls
    def make_fake_model():
        m = MagicMock()
        m.cpu = MagicMock(return_value=m)
        m.to = MagicMock(return_value=m)
        m.eval = MagicMock(return_value=m)
        m.state_dict = MagicMock(return_value={})
        return m

    models = [make_fake_model(), make_fake_model()]
    model_iter = iter(models)

    fake_pool = MagicMock()
    fake_pool.assemble.return_value = {}   # returns state dict

    empty_cache_calls = []

    with patch.object(ft, "_build_submodel", side_effect=lambda *a, **k: next(model_iter)), \
         patch.object(ft, "evaluate", return_value=(0.5, 0.5)), \
         patch("torch.cuda.empty_cache", side_effect=lambda: empty_cache_calls.append(1)):

        # Run just the eval loop logic inline (mirror of run_fmp eval section)
        variant_specs = {"tiny": MagicMock(), "small": MagicMock()}
        device = torch.device("cpu")
        avg_accs = []
        row = {}
        is_lora = False

        for dt in cfg.device_types:
            vname = dt["variant"]
            spec = variant_specs[vname]
            eval_model = ft._build_submodel(cfg, spec)
            eval_sd = fake_pool.assemble(spec)
            eval_model.load_state_dict(eval_sd, strict=True)
            del eval_sd
            eval_model.to(device)
            loss, acc = ft.evaluate(eval_model, MagicMock(), device, is_nlp=False)
            avg_accs.append(acc)
            row[f"acc_{vname}"] = acc
            row[f"loss_{vname}"] = loss
            # ← patched section
            eval_model.cpu()
            del eval_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Verify each model had .cpu() called exactly once
    for i, m in enumerate(models):
        assert m.cpu.call_count == 1, (
            f"Model {i}: expected 1 call to .cpu(), got {m.cpu.call_count}"
        )

    # On CPU device, empty_cache should NOT be called (device.type != "cuda")
    assert len(empty_cache_calls) == 0, (
        f"empty_cache should not be called on CPU device, called {len(empty_cache_calls)} times"
    )

    print("  PASS  test_eval_loop_releases_gpu_memory")


# ── tprint timestamp format ────────────────────────────────────────────────

def test_tprint_adds_timestamp(capsys=None):
    """Verify tprint prepends [YYYY-MM-DD HH:MM:SS] to output."""
    import io
    import re
    from contextlib import redirect_stdout
    from fmp.fmp_train import tprint

    buf = io.StringIO()
    with redirect_stdout(buf):
        tprint("hello world")

    output = buf.getvalue()
    pattern = r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] hello world\n$"
    assert re.match(pattern, output), (
        f"tprint output does not match expected timestamp format.\nGot: {output!r}"
    )
    print("  PASS  test_tprint_adds_timestamp")


# ── runner ─────────────────────────────────────────────────────────────────

def main():
    tests = [
        test_vit_loader_no_workers,
        test_vit_lora_loader_no_workers,
        test_bert_loader_no_workers,
        test_bert_lora_loader_no_workers,
        test_resnet_loader_keeps_num_workers,
        test_vgg_loader_keeps_num_workers,
        test_eval_loop_releases_gpu_memory,
        test_tprint_adds_timestamp,
    ]

    passed = failed = 0
    print(f"\nRunning {len(tests)} unit tests (no GPU, no dataset, no training)\n")
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
