from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmp.distill import (
    get_scheme_a_variant,
    get_scheme_b_variant,
    get_teacher_variant,
    kd_loss,
    should_distill,
)


def test_kd_loss_is_non_negative_scalar() -> None:
    s = torch.tensor([[2.0, 0.5, -1.0], [1.0, 0.0, -0.5]], dtype=torch.float32)
    t = torch.tensor([[2.5, 0.2, -0.8], [0.8, 0.1, -0.2]], dtype=torch.float32)
    loss = kd_loss(s, t, temperature=4.0)
    assert loss.dim() == 0
    assert float(loss.item()) >= 0.0


def test_teacher_variant_policy() -> None:
    assert get_teacher_variant("tiny", "small_from_large") == "large"
    assert get_teacher_variant("small", "next_tier") == "base"
    assert get_teacher_variant("base", "next_tier") == "large"
    assert get_teacher_variant("large", "next_tier") is None
    assert get_teacher_variant("large", "small_from_large") is None


def test_should_distill_respects_warmup_and_probability() -> None:
    g = torch.Generator().manual_seed(123)
    assert not should_distill(
        "tiny",
        "small_from_large",
        current_round=1,
        warmup_rounds=5,
        prob=1.0,
        generator=g,
    )
    assert should_distill(
        "tiny",
        "small_from_large",
        current_round=10,
        warmup_rounds=0,
        prob=1.0,
        generator=g,
    )
    assert not should_distill(
        "large",
        "small_from_large",
        current_round=10,
        warmup_rounds=0,
        prob=1.0,
        generator=g,
    )


def test_scheme_variant_policies() -> None:
    assert get_scheme_a_variant("tiny") == "small"
    assert get_scheme_a_variant("small") == "base"
    assert get_scheme_a_variant("base") == "large"
    assert get_scheme_a_variant("large") is None

    assert get_scheme_b_variant("large") == "base"
    assert get_scheme_b_variant("base") == "small"
    assert get_scheme_b_variant("small") == "tiny"
    assert get_scheme_b_variant("tiny") is None


def test_distill_module_keeps_shared_parameter_width_path_only() -> None:
    import fmp.distill as distill_module

    assert hasattr(distill_module, "compute_student_channel_indices")
    assert hasattr(distill_module, "student_forward_through_teacher")
    assert not hasattr(distill_module, "extract_local_width_student")
    assert not hasattr(distill_module, "build_resnet_aux_state")
    assert not hasattr(distill_module, "merge_resnet_aux_into_primary")


def main() -> int:
    tests = [
        test_kd_loss_is_non_negative_scalar,
        test_teacher_variant_policy,
        test_should_distill_respects_warmup_and_probability,
        test_scheme_variant_policies,
        test_distill_module_keeps_shared_parameter_width_path_only,
    ]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {fn.__name__}: {exc}")
            failed += 1
    print(f"passed={passed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
