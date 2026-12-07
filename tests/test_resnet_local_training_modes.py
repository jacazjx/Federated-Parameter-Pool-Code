from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

import pytest
import torch
from torch.utils.data import TensorDataset

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from fmp.distill import compute_student_channel_indices_from_importance
from fmp.fmp_resnet import (
    ResNetBlockPoolWrapper,
    build_resnet_schema,
    build_resnet_submodel,
    resnet_variant_spec,
    set_fixed_selector_importance,
)
from fmp.fmp_train import FMPConfig, local_train, run_fmp
from fmp.module_pool import ClientSpec, FixedImportanceSelector


NUM_CLASSES = 10


def _tiny_train_ds() -> TensorDataset:
    return TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (4,)),
    )


def _uniform_partition(n_clients: int, n_samples: int) -> list[list[int]]:
    per = n_samples // n_clients
    return [list(range(i * per, (i + 1) * per)) for i in range(n_clients)]


def test_run_fmp_resnet_coupled_mainline_does_not_build_local_mask(monkeypatch) -> None:
    train_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    test_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=4,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=7,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        distill_scheme_b=False,
        device_types=[
            {
                "variant": "w1",
                "width_ratio": 0.25,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )

    def _fail(*args, **kwargs):
        raise AssertionError("local_mask should not be used on the mainline path")

    import fmp.local_mask as local_mask_module

    monkeypatch.setattr(local_mask_module, "build_local_mask_plan", _fail)

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(4, len(train_ds)),
    )

    assert len(history) == 1


def test_resnet_fiarse_arch_uses_repaired_width_distill_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    test_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    cfg = FMPConfig(
        arch="resnet_fiarse",
        num_classes=NUM_CLASSES,
        num_clients=4,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=11,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        distill_scheme_b=True,
        distill_prob=1.0,
        device_types=[
            {
                "variant": "w4",
                "width_ratio": 1.0,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )
    calls = {"compute_indices": 0, "student_fwd": 0}

    def _fail(*args, **kwargs):
        raise AssertionError("local_mask should not be used on the FIARSE path")

    def _fake_compute_indices(teacher_model, student_variant, block_size_G):
        del teacher_model, student_variant, block_size_G
        calls["compute_indices"] += 1
        return {
            "stem": torch.arange(16, dtype=torch.long),
            "head": torch.arange(128, dtype=torch.long),
            "layers": {
                flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
            },
        }

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        del stage_indices, early_exit_depths
        calls["student_fwd"] += 1
        return torch.randn(x.size(0), teacher.fc.weight.shape[0], device=x.device)

    import fmp.distill as distill_module
    import fmp.local_mask as local_mask_module

    monkeypatch.setattr(local_mask_module, "build_local_mask_plan", _fail)
    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _fake_compute_indices
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _fake_student_fwd
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(4, len(train_ds)),
    )

    assert len(history) == 1
    assert calls["compute_indices"] > 0
    assert calls["student_fwd"] > 0


def test_fiarse_local_importance_computed_once_per_local_train(monkeypatch) -> None:
    """Static local importance: compute_student_channel_indices must be called
    exactly once per local_train() call, regardless of number of epochs/batches.
    The same view plan must be reused across all batches."""
    model = build_resnet_submodel(
        NUM_CLASSES,
        resnet_variant_spec("w4", num_classes=NUM_CLASSES, block_size_G=16),
        block_size_G=16,
    )
    calls = {"compute_indices": 0, "student_fwd": 0}
    returned_plan = {
        "stem": torch.arange(16, dtype=torch.long),
        "head": torch.arange(128, dtype=torch.long),
        "stage_depths": [2, 2, 2, 2],
        "layers": {
            flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
        },
    }

    def _counting_compute_indices(teacher_model, student_variant, block_size_G):
        calls["compute_indices"] += 1
        return returned_plan

    def _counting_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        calls["student_fwd"] += 1
        # Verify the SAME plan object is reused across batches
        assert stage_indices is returned_plan, "Must reuse the same plan object"
        return torch.randn(x.size(0), teacher.fc.weight.shape[0], device=x.device)

    import fmp.distill as distill_module

    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _counting_compute_indices
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _counting_student_fwd
    )

    # Use multiple epochs to verify single computation across all batches
    train_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    local_train(
        model,
        train_ds,
        list(range(8)),
        epochs=3,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_scheme_b=True,
        distill_prob=1.0,
        variant_name="w4",
        block_size_G=16,
    )

    assert calls["compute_indices"] == 1, (
        "compute_student_channel_indices must be called exactly once per local_train()"
    )
    # With 8 samples, batch_size=2, 3 epochs → 12 batches, all should reuse the plan
    assert calls["student_fwd"] > 1, (
        "student_forward_through_teacher should be called across multiple batches"
    )


def test_local_train_w_variant_uses_width_student_only(monkeypatch) -> None:
    """W-variant local train should use shared-parameter width distillation
    (compute_student_channel_indices + student_forward_through_teacher) and
    should NOT use shallow_forward (depth distillation)."""
    model = build_resnet_submodel(
        NUM_CLASSES,
        resnet_variant_spec("w4", num_classes=NUM_CLASSES, block_size_G=16),
        block_size_G=16,
    )
    calls = {"compute_indices": 0, "student_fwd": 0, "shallow": 0}

    # Return fake per-stage channel indices so the training loop takes the
    # width-distillation branch.
    def _fake_compute_indices(teacher_model, student_variant, block_size_G):
        calls["compute_indices"] += 1
        # Return a minimal teacher-view plan.
        return {
            "stem": torch.arange(16, dtype=torch.long),
            "head": torch.arange(128, dtype=torch.long),
            "stage_depths": [2, 2, 2, 2],
            "layers": {
                flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
            },
        }

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        calls["student_fwd"] += 1
        num_classes = teacher.fc.weight.shape[0]
        return torch.randn(x.size(0), num_classes, device=x.device)

    def _fake_shallow(*args, **kwargs):
        calls["shallow"] += 1
        return None

    import fmp.distill as distill_module

    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _fake_compute_indices
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _fake_student_fwd
    )
    monkeypatch.setattr(distill_module, "shallow_forward", _fake_shallow)

    local_train(
        model,
        _tiny_train_ds(),
        [0, 1, 2, 3],
        epochs=1,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_scheme_b=True,
        distill_prob=1.0,
        variant_name="w4",
        block_size_G=16,
    )

    assert calls["compute_indices"] == 1, "should compute student channel indices once"
    assert calls["student_fwd"] > 0, "should call student_forward_through_teacher"
    assert calls["shallow"] == 0, "W-variant should NOT use shallow_forward"


def test_local_train_large_alias_uses_width_student_only(monkeypatch) -> None:
    model = build_resnet_submodel(
        NUM_CLASSES,
        resnet_variant_spec("large", num_classes=NUM_CLASSES, block_size_G=16),
        block_size_G=16,
    )
    calls = {"compute_indices": 0, "student_fwd": 0, "shallow": 0}

    def _fake_compute_indices(teacher_model, student_variant, block_size_G):
        del teacher_model, student_variant, block_size_G
        calls["compute_indices"] += 1
        return {
            "stem": torch.arange(16, dtype=torch.long),
            "head": torch.arange(128, dtype=torch.long),
            "layers": {
                flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
            },
        }

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        del stage_indices, early_exit_depths
        calls["student_fwd"] += 1
        return torch.randn(x.size(0), teacher.fc.weight.shape[0], device=x.device)

    def _fake_shallow(*args, **kwargs):
        calls["shallow"] += 1
        return None

    import fmp.distill as distill_module

    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _fake_compute_indices
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _fake_student_fwd
    )
    monkeypatch.setattr(distill_module, "shallow_forward", _fake_shallow)

    local_train(
        model,
        _tiny_train_ds(),
        [0, 1, 2, 3],
        epochs=1,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_scheme_b=True,
        distill_prob=1.0,
        variant_name="large",
        block_size_G=16,
    )

    assert calls["compute_indices"] == 1
    assert calls["student_fwd"] > 0
    assert calls["shallow"] == 0


def test_local_train_d_variant_keeps_random_depth_exit(monkeypatch) -> None:
    """D-variant should use shallow_forward (depth distillation) and should NOT
    invoke compute_student_channel_indices (no width student for D variants)."""
    model = build_resnet_submodel(
        NUM_CLASSES,
        resnet_variant_spec("d4", num_classes=NUM_CLASSES, block_size_G=16),
        block_size_G=16,
    )
    calls = {"compute_indices": 0, "shallow": 0}

    def _fake_compute_indices(teacher_model, student_variant, block_size_G):
        calls["compute_indices"] += 1
        return None

    def _fake_shallow(*args, **kwargs):
        calls["shallow"] += 1
        return torch.zeros(2, NUM_CLASSES)

    import fmp.distill as distill_module

    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _fake_compute_indices
    )
    monkeypatch.setattr(distill_module, "shallow_forward", _fake_shallow)

    local_train(
        model,
        _tiny_train_ds(),
        [0, 1, 2, 3],
        epochs=1,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_scheme_b=True,
        distill_prob=1.0,
        variant_name="d4",
        block_size_G=16,
    )

    assert calls["compute_indices"] == 0, "D-variant should NOT compute width indices"
    assert calls["shallow"] > 0, "D-variant should use shallow_forward"


def test_local_train_wd_variant_combines_width_student_and_random_depth(
    monkeypatch,
) -> None:
    """WD-variant should use shared-parameter width distillation
    (compute_student_channel_indices + student_forward_through_teacher) with
    early_exit_depths set (combining width + depth distillation)."""
    model = build_resnet_submodel(
        NUM_CLASSES,
        ClientSpec(
            n_h=4,
            n_i=4,
            n_layers=10,
            width_ratio=1.0,
            depth=10,
            num_labels=NUM_CLASSES,
            resnet_stage_depths=[3, 3, 2, 2],
        ),
        block_size_G=16,
    )
    calls = {
        "compute_indices": 0,
        "student_fwd": 0,
        "student_fwd_with_exit": 0,
        "last_early_exit": None,
    }

    def _fake_compute_indices(teacher_model, student_variant, block_size_G):
        calls["compute_indices"] += 1
        return {
            "stem": torch.arange(16, dtype=torch.long),
            "head": torch.arange(128, dtype=torch.long),
            "stage_depths": [1, 2, 1, 1],
            "layers": {
                flat_idx: torch.arange(16, dtype=torch.long)
                for flat_idx in range(sum(model.stage_depths))
            },
        }

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        calls["student_fwd"] += 1
        if early_exit_depths is not None:
            calls["student_fwd_with_exit"] += 1
            calls["last_early_exit"] = dict(early_exit_depths)
        num_classes = teacher.fc.weight.shape[0]
        return torch.randn(x.size(0), num_classes, device=x.device)

    import fmp.distill as distill_module

    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _fake_compute_indices
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _fake_student_fwd
    )

    local_train(
        model,
        _tiny_train_ds(),
        [0, 1, 2, 3],
        epochs=1,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_scheme_b=True,
        distill_prob=1.0,
        distill_generator=torch.Generator().manual_seed(1),
        variant_name="wd4",
        block_size_G=16,
    )

    assert calls["compute_indices"] == 1, "should compute student channel indices once"
    assert calls["student_fwd"] > 0, "should call student_forward_through_teacher"
    assert calls["student_fwd_with_exit"] > 0, (
        "WD-variant should pass early_exit_depths"
    )
    assert calls["last_early_exit"] == {0: 1, 1: 1, 2: 1, 3: 1}


def test_resnet_fiarse_wd_arch_keeps_teacher_view_width_student_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    test_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    cfg = FMPConfig(
        arch="resnet_fiarse",
        num_classes=NUM_CLASSES,
        num_clients=4,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=17,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="norm_topk",
        distill_scheme_b=True,
        distill_prob=1.0,
        device_types=[
            {
                "variant": "wd4",
                "width_ratio": 1.0,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )
    calls = {
        "compute_indices_from_importance": 0,
        "student_fwd": 0,
        "student_fwd_with_exit": 0,
    }

    def _fail(*args, **kwargs):
        raise AssertionError("local_mask should not be used on the FIARSE path")

    def _fake_compute_indices_from_importance(
        teacher_model, student_variant, block_size_G, importance_snapshot
    ):
        del teacher_model, student_variant, block_size_G
        assert isinstance(importance_snapshot, dict)
        calls["compute_indices_from_importance"] += 1
        return {
            "stem": torch.arange(16, dtype=torch.long),
            "head": torch.arange(128, dtype=torch.long),
            "layers": {
                flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
            },
        }

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        del stage_indices
        calls["student_fwd"] += 1
        if early_exit_depths is not None:
            calls["student_fwd_with_exit"] += 1
        return torch.randn(x.size(0), teacher.fc.weight.shape[0], device=x.device)

    import fmp.distill as distill_module
    import fmp.local_mask as local_mask_module

    monkeypatch.setattr(local_mask_module, "build_local_mask_plan", _fail)
    monkeypatch.setattr(
        distill_module,
        "compute_student_channel_indices_from_importance",
        _fake_compute_indices_from_importance,
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _fake_student_fwd
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(4, len(train_ds)),
    )

    assert len(history) == 1
    assert calls["compute_indices_from_importance"] > 0
    assert calls["student_fwd"] > 0
    assert calls["student_fwd_with_exit"] > 0


def test_fiarse_width_student_uses_server_importance_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    test_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    cfg = FMPConfig(
        arch="resnet_fiarse",
        num_classes=NUM_CLASSES,
        num_clients=4,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=29,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        distill_scheme_b=True,
        distill_prob=1.0,
        device_types=[
            {
                "variant": "w4",
                "width_ratio": 1.0,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )
    expected_snapshot = {
        "resnet_coupled:stem": [0.9, 0.1, 0.2, 0.3],
        "resnet_coupled:head": [float(i) for i in range(32)],
        **{
            f"resnet_coupled:layer{flat_idx}": [
                float(flat_idx * 100 + group_idx) for group_idx in range(n_groups)
            ]
            for flat_idx, n_groups in {
                0: 4,
                1: 4,
                2: 8,
                3: 8,
                4: 16,
                5: 16,
                6: 32,
                7: 32,
            }.items()
        },
    }
    returned_plan = {
        "stem": torch.arange(16, dtype=torch.long),
        "head": torch.arange(128, dtype=torch.long),
        "stage_depths": [2, 2, 2, 2],
        "layers": {
            flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
        },
    }
    seen = {"local_train_snapshot": None, "helper_snapshot": None}

    class _FakeSelector:
        def select(self, n_want, n_total, context=None):
            del context
            return list(range(min(n_want, n_total)))

        def state_dict(self):
            return {"importance": expected_snapshot}

    import fmp.distill as distill_module
    import fmp.fmp_train as train_module

    original_local_train = train_module.local_train

    def _spy_local_train(*args, **kwargs):
        seen["local_train_snapshot"] = kwargs.get("importance_snapshot")
        return original_local_train(*args, **kwargs)

    def _fake_plan_from_snapshot(
        teacher_model, student_variant, block_size_G, importance_snapshot
    ):
        del teacher_model, student_variant, block_size_G
        seen["helper_snapshot"] = importance_snapshot
        return returned_plan

    def _fail_if_called(*args, **kwargs):
        raise AssertionError(
            "compute_student_channel_indices should not be called for FIARSE width student"
        )

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        del stage_indices, early_exit_depths
        return torch.randn(x.size(0), teacher.fc.weight.shape[0], device=x.device)

    monkeypatch.setattr(
        train_module, "_make_block_selector", lambda *args, **kwargs: _FakeSelector()
    )
    monkeypatch.setattr(train_module, "local_train", _spy_local_train)
    monkeypatch.setattr(
        distill_module,
        "sample_local_width_student_variant",
        lambda variant_name, generator=None: "w1",
    )
    monkeypatch.setattr(
        distill_module,
        "compute_student_channel_indices_from_importance",
        _fake_plan_from_snapshot,
    )
    monkeypatch.setattr(
        distill_module,
        "compute_student_channel_indices",
        _fail_if_called,
    )
    monkeypatch.setattr(
        distill_module,
        "student_forward_through_teacher",
        _fake_student_fwd,
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(4, len(train_ds)),
    )

    assert len(history) == 1
    assert seen["local_train_snapshot"] == expected_snapshot
    assert seen["helper_snapshot"] == expected_snapshot


def test_fiarse_w3_teacher_projects_server_importance_before_local_train(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (4,)),
    )
    test_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (4,)),
    )
    cfg = FMPConfig(
        arch="resnet_fiarse",
        num_classes=NUM_CLASSES,
        num_clients=1,
        sample_frac=1.0,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=31,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        distill_scheme_b=True,
        distill_prob=1.0,
        device_types=[
            {
                "variant": "w3",
                "width_ratio": 0.75,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )
    server_snapshot = {
        "resnet_coupled:stem": [1.0, 2.0, 3.0, 4.0],
        "resnet_coupled:head": [10.0 + i for i in range(32)],
        **{
            f"resnet_coupled:layer{flat_idx}": [
                float(flat_idx * 100 + group_idx) for group_idx in range(n_groups)
            ]
            for flat_idx, n_groups in {
                0: 4,
                1: 4,
                2: 8,
                3: 8,
                4: 16,
                5: 16,
                6: 32,
                7: 32,
            }.items()
        },
    }
    seen: dict[str, dict[str, object] | dict[str, list[float]] | None] = {
        "selection_plan": None,
        "local_train_snapshot": None,
    }

    class _FakeSelector:
        def select(self, n_want, n_total, context=None):
            del context
            return list(range(n_total - n_want, n_total))

        def state_dict(self):
            return {"importance": server_snapshot}

    import fmp.fmp_resnet as resnet_module
    import fmp.fmp_train as train_module

    original_assemble_with_plan_coupled = (
        resnet_module.ResNetBlockPoolWrapper.assemble_with_plan_coupled
    )

    def _recording_assemble_with_plan_coupled(self, *args, **kwargs):
        sub_sd, selection_plan = original_assemble_with_plan_coupled(
            self, *args, **kwargs
        )
        if seen["selection_plan"] is None:
            seen["selection_plan"] = selection_plan
        return sub_sd, selection_plan

    def _spy_local_train(model, train_ds, indices, **kwargs):
        del train_ds
        seen["local_train_snapshot"] = kwargs.get("importance_snapshot")
        state_dict = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        return (
            state_dict,
            len(indices),
            {
                "train_loss": 0.0,
                "train_samples": float(len(indices)),
                "wall_time_sec": 0.0,
            },
        )

    monkeypatch.setattr(
        train_module, "_make_block_selector", lambda *args, **kwargs: _FakeSelector()
    )
    monkeypatch.setattr(
        resnet_module.ResNetBlockPoolWrapper,
        "assemble_with_plan_coupled",
        _recording_assemble_with_plan_coupled,
    )
    monkeypatch.setattr(train_module, "local_train", _spy_local_train)

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(1, len(train_ds)),
    )

    assert len(history) == 1
    assert seen["selection_plan"] is not None
    assert seen["local_train_snapshot"] is not None

    local_snapshot = cast(dict[str, list[float]], seen["local_train_snapshot"])
    selection_plan = cast(dict[str, object], seen["selection_plan"])
    assert local_snapshot is not None
    assert selection_plan is not None

    expected_stem = [
        server_snapshot["resnet_coupled:stem"][group_idx]
        for group_idx in cast(
            dict[str, list[int]], selection_plan["context_selections"]
        )["resnet_coupled:stem"]
    ]
    assert local_snapshot["resnet_coupled:stem"] == expected_stem

    for flat_idx, group_selection in cast(
        dict[int, list[int]], selection_plan["layer_selections"]
    ).items():
        expected_layer = [
            server_snapshot[f"resnet_coupled:layer{flat_idx}"][group_idx]
            for group_idx in group_selection
        ]
        assert local_snapshot[f"resnet_coupled:layer{flat_idx}"] == expected_layer


def test_fiarse_mixed_width_teacher_uses_projected_local_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (4,)),
    )
    test_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (4,)),
    )
    cfg = FMPConfig(
        arch="resnet_fiarse",
        num_classes=NUM_CLASSES,
        num_clients=1,
        sample_frac=1.0,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=37,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        distill_scheme_b=True,
        distill_prob=1.0,
        device_types=[
            {
                "variant": "w3",
                "width_ratio": 0.75,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )
    server_snapshot = {
        "resnet_coupled:stem": [1.0, 10.0, 20.0, 30.0],
        "resnet_coupled:head": [float(i) for i in range(32)],
        **{
            f"resnet_coupled:layer{flat_idx}": [
                float(flat_idx * 100 + group_idx) for group_idx in range(n_groups)
            ]
            for flat_idx, n_groups in {
                0: 4,
                1: 4,
                2: 8,
                3: 8,
                4: 16,
                5: 16,
                6: 32,
                7: 32,
            }.items()
        },
    }
    seen: dict[str, dict[str, list[float]] | None] = {"snapshot": None}

    class _FakeSelector:
        def select(self, n_want, n_total, context=None):
            del context
            return list(range(n_total - n_want, n_total))

        def state_dict(self):
            return {"importance": server_snapshot}

    import fmp.distill as distill_module
    import fmp.fmp_train as train_module

    original_compute_from_importance = getattr(
        distill_module,
        "compute_student_channel_indices_from_importance",
    )

    def _recording_compute_from_importance(
        teacher_model, student_variant, block_size_G, importance_snapshot
    ):
        seen["snapshot"] = importance_snapshot
        return original_compute_from_importance(
            teacher_model,
            student_variant,
            block_size_G,
            importance_snapshot,
        )

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        del stage_indices, early_exit_depths
        return torch.randn(x.size(0), teacher.fc.weight.shape[0], device=x.device)

    monkeypatch.setattr(
        train_module, "_make_block_selector", lambda *args, **kwargs: _FakeSelector()
    )
    monkeypatch.setattr(
        distill_module,
        "sample_local_width_student_variant",
        lambda variant_name, generator=None: "w1",
    )
    monkeypatch.setattr(
        distill_module,
        "compute_student_channel_indices_from_importance",
        _recording_compute_from_importance,
    )
    monkeypatch.setattr(
        distill_module,
        "student_forward_through_teacher",
        _fake_student_fwd,
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(1, len(train_ds)),
    )

    assert len(history) == 1
    snapshot = seen["snapshot"]
    assert snapshot is not None
    assert len(snapshot["resnet_coupled:stem"]) == 3
    assert len(snapshot["resnet_coupled:layer0"]) == 3
    assert len(snapshot["resnet_coupled:layer2"]) == 6
    assert len(snapshot["resnet_coupled:layer4"]) == 12
    assert len(snapshot["resnet_coupled:layer6"]) == 24


def test_local_train_forwards_distill_aux_ce_weight_to_cv_impl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {}

    def _fake_local_train_cv(*args, **kwargs):
        calls["distill_aux_ce_weight"] = kwargs.get("distill_aux_ce_weight")
        return {}, 4, {"train_loss": 0.0, "train_samples": 4.0, "wall_time_sec": 0.0}

    import fmp.fmp_train as train_module

    monkeypatch.setattr(train_module, "_local_train_cv", _fake_local_train_cv)

    local_train(
        object(),
        _tiny_train_ds(),
        [0, 1, 2, 3],
        epochs=1,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_aux_ce_weight=0.25,
    )

    assert calls == {"distill_aux_ce_weight": 0.25}


def test_run_fmp_forwards_distill_aux_ce_weight_to_local_train(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    test_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    cfg = FMPConfig(
        arch="resnet_fiarse",
        num_classes=NUM_CLASSES,
        num_clients=4,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=19,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        distill_scheme_b=True,
        distill_prob=1.0,
        distill_aux_ce_weight=0.35,
        device_types=[
            {
                "variant": "w4",
                "width_ratio": 1.0,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )
    calls = []

    def _fake_local_train(model, train_ds, indices, **kwargs):
        calls.append(kwargs.get("distill_aux_ce_weight"))
        state_dict = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        return (
            state_dict,
            len(indices),
            {
                "train_loss": 0.0,
                "train_samples": float(len(indices)),
                "wall_time_sec": 0.0,
            },
        )

    import fmp.fmp_train as train_module

    monkeypatch.setattr(train_module, "local_train", _fake_local_train)

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(4, len(train_ds)),
    )

    assert len(history) == 1
    assert calls and all(v == 0.35 for v in calls)


def test_fiarse_recomputes_server_importance_after_each_aggregate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FIARSE should refresh server importance after aggregate updates the pool."""
    train_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    test_ds = TensorDataset(
        torch.randn(8, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (8,)),
    )
    cfg = FMPConfig(
        arch="resnet_fiarse",
        num_classes=NUM_CLASSES,
        num_clients=4,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=2,
        lr=0.01,
        seed=23,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="norm_topk",
        distill_scheme_b=True,
        distill_prob=1.0,
        device_types=[
            {
                "variant": "w4",
                "width_ratio": 1.0,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 1.0,
            }
        ],
    )
    events: list[str] = []

    import fmp.fmp_resnet as resnet_module
    import fmp.module_pool as module_pool_module

    _original_set_importance = resnet_module.set_resnet_block_importance
    _original_aggregate = module_pool_module.BlockPool.aggregate

    def _counting_set_importance(pool, selector, context_prefix="resnet_coupled"):
        events.append("refresh")
        return _original_set_importance(pool, selector, context_prefix=context_prefix)

    def _recording_aggregate(self, *args, **kwargs):
        events.append("aggregate")
        return _original_aggregate(self, *args, **kwargs)

    monkeypatch.setattr(
        resnet_module, "set_resnet_block_importance", _counting_set_importance
    )
    monkeypatch.setattr(module_pool_module.BlockPool, "aggregate", _recording_aggregate)

    def _fake_compute_indices(teacher_model, student_variant, block_size_G):
        return {
            "stem": torch.arange(16, dtype=torch.long),
            "head": torch.arange(128, dtype=torch.long),
            "layers": {
                flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
            },
        }

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        return torch.randn(x.size(0), teacher.fc.weight.shape[0], device=x.device)

    import fmp.distill as distill_module

    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _fake_compute_indices
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _fake_student_fwd
    )

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_uniform_partition(4, len(train_ds)),
    )

    assert len(history) == 1
    assert events.count("refresh") >= 2, (
        "Expected initial selector importance setup plus a post-aggregate refresh "
        f"for FIARSE, got event trace {events!r}."
    )
    assert events.count("aggregate") == 1, (
        f"Expected one aggregate event, got {events!r}."
    )
    aggregate_idx = events.index("aggregate")
    assert aggregate_idx < len(events) - 1 and events[aggregate_idx + 1] == "refresh", (
        "Expected FIARSE to refresh selector importance immediately after aggregate, "
        f"got event trace {events!r}."
    )


def test_fiarse_wd_projected_snapshot_remaps_local_layer_ids() -> None:
    teacher = build_resnet_submodel(
        NUM_CLASSES,
        resnet_variant_spec("wd4", num_classes=NUM_CLASSES, block_size_G=16),
        block_size_G=16,
    )
    selector = FixedImportanceSelector()
    pool = ResNetBlockPoolWrapper.from_model(
        teacher,
        build_resnet_schema(num_classes=NUM_CLASSES, block_size_G=16),
    )
    set_fixed_selector_importance(pool, selector)

    wd3_spec = resnet_variant_spec("wd3", num_classes=NUM_CLASSES, block_size_G=16)
    wd3_state_dict, selection_plan = pool.assemble_with_plan_coupled(
        wd3_spec,
        block_selector=selector,
    )
    wd3_teacher = build_resnet_submodel(NUM_CLASSES, wd3_spec, block_size_G=16)
    wd3_teacher.load_state_dict(wd3_state_dict, strict=True)

    import fmp.fmp_train as train_module

    broken_selection_plan = dict(selection_plan)
    broken_selection_plan["layer_map"] = dict(selection_plan["layer_map"])
    broken_selection_plan["layer_map"].pop(2)

    with pytest.raises(
        ValueError, match="missing local layer remap for projected context"
    ):
        train_module._project_importance_snapshot_to_client_teacher(
            selector,
            broken_selection_plan,
        )

    projected = train_module._project_importance_snapshot_to_client_teacher(
        selector,
        selection_plan,
    )

    projected_layer_keys = sorted(
        key for key in projected if key.startswith("resnet_coupled:layer")
    )
    expected_layer_keys = [f"resnet_coupled:layer{idx}" for idx in range(6)]

    assert projected_layer_keys == expected_layer_keys
    assert "resnet_coupled:layer1" in projected
    assert "resnet_coupled:layer2" in projected
    assert "resnet_coupled:layer4" in projected
    assert "resnet_coupled:layer6" not in projected
    assert "resnet_coupled:layer7" not in projected

    plan = compute_student_channel_indices_from_importance(
        wd3_teacher,
        "wd1",
        block_size_G=16,
        importance_snapshot=projected,
    )

    assert plan is not None
    assert plan["stage_depths"] == [1, 1, 1, 1]
    assert set(projected) == set(expected_layer_keys).union(
        {
            "resnet_coupled:stem",
            "resnet_coupled:head",
        }
    )


def test_width_student_uses_bidirectional_kd(monkeypatch) -> None:
    """Width-student path should include both KD(student, teacher.detach()) and
    KD(teacher, student.detach()) — two KD calls per distilled batch."""
    model = build_resnet_submodel(
        NUM_CLASSES,
        resnet_variant_spec("w4", num_classes=NUM_CLASSES, block_size_G=16),
        block_size_G=16,
    )
    kd_call_count = {"count": 0}

    def _fake_compute_indices(teacher_model, student_variant, block_size_G):
        return {
            "stem": torch.arange(16, dtype=torch.long),
            "head": torch.arange(128, dtype=torch.long),
            "stage_depths": [2, 2, 2, 2],
            "layers": {
                flat_idx: torch.arange(16, dtype=torch.long) for flat_idx in range(8)
            },
        }

    def _fake_student_fwd(teacher, x, stage_indices, early_exit_depths=None):
        return torch.randn(
            x.size(0), teacher.fc.weight.shape[0], device=x.device, requires_grad=True
        )

    import fmp.distill as distill_module

    _original_kd = distill_module.kd_loss

    def _counting_kd(logits_s, logits_t, temperature=4.0):
        kd_call_count["count"] += 1
        return _original_kd(logits_s, logits_t, temperature)

    monkeypatch.setattr(
        distill_module, "compute_student_channel_indices", _fake_compute_indices
    )
    monkeypatch.setattr(
        distill_module, "student_forward_through_teacher", _fake_student_fwd
    )
    monkeypatch.setattr(distill_module, "kd_loss", _counting_kd)

    train_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (4,)),
    )
    local_train(
        model,
        train_ds,
        [0, 1, 2, 3],
        epochs=1,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_scheme_b=True,
        distill_prob=1.0,
        variant_name="w4",
        block_size_G=16,
    )

    n_batches = 2  # 4 samples, batch_size=2
    assert kd_call_count["count"] == n_batches * 2, (
        f"Expected {n_batches * 2} kd_loss calls (bidirectional), "
        f"got {kd_call_count['count']}"
    )


def test_depth_student_uses_bidirectional_kd(monkeypatch) -> None:
    """Depth-student (shallow_forward) path should include both KD directions."""
    model = build_resnet_submodel(
        NUM_CLASSES,
        resnet_variant_spec("d4", num_classes=NUM_CLASSES, block_size_G=16),
        block_size_G=16,
    )
    kd_call_count = {"count": 0}

    import fmp.distill as distill_module

    _original_kd = distill_module.kd_loss

    def _counting_kd(logits_s, logits_t, temperature=4.0):
        kd_call_count["count"] += 1
        return _original_kd(logits_s, logits_t, temperature)

    def _fake_shallow(model, x, generator=None):
        return torch.randn(x.size(0), NUM_CLASSES, requires_grad=True)

    monkeypatch.setattr(distill_module, "kd_loss", _counting_kd)
    monkeypatch.setattr(distill_module, "shallow_forward", _fake_shallow)

    train_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, NUM_CLASSES, (4,)),
    )
    local_train(
        model,
        train_ds,
        [0, 1, 2, 3],
        epochs=1,
        batch_size=2,
        lr=0.01,
        momentum=0.0,
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_workers=0,
        distill_scheme_b=True,
        distill_prob=1.0,
        variant_name="d4",
        block_size_G=16,
    )

    n_batches = 2  # 4 samples, batch_size=2
    assert kd_call_count["count"] == n_batches * 2, (
        f"Expected {n_batches * 2} kd_loss calls (bidirectional), "
        f"got {kd_call_count['count']}"
    )
