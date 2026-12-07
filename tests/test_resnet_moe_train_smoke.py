"""Task 5: fmp_train.py dispatch for arch='resnet_moe' — smoke tests.

Requirements:
- run_fmp() with arch='resnet_moe' runs 2 rounds without crashing.
- Returns a history list with correct keys.
- distill_scheme_a/b raises ValueError (not silently ignored).
- All 4 device-type variants are evaluated each round.
"""
import pytest
import torch
from torch.utils.data import TensorDataset

from fmp.fmp_train import FMPConfig, run_fmp


NUM_CLASSES = 10
NUM_CLIENTS = 8
IMG_H = IMG_W = 32
N_TRAIN = 80    # 10 per client
N_TEST  = 40


def _make_tiny_datasets():
    train_ds = TensorDataset(
        torch.randn(N_TRAIN, 3, IMG_H, IMG_W),
        torch.randint(0, NUM_CLASSES, (N_TRAIN,)),
    )
    test_ds = TensorDataset(
        torch.randn(N_TEST, 3, IMG_H, IMG_W),
        torch.randint(0, NUM_CLASSES, (N_TEST,)),
    )
    return train_ds, test_ds


def _uniform_partition(n_clients, n_samples):
    """Uniform IID partition: each client gets n_samples // n_clients samples."""
    per = n_samples // n_clients
    return [list(range(i * per, (i + 1) * per)) for i in range(n_clients)]


@pytest.fixture(scope="module")
def tiny_data():
    return _make_tiny_datasets()


# ────────────────────────────────────────────────────────────────────
# Basic smoke: 2 rounds, CPU, all 4 tiers
# ────────────────────────────────────────────────────────────────────

def test_run_fmp_resnet_moe_smoke(tiny_data):
    """run_fmp() with arch='resnet_moe' must complete 2 rounds."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        dataset="cifar10",
        arch="resnet_moe",
        num_classes=NUM_CLASSES,
        num_clients=NUM_CLIENTS,
        sample_frac=0.5,
        rounds=2,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        momentum=0.9,
        weight_decay=1e-4,
        lr_decay=1.0,
        grad_clip=0.0,
        seed=42,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        device_types=[
            {"variant": "tiny",  "proportion": 0.25},
            {"variant": "small", "proportion": 0.25},
            {"variant": "base",  "proportion": 0.25},
            {"variant": "large", "proportion": 0.25},
        ],
    )
    partition = _uniform_partition(NUM_CLIENTS, N_TRAIN)

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=partition,
    )

    assert len(history) == 2, f"Expected 2 rounds in history, got {len(history)}"
    for row in history:
        assert "round" in row
        assert "avg_submodel_acc" in row
        for variant in ["tiny", "small", "base", "large"]:
            assert f"acc_{variant}" in row, f"Missing acc_{variant} in history row"


def test_run_fmp_resnet_moe_random_selector(tiny_data):
    """random selector must also produce valid history."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        arch="resnet_moe",
        num_classes=NUM_CLASSES,
        num_clients=NUM_CLIENTS,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=0,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="random",
        device_types=[
            {"variant": "tiny",  "proportion": 0.5},
            {"variant": "large", "proportion": 0.5},
        ],
    )
    partition = _uniform_partition(NUM_CLIENTS, N_TRAIN)
    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=partition,
    )
    assert len(history) == 1


def test_run_fmp_resnet_moe_async(tiny_data):
    """async agg_mode must also run without error."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        arch="resnet_moe",
        num_classes=NUM_CLASSES,
        num_clients=NUM_CLIENTS,
        sample_frac=0.5,
        rounds=2,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=1,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="async",
        async_min_updates=2,
        async_max_staleness=5,
        block_selector="prefix",
        device_types=[
            {"variant": "tiny",  "proportion": 0.5},
            {"variant": "base",  "proportion": 0.5},
        ],
    )
    partition = _uniform_partition(NUM_CLIENTS, N_TRAIN)
    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=partition,
    )
    assert len(history) == 2


# ────────────────────────────────────────────────────────────────────
# distill_scheme_a/b must be blocked for resnet_moe
# ────────────────────────────────────────────────────────────────────

def test_distill_scheme_rejected_for_resnet_moe():
    """distill_scheme in config must raise ValueError for resnet_moe."""
    from fmp.fmp_train import FMPConfig, _build_pool
    cfg = FMPConfig(arch="resnet_moe", num_classes=10)
    cfg.distill_scheme = "a"      # inject the field
    with pytest.raises(ValueError, match="distill"):
        _build_pool(cfg)
