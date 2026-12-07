"""Task 2: fmp_train.py dispatch for arch='resnet_coupled' — smoke tests.

Requirements:
- run_fmp() with arch='resnet_coupled' runs 2 rounds without crashing.
- Returns a history list with correct keys.
- All 4 device-type variants are evaluated each round.
- Works with random, uniform, and balanced block selectors.

Run:
    cd mycode && python -m pytest tests/test_resnet_coupled_train_smoke.py -v
"""

import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from fmp.fmp_train import FMPConfig, run_fmp


NUM_CLASSES = 10
NUM_CLIENTS = 8
IMG_H = IMG_W = 32
N_TRAIN = 80  # 10 per client
N_TEST = 40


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
    per = n_samples // n_clients
    return [list(range(i * per, (i + 1) * per)) for i in range(n_clients)]


@pytest.fixture(scope="module")
def tiny_data():
    return _make_tiny_datasets()


# ────────────────────────────────────────────────────────────────────
# Basic smoke: 2 rounds, CPU, all 4 tiers, random selector
# ────────────────────────────────────────────────────────────────────


def test_run_fmp_resnet_coupled_smoke_random(tiny_data):
    """run_fmp() with arch='resnet_coupled' + random selector must complete 2 rounds."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        dataset="cifar10",
        arch="resnet_coupled",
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
        block_selector="random",
        device_types=[
            {"variant": "tiny", "proportion": 0.25},
            {"variant": "small", "proportion": 0.25},
            {"variant": "base", "proportion": 0.25},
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


def test_run_fmp_resnet_coupled_balanced_selector(tiny_data):
    """balanced selector must also produce valid history."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        arch="resnet_coupled",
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
        block_selector="balanced",
        device_types=[
            {"variant": "tiny", "proportion": 0.5},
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


def test_run_fmp_resnet_coupled_async(tiny_data):
    """async agg_mode must also run without error."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        arch="resnet_coupled",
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
        block_selector="random",
        device_types=[
            {"variant": "tiny", "proportion": 0.5},
            {"variant": "base", "proportion": 0.5},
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


@pytest.mark.parametrize(
    "agg_mode",
    ["importance_pr_sync", "importance_ccpr_sync"],
)
def test_run_fmp_resnet_coupled_importance_family_smoke(tiny_data, agg_mode: str):
    """new importance-family agg_mode values must run for resnet_coupled."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=NUM_CLIENTS,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=13,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode=agg_mode,
        agg_tau=0.8,
        agg_alpha=1.0,
        agg_beta=1.0,
        agg_eps=1e-12,
        agg_k0=0.25,
        block_selector="random",
        device_types=[
            {"variant": "tiny", "proportion": 0.5},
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
    assert "round" in history[0]
    assert "avg_submodel_acc" in history[0]


def test_run_fmp_resnet_coupled_prefix_unchanged(tiny_data):
    """prefix selector must still work for resnet_coupled (fallback to standard behavior)."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=NUM_CLIENTS,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=5,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="prefix",
        device_types=[
            {"variant": "tiny", "proportion": 0.5},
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


def test_run_fmp_resnet_coupled_norm_topk_mainline(tiny_data):
    """fixed-G importance mainline selector must run for WD configs."""
    train_ds, test_ds = tiny_data
    cfg = FMPConfig(
        arch="resnet_coupled",
        num_classes=NUM_CLASSES,
        num_clients=NUM_CLIENTS,
        sample_frac=0.5,
        rounds=1,
        local_epochs=1,
        batch_size=10,
        lr=0.01,
        seed=9,
        device="cpu",
        num_workers=0,
        optimizer="sgd",
        agg_mode="sync",
        block_selector="norm_topk",
        distill_scheme_b=True,
        device_types=[
            {
                "variant": "wd1",
                "width_ratio": 0.25,
                "stage_depths": [1, 1, 1, 1],
                "proportion": 0.5,
            },
            {
                "variant": "wd4",
                "width_ratio": 1.0,
                "stage_depths": [2, 2, 2, 2],
                "proportion": 0.5,
            },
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
