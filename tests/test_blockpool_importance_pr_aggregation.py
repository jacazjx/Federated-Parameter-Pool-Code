from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmp.module_pool import (
    BlockPool,
    ClientSpec,
    DimSpec,
    ParamDim,
    ParamMapping,
    PoolSchema,
    PoolTypeSpec,
)


EPS = 1e-6


def _build_single_block_pool() -> BlockPool:
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    schema = PoolSchema(
        pool_types={
            "w": PoolTypeSpec(
                name="w",
                dims=[
                    DimSpec(role=ParamDim.FIXED, full_size=1, block_size=1),
                    DimSpec(role=ParamDim.HIDDEN, full_size=2, block_size=2),
                ],
                is_layered=False,
            )
        },
        param_map={"weight": ParamMapping(pool_type="w", layer_idx=None)},
        n_layers=1,
    )
    return BlockPool.from_model(model, schema)


def _set_importance_contributions(
    pool: BlockPool,
    *entries: tuple[torch.Tensor, float],
    total_weight: float | None = None,
) -> None:
    pool._importance_agg_buf = {
        "w": {
            (0, 0): [
                (delta.reshape(1, 2).clone().float(), weight) for delta, weight in entries
            ]
        }
    }
    pool._importance_total_weight = (
        float(total_weight)
        if total_weight is not None
        else sum(weight for _, weight in entries)
    )


def _block_value(pool: BlockPool) -> torch.Tensor:
    return pool.pools["w"][(0, 0)].clone().float().reshape(-1)


def _fedavg(delta_a: torch.Tensor, delta_b: torch.Tensor, wa: float = 1.0, wb: float = 1.0) -> torch.Tensor:
    total = wa + wb
    return (wa * delta_a + wb * delta_b) / total


def test_importance_pr_sync_rewards_larger_projection_than_fedavg() -> None:
    pool = _build_single_block_pool()
    delta_a = torch.tensor([2.0, 0.0])
    delta_b = torch.tensor([0.2, 1.0])
    fedavg = _fedavg(delta_a, delta_b)

    _set_importance_contributions(pool, (delta_a, 1.0), (delta_b, 1.0))

    pool.aggregate(
        mode="importance_pr_sync",
        importance_tau=1.0,
        importance_alpha=1.0,
        importance_beta=1.0,
        importance_eps=1e-12,
        importance_k0=0.25,
    )

    actual = _block_value(pool)
    assert actual[0].item() > fedavg[0].item() + EPS
    assert actual[0].item() > actual[1].item()


def test_importance_pr_sync_penalizes_larger_residual() -> None:
    pool = _build_single_block_pool()
    delta_a = torch.tensor([2.0, 0.5])
    delta_b = torch.tensor([0.3, 1.5])
    fedavg = _fedavg(delta_a, delta_b)

    _set_importance_contributions(pool, (delta_a, 1.0), (delta_b, 1.0))

    pool.aggregate(
        mode="importance_pr_sync",
        importance_tau=1.0,
        importance_alpha=1.0,
        importance_beta=1.0,
        importance_eps=1e-12,
        importance_k0=0.25,
    )

    actual = _block_value(pool)
    assert actual[1].item() < fedavg[1].item() - EPS
    assert torch.dist(actual, delta_a) < torch.dist(actual, delta_b)


def test_importance_pr_sync_degenerates_to_fedavg_when_reference_is_near_zero() -> None:
    pool = _build_single_block_pool()
    delta_a = torch.tensor([1.0, 0.0])
    delta_b = torch.tensor([-1.0, 0.0])
    fedavg = _fedavg(delta_a, delta_b)

    _set_importance_contributions(pool, (delta_a, 1.0), (delta_b, 1.0))

    pool.aggregate(
        mode="importance_pr_sync",
        importance_tau=1.0,
        importance_alpha=1.0,
        importance_beta=1.0,
        importance_eps=1e-12,
        importance_k0=0.25,
    )

    actual = _block_value(pool)
    assert torch.allclose(actual, fedavg, atol=EPS, rtol=0.0)


def test_importance_pr_sync_rejects_negative_alpha() -> None:
    pool = _build_single_block_pool()
    _set_importance_contributions(
        pool,
        (torch.tensor([1.0, 0.0]), 1.0),
        (torch.tensor([0.2, 1.0]), 1.0),
    )

    with pytest.raises(ValueError, match="importance_alpha"):
        pool.aggregate(
            mode="importance_pr_sync",
            importance_tau=1.0,
            importance_alpha=-1.0,
            importance_beta=1.0,
            importance_eps=1e-12,
            importance_k0=0.25,
        )


def test_importance_ccpr_sync_rejects_non_positive_k0() -> None:
    pool = _build_single_block_pool()
    _set_importance_contributions(
        pool,
        (torch.tensor([1.0, 0.0]), 1.0),
        (torch.tensor([0.2, 1.0]), 1.0),
    )

    with pytest.raises(ValueError, match="importance_k0"):
        pool.aggregate(
            mode="importance_ccpr_sync",
            importance_tau=1.0,
            importance_alpha=1.0,
            importance_beta=1.0,
            importance_eps=1e-12,
            importance_k0=0.0,
        )


def test_importance_pr_sync_rejects_non_finite_tau() -> None:
    pool = _build_single_block_pool()
    _set_importance_contributions(
        pool,
        (torch.tensor([1.0, 0.0]), 1.0),
        (torch.tensor([0.2, 1.0]), 1.0),
    )

    with pytest.raises(ValueError, match="importance_tau"):
        pool.aggregate(
            mode="importance_pr_sync",
            importance_tau=float("nan"),
            importance_alpha=1.0,
            importance_beta=1.0,
            importance_eps=1e-12,
            importance_k0=0.25,
        )


def test_submit_rejects_non_positive_weight() -> None:
    pool = _build_single_block_pool()
    with pytest.raises(ValueError, match="weight"):
        pool.submit(
            {"weight": torch.zeros(1, 2)},
            spec=ClientSpec(n_h=1, n_i=1, n_layers=1),
            weight=0.0,
        )


def test_load_state_dict_rejects_invalid_block_key_literal() -> None:
    pool = _build_single_block_pool()
    with pytest.raises(ValueError, match="block key"):
        pool.load_state_dict(
            {
                "pools": {"w": {"not-a-tuple": torch.zeros(1, 2)}},
                "n_layers": 1,
            }
        )


@pytest.mark.parametrize(
    ("total_weight", "expected_relation"),
    [
        (1000.0, "closer_to_fedavg"),
        (5.0, "closer_to_b3"),
    ],
)
def test_importance_ccpr_sync_interpolates_between_fedavg_and_b3(
    total_weight: float, expected_relation: str
) -> None:
    delta_a = torch.tensor([2.0, 0.0])
    delta_b = torch.tensor([0.2, 1.0])
    fedavg = _fedavg(delta_a, delta_b, wa=4.0, wb=1.0)

    b3_pool = _build_single_block_pool()
    _set_importance_contributions(b3_pool, (delta_a, 4.0), (delta_b, 1.0), total_weight=5.0)
    b3_pool.aggregate(
        mode="importance_pr_sync",
        importance_tau=0.5,
        importance_alpha=1.0,
        importance_beta=1.0,
        importance_eps=1e-12,
        importance_k0=0.25,
    )
    b3_value = _block_value(b3_pool)

    ccpr_pool = _build_single_block_pool()
    _set_importance_contributions(
        ccpr_pool,
        (delta_a, 4.0),
        (delta_b, 1.0),
        total_weight=total_weight,
    )
    ccpr_pool.aggregate(
        mode="importance_ccpr_sync",
        importance_tau=0.5,
        importance_alpha=1.0,
        importance_beta=1.0,
        importance_eps=1e-12,
        importance_k0=0.25,
    )
    actual = _block_value(ccpr_pool)

    dist_to_fedavg = torch.dist(actual, fedavg)
    dist_to_b3 = torch.dist(actual, b3_value)

    if expected_relation == "closer_to_fedavg":
        assert dist_to_fedavg < dist_to_b3
    else:
        assert dist_to_b3 < dist_to_fedavg
