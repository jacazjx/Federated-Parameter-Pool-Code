from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fmp.fmp_train as ft
from fmp.fmp_train import FMPConfig


def _fake_model() -> MagicMock:
    m = MagicMock()
    m.load_state_dict = MagicMock()
    m.to = MagicMock(return_value=m)
    m.cpu = MagicMock(return_value=m)
    return m


def test_random_selector_reports_min_max_mean():
    cfg = FMPConfig(arch="resnet", block_selector="random", random_eval_draws=3)
    pool = MagicMock()
    pool.assemble.side_effect = [{"w": 1}, {"w": 2}, {"w": 3}]
    spec = MagicMock()
    loader = MagicMock()
    device = torch.device("cpu")

    models = [_fake_model(), _fake_model(), _fake_model()]
    model_iter = iter(models)

    with patch.object(ft, "_build_submodel", side_effect=lambda *a, **k: next(model_iter)), \
         patch.object(ft, "evaluate", side_effect=[(1.0, 0.50), (0.8, 0.70), (0.6, 0.60)]):
        metrics = ft._evaluate_variant_metrics(
            cfg=cfg,
            pool=pool,
            spec=spec,
            vname="tiny",
            test_loader=loader,
            device=device,
            is_nlp=False,
            is_lora=False,
            eval_seed_base=1234,
        )

    assert abs(metrics["acc_mean"] - 0.60) < 1e-8
    assert abs(metrics["acc_min"] - 0.50) < 1e-8
    assert abs(metrics["acc_max"] - 0.70) < 1e-8
    assert abs(metrics["loss_mean"] - 0.80) < 1e-8
    assert metrics["draws"] == 3


def test_prefix_selector_uses_single_eval_draw():
    cfg = FMPConfig(arch="resnet", block_selector="prefix", random_eval_draws=10)
    pool = MagicMock()
    pool.assemble.return_value = {"w": 1}
    spec = MagicMock()
    loader = MagicMock()
    device = torch.device("cpu")

    with patch.object(ft, "_build_submodel", return_value=_fake_model()), \
         patch.object(ft, "evaluate", return_value=(0.9, 0.55)):
        metrics = ft._evaluate_variant_metrics(
            cfg=cfg,
            pool=pool,
            spec=spec,
            vname="tiny",
            test_loader=loader,
            device=device,
            is_nlp=False,
            is_lora=False,
            eval_seed_base=1234,
        )

    assert metrics["draws"] == 1
    assert abs(metrics["acc_mean"] - 0.55) < 1e-8
    assert abs(metrics["acc_min"] - 0.55) < 1e-8
    assert abs(metrics["acc_max"] - 0.55) < 1e-8


def main() -> int:
    tests = [
        test_random_selector_reports_min_max_mean,
        test_prefix_selector_uses_single_eval_draw,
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
