from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import fmp.fmp_train as fmp_train_module
from fmp.fmp_decoder import (
    DecoderBlockPoolWrapper,
    build_decoder_backbone,
    build_decoder_schema,
    decoder_variant_spec,
)
from fmp.fmp_resnet import (
    ResNetBlockPoolWrapper,
    build_resnet_backbone,
    build_resnet_schema,
    resnet_variant_spec,
)
from fmp.fmp_vgg import (
    VGGBlockPoolWrapper,
    build_vgg_backbone,
    build_vgg_schema,
    vgg_variant_spec,
)
from fmp.fmp_train import FMPConfig, _pool_aggregate_kwargs, load_fmp_config, run_fmp


def _tiny_partition(n_clients: int, n_samples: int) -> list[list[int]]:
    per_client = n_samples // n_clients
    return [list(range(i * per_client, (i + 1) * per_client)) for i in range(n_clients)]


@pytest.mark.parametrize(
    "config_name",
    [
        "fmp_resnet_fiarse_cifar10_W.json",
        "fmp_resnet_fiarse_cifar10_WD.json",
    ],
)
def test_fiarse_uses_importance_sync_aggregation(
    monkeypatch: pytest.MonkeyPatch,
    config_name: str,
) -> None:
    config_path = _root / "experiments" / config_name
    with config_path.open() as handle:
        raw_cfg = json.load(handle)

    assert raw_cfg["agg_mode"] == "importance_sync"
    assert "agg_tau" in raw_cfg

    cfg = load_fmp_config(config_path)
    cfg.rounds = 1
    cfg.num_clients = 2
    cfg.sample_frac = 0.5
    cfg.local_epochs = 1
    cfg.batch_size = 2
    cfg.device = "cpu"
    cfg.num_workers = 0

    train_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, cfg.num_classes, (4,)),
    )
    test_ds = TensorDataset(
        torch.randn(4, 3, 32, 32),
        torch.randint(0, cfg.num_classes, (4,)),
    )
    seen: dict[str, float | str | None] = {}

    def _fake_local_train(model, train_ds, indices, **kwargs):
        del train_ds, kwargs
        state_dict = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        return state_dict, len(indices), {"train_loss": 0.0}

    def _fake_evaluate(*args, **kwargs):
        del args, kwargs
        return 0.0, 0.0

    def _spy_aggregate(self, mode: str = "sync", **kwargs) -> None:
        del self
        seen["mode"] = mode
        seen["importance_tau"] = kwargs.get("importance_tau")

    monkeypatch.setattr(fmp_train_module, "local_train", _fake_local_train)
    monkeypatch.setattr(fmp_train_module, "evaluate", _fake_evaluate)
    monkeypatch.setattr(ResNetBlockPoolWrapper, "aggregate", _spy_aggregate)

    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=_tiny_partition(cfg.num_clients, len(train_ds)),
    )

    assert len(history) == 1
    assert seen == {
        "mode": "importance_sync",
        "importance_tau": raw_cfg["agg_tau"],
    }


@pytest.mark.parametrize(
    "agg_mode",
    ["importance_sync", "importance_pr_sync", "importance_ccpr_sync"],
)
def test_resnet_wrapper_submit_forwards_agg_mode(monkeypatch, agg_mode: str) -> None:
    wrapper = ResNetBlockPoolWrapper.from_model(
        build_resnet_backbone(num_classes=10),
        build_resnet_schema(num_classes=10, block_size_G=16),
    )
    spec = resnet_variant_spec("tiny", num_classes=10, block_size_G=16)
    calls = {}

    def _fake_submit(*args, **kwargs):
        calls["agg_mode"] = kwargs.get("agg_mode")
        calls["current_round"] = kwargs.get("current_round")

    monkeypatch.setattr(wrapper.pool, "submit", _fake_submit)

    wrapper.submit({}, spec, current_round=3, agg_mode=agg_mode)

    assert calls == {"agg_mode": agg_mode, "current_round": 3}


@pytest.mark.parametrize(
    "agg_mode",
    ["importance_sync", "importance_pr_sync", "importance_ccpr_sync"],
)
def test_resnet_wrapper_submit_with_plan_uses_importance_path(
    monkeypatch, agg_mode: str
) -> None:
    wrapper = ResNetBlockPoolWrapper.from_model(
        build_resnet_backbone(num_classes=10),
        build_resnet_schema(num_classes=10, block_size_G=16),
    )
    spec = resnet_variant_spec("w1", num_classes=10, block_size_G=16)
    sub_sd, selection_plan = wrapper.assemble_with_plan_coupled(spec)
    calls = {"importance": 0}

    def _fake_submit_blocks_importance(*args, **kwargs):
        calls["importance"] += 1

    import fmp.fmp_resnet as resnet_module

    monkeypatch.setattr(
        resnet_module, "_submit_blocks_importance", _fake_submit_blocks_importance
    )

    wrapper.submit_with_plan(
        sub_sd,
        spec,
        selection_plan,
        current_round=3,
        agg_mode=agg_mode,
    )

    assert calls["importance"] > 0


def test_vgg_wrapper_submit_forwards_agg_mode(monkeypatch) -> None:
    wrapper = VGGBlockPoolWrapper.from_model(
        build_vgg_backbone(num_classes=10),
        build_vgg_schema(num_classes=10),
    )
    spec = vgg_variant_spec("tiny", num_classes=10)
    calls = {}

    def _fake_submit(*args, **kwargs):
        calls["agg_mode"] = kwargs.get("agg_mode")
        calls["current_round"] = kwargs.get("current_round")

    monkeypatch.setattr(wrapper.pool, "submit", _fake_submit)

    wrapper.submit({}, spec, current_round=5, agg_mode="async")

    assert calls == {"agg_mode": "async", "current_round": 5}


def test_decoder_wrapper_submit_forwards_agg_mode(monkeypatch) -> None:
    wrapper = DecoderBlockPoolWrapper.from_model(
        build_decoder_backbone(vocab_size=100, num_classes=97),
        build_decoder_schema(vocab_size=100, num_classes=97),
    )
    spec = decoder_variant_spec("tiny", num_classes=97)
    calls = {}

    def _fake_submit(*args, **kwargs):
        calls["agg_mode"] = kwargs.get("agg_mode")
        calls["current_round"] = kwargs.get("current_round")

    monkeypatch.setattr(wrapper.pool, "submit", _fake_submit)

    wrapper.submit({}, spec, current_round=7, agg_mode="sync")

    assert calls == {"agg_mode": "sync", "current_round": 7}


@pytest.mark.parametrize(
    "agg_mode",
    ["importance_pr_sync", "importance_ccpr_sync"],
)
def test_pool_aggregate_kwargs_include_new_importance_parameters(agg_mode: str) -> None:
    cfg = FMPConfig(
        agg_mode=agg_mode,
        agg_tau=0.7,
        agg_alpha=1.2,
        agg_beta=0.4,
        agg_eps=1e-9,
        agg_k0=0.3,
    )

    kwargs = _pool_aggregate_kwargs(cfg, current_round=11)

    assert kwargs == {
        "mode": agg_mode,
        "min_updates": cfg.async_min_updates,
        "max_staleness": cfg.async_max_staleness,
        "current_round": 11,
        "importance_tau": 0.7,
        "importance_alpha": 1.2,
        "importance_beta": 0.4,
        "importance_eps": 1e-9,
        "importance_k0": 0.3,
    }
