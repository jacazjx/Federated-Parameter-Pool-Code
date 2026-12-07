from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from fmp.fmp_resnet import LARGE_WIDTHS, build_resnet_submodel, resnet_variant_spec
from fmp.fmp_train import FMPConfig, _get_variant_spec


def test_resnet_named_variants_use_exact_width_ratios() -> None:
    expected = {
        "tiny": 0.25,
        "small": 0.5,
        "base": 0.75,
        "large": 1.0,
    }

    for variant, width_ratio in expected.items():
        spec = resnet_variant_spec(variant, block_size_G=8)

        assert spec.width_ratio == width_ratio


def test_resnet_override_spec_uses_width_ratio_as_source_of_truth() -> None:
    cfg = FMPConfig(arch="resnet", block_size_G=8, num_classes=10)
    dt = {
        "variant": "wd2",
        "width_ratio": 0.5,
        "n_h": 3,
        "stage_depths": [2, 2, 1, 1],
        "proportion": 0.25,
    }

    spec = _get_variant_spec(cfg, dt["variant"], dt)
    model = build_resnet_submodel(
        num_classes=cfg.num_classes, spec=spec, block_size_G=cfg.block_size_G
    )

    assert spec.width_ratio == 0.5
    assert spec.resnet_stage_depths == [2, 2, 1, 1]
    assert spec.n_h == math.floor(0.5 * LARGE_WIDTHS[0] / cfg.block_size_G)
    assert model.stage_channels == [32, 64, 128, 256]


def test_resnet_override_spec_rejects_legacy_n_h_only_override() -> None:
    cfg = FMPConfig(arch="resnet_coupled", block_size_G=8, num_classes=10)
    dt = {
        "variant": "wd2",
        "n_h": 2,
        "stage_depths": [2, 2, 1, 1],
        "proportion": 0.25,
    }

    with pytest.raises(ValueError, match="width_ratio"):
        _get_variant_spec(cfg, dt["variant"], dt)


def test_named_w_d_wd_variants_are_supported() -> None:
    expected = {
        "w1": ([16, 32, 64, 128], [2, 2, 2, 2]),
        "d3": ([64, 128, 256, 512], [1, 1, 2, 2]),
        "wd2": ([32, 64, 128, 256], [2, 2, 1, 1]),
    }

    for variant, (stage_channels, stage_depths) in expected.items():
        spec = resnet_variant_spec(variant, block_size_G=16)
        assert spec.resnet_stage_channels == stage_channels
        assert spec.resnet_stage_depths == stage_depths


def test_resnet_fiarse_named_w_and_wd_variants_are_supported() -> None:
    cfg = FMPConfig(arch="resnet_fiarse", block_size_G=16, num_classes=10)

    w_spec = _get_variant_spec(cfg, "w3")
    wd_spec = _get_variant_spec(cfg, "wd2")

    assert w_spec.resnet_stage_channels == [48, 96, 192, 384]
    assert w_spec.resnet_stage_depths == [2, 2, 2, 2]
    assert wd_spec.resnet_stage_channels == [32, 64, 128, 256]
    assert wd_spec.resnet_stage_depths == [2, 2, 1, 1]


def test_mainline_w_d_wd_configs_use_width_ratio_and_fixed_g_settings() -> None:
    config_paths = [
        _root / "experiments" / "fmp_resnet_coupled_cifar10_W.json",
        _root / "experiments" / "fmp_resnet_coupled_cifar10_D.json",
        _root / "experiments" / "fmp_resnet_coupled_cifar10_WD.json",
    ]

    for path in config_paths:
        with path.open() as f:
            cfg = json.load(f)

        assert cfg["block_selector"] == "norm_topk"
        assert cfg["distill_scheme_b"] is True
        assert all("width_ratio" in dt for dt in cfg["device_types"])
        assert all("n_h" not in dt for dt in cfg["device_types"])


def test_fiarse_w_and_wd_configs_use_public_non_coupled_surface() -> None:
    config_paths = [
        _root / "experiments" / "fmp_resnet_fiarse_cifar10_W.json",
        _root / "experiments" / "fmp_resnet_fiarse_cifar10_WD.json",
    ]

    for path in config_paths:
        with path.open() as f:
            cfg = json.load(f)

        assert cfg["arch"] == "resnet_fiarse"
        assert cfg["block_selector"] == "norm_topk"
        assert cfg["distill_scheme_b"] is True
        assert "layer_selector" not in cfg
        assert "couple" not in cfg
        assert all("width_ratio" in dt for dt in cfg["device_types"])
        assert all("n_h" not in dt for dt in cfg["device_types"])
