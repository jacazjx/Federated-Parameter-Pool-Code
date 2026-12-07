from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmp.fmp_train import _make_block_selector, _make_layer_selector
from fmp.module_pool import PrefixLayerSelector, RLSelector, UniformLayerSelector


def test_make_layer_selector_arch_returns_none() -> None:
    assert _make_layer_selector("arch") is None


def test_make_layer_selector_prefix() -> None:
    sel = _make_layer_selector("prefix")
    assert isinstance(sel, PrefixLayerSelector)


def test_make_layer_selector_uniform() -> None:
    sel = _make_layer_selector("uniform")
    assert isinstance(sel, UniformLayerSelector)


def test_make_block_selector_rl() -> None:
    sel = _make_block_selector("rl", seed=7)
    assert isinstance(sel, RLSelector)


def main() -> int:
    tests = [
        test_make_layer_selector_arch_returns_none,
        test_make_layer_selector_prefix,
        test_make_layer_selector_uniform,
        test_make_block_selector_rl,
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
