from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmp.client_sampler import (
    ClientSamplerState,
    load_sampler_state,
    sample_clients,
    sampler_state_dict,
    update_sampler_state,
)


def test_sample_clients_returns_unique_sorted_ids() -> None:
    state = ClientSamplerState.create(10)
    variants = ["tiny", "small", "base", "large", "tiny", "small", "base", "large", "tiny", "small"]
    g = torch.Generator().manual_seed(42)

    selected = sample_clients(
        state,
        variants,
        m=4,
        weights={"rarity": 0.35, "novelty": 0.25, "uncertainty": 0.25, "recent": 0.15},
        tau=0.7,
        epsilon=0.25,
        generator=g,
    )

    assert len(selected) == 4
    assert selected == sorted(selected)
    assert len(set(selected)) == 4
    assert all(0 <= cid < 10 for cid in selected)


def test_update_and_state_roundtrip() -> None:
    state = ClientSamplerState.create(6)
    variants = ["tiny", "small", "base", "large", "tiny", "small"]
    selected = [0, 2, 5]

    update_sampler_state(
        state,
        selected,
        variants,
        client_losses={0: 1.2, 2: 0.8, 5: 1.0},
        client_update_norms={0: 10.0, 2: 15.0, 5: 5.0},
        ema_alpha=0.5,
        recency_window=10,
    )

    assert state.client_recent_count[0] == 1
    assert state.client_recent_count[2] == 1
    assert state.client_recent_count[5] == 1
    assert state.tier_exposure["tiny"] >= 1
    assert state.tier_exposure["base"] >= 1
    assert state.global_update_norm_ema > 0

    sd = sampler_state_dict(state)
    restored = load_sampler_state(sd)
    sd2 = sampler_state_dict(restored)
    assert sd2 == sd


def main() -> int:
    tests = [
        test_sample_clients_returns_unique_sorted_ids,
        test_update_and_state_roundtrip,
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
