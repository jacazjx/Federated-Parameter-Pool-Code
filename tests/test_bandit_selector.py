from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmp.module_pool import BanditSelector


def test_bandit_selector_select_and_update() -> None:
    sel = BanditSelector(c=1.0, reward_clip=0.1, seed=123)

    chosen = sel.select(2, 6)
    assert len(chosen) == 2
    assert chosen == sorted(chosen)

    before = sel.state_dict()
    assert before["counts"] == {}
    assert before["values"] == {}

    sel.update_rewards(0.5)
    sd = sel.state_dict()

    assert sd["total_rounds"] == 1
    assert len(sd["counts"]) == 2
    assert len(sd["values"]) == 2


def test_bandit_selector_counts_once_per_round_even_if_reselected() -> None:
    sel = BanditSelector(c=1.0, reward_clip=0.1, seed=123)

    s1 = sel.select(2, 6)
    s2 = sel.select(2, 6)
    assert len(s1) == 2 and len(s2) == 2

    sel.update_rewards(0.1)
    counts = sel.state_dict()["counts"]
    # A round contributes at most +1 count per unique block key.
    assert max(counts.values()) == 1


def test_bandit_selector_state_roundtrip() -> None:
    a = BanditSelector(c=0.5, reward_clip=0.2, seed=7)
    a.select(3, 8)
    a.update_rewards(-0.3)

    sd = a.state_dict()

    b = BanditSelector(c=1.0, reward_clip=0.1, seed=9)
    b.load_state_dict(sd)
    sd2 = b.state_dict()

    assert sd2["total_rounds"] == sd["total_rounds"]
    assert sd2["counts"] == sd["counts"]
    assert sd2["values"] == sd["values"]
    assert abs(sd2["c"] - sd["c"]) < 1e-12
    assert abs(sd2["reward_clip"] - sd["reward_clip"]) < 1e-12


def test_bandit_full_select_skips_q_update() -> None:
    """n_want == n_total 时不应更新 Q 值（Bug C 修复验证）"""
    sel = BanditSelector(c=1.0, reward_clip=0.1, warmup_rounds=0, force_prefix=False)
    # 全选
    sel.select(4, 4)
    sel.update_rewards(0.05)
    # Q 值不应有任何更新
    assert len(sel._counts) == 0
    assert len(sel._values) == 0


def test_bandit_warmup_forces_prefix() -> None:
    """warm-up 期间始终返回前缀 [0..n_want-1]（Bug D 修复验证）"""
    sel = BanditSelector(c=1.0, warmup_rounds=5, force_prefix=False)
    for _ in range(5):
        result = sel.select(2, 8)
        assert result == [0, 1], f"warm-up 期间应返回前缀，实际: {result}"
        sel.update_rewards(0.01)


def test_bandit_context_separates_pool_types() -> None:
    """不同 context 的同一 (n_total, idx) 应有独立 Q 值（Bug B 修复验证）"""
    sel = BanditSelector(c=0.0, warmup_rounds=0, force_prefix=False)  # c=0 纯贪心

    # typeA: 训练 block 0 获得高 reward
    sel.select(1, 4, context="typeA")
    sel.update_rewards(1.0)  # typeA block 0: Q=1.0

    # typeB: 先训练 block 0 获得低 reward（使其 Q 为负），然后训练 block 1 获得高 reward
    sel.select(1, 4, context="typeB")
    sel.update_rewards(-1.0)  # typeB block 0: Q=-1.0
    sel.select(1, 4, context="typeB")
    sel.update_rewards(1.0)  # typeB block 1: Q=1.0

    # typeA 应该选择 block 0（Q=1.0 > 其他 Q=0）
    result_a = sel.select(1, 4, context="typeA")
    assert result_a == [0], f"typeA 应选 block 0，实际: {result_a}"

    # typeB 应该选择 block 1（Q=1.0 > block 0 的 Q=-1.0）
    result_b = sel.select(1, 4, context="typeB")
    assert result_b == [1], f"typeB 应选 block 1，实际: {result_b}"


def test_bandit_force_prefix_always_returns_prefix() -> None:
    """force_prefix=True 时始终返回 [0..n_want-1]，即使 warm-up 已结束"""
    sel = BanditSelector(c=1.0, warmup_rounds=0, force_prefix=True)
    for _ in range(20):
        sel.update_rewards(0.01)  # 推进 total_rounds
    result = sel.select(3, 8)
    assert result == [0, 1, 2], f"force_prefix=True 应返回前缀，实际: {result}"


def test_bandit_state_roundtrip_with_context() -> None:
    """带 context 的 state_dict 序列化与恢复"""
    sel = BanditSelector(c=1.0, warmup_rounds=0, force_prefix=False)
    sel.select(2, 4, context="layer0")
    sel.update_rewards(0.05)
    sd = sel.state_dict()
    sel2 = BanditSelector()
    sel2.load_state_dict(sd)
    assert sel2._total_rounds == 1
    assert sel2._values == sel._values
    assert sel2._counts == sel._counts


def main() -> int:
    tests = [
        test_bandit_selector_select_and_update,
        test_bandit_selector_counts_once_per_round_even_if_reselected,
        test_bandit_selector_state_roundtrip,
        test_bandit_full_select_skips_q_update,
        test_bandit_warmup_forces_prefix,
        test_bandit_context_separates_pool_types,
        test_bandit_force_prefix_always_returns_prefix,
        test_bandit_state_roundtrip_with_context,
    ]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except Exception as exc:
            print(f"FAIL {fn.__name__}: {exc}")
            failed += 1
    print(f"passed={passed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
