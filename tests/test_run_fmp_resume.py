from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_fmp as rf


def test_load_resume_checkpoint_reads_round_and_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        ckpt = {
            "round_completed": 7,
            "pool_state": {"pools": {}},
            "history": [{"round": 1.0}, {"round": 7.0}],
        }
        torch.save(ckpt, out_dir / "checkpoint.pt")
        loaded = rf._load_resume_checkpoint(out_dir)
        assert loaded is not None
        assert loaded["round_completed"] == 7
        assert isinstance(loaded["history"], list)


def test_load_resume_checkpoint_returns_none_when_missing() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        loaded = rf._load_resume_checkpoint(out_dir)
        assert loaded is None


def test_build_runtime_plan_uses_resume_round() -> None:
    cfg = rf.FMPConfig(rounds=20)
    ckpt = {
        "round_completed": 6,
        "pool_state": {"pools": {}},
        "history": [{"round": 6.0}],
    }
    plan = rf._build_runtime_plan(cfg=cfg, resume_data=ckpt)
    assert plan["start_round"] == 7
    assert len(plan["history"]) == 1


def main() -> int:
    tests = [
        test_load_resume_checkpoint_reads_round_and_state,
        test_load_resume_checkpoint_returns_none_when_missing,
        test_build_runtime_plan_uses_resume_round,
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
