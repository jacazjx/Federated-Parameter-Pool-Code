"""Completion checks shared by the revision queue and FMP's automatic resume."""

import json
from pathlib import Path
import sys


INCOMPLETE_METRICS = 3
MISSING_CHECKPOINTS = 2
CHECKPOINT_PATHS = {
    "fmp": tuple(f"checkpoints/ckpt_round_{rnd}.pt" for rnd in (100, 500, 1000)),
    "nefl": ("round_1000.pt",),
}


def has_complete_metrics(output: Path, final_round: int = 1000) -> bool:
    metrics = output / "metrics.jsonl"
    summary = output / "r45_summary.json"
    if not metrics.is_file() or not summary.is_file():
        return False
    try:
        rounds = [json.loads(line)["round"] for line in metrics.read_text(encoding="utf-8").splitlines()]
        last20 = json.loads(summary.read_text(encoding="utf-8"))["last20_rounds"]
    except (ValueError, KeyError, TypeError):
        return False
    return rounds == list(range(1, final_round + 1)) and last20 == list(range(final_round - 19, final_round + 1))


def is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def completion_status(method: str, output: Path) -> int:
    if not has_complete_metrics(output):
        return INCOMPLETE_METRICS
    checkpoints = [output / path for path in CHECKPOINT_PATHS[method]]
    missing = [str(path) for path in checkpoints if not is_nonempty_file(path)]
    if missing:
        print("Metrics are complete but these checkpoints are missing or empty:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return MISSING_CHECKPOINTS
    return 0


if __name__ == "__main__":
    raise SystemExit(completion_status(sys.argv[1], Path(sys.argv[2])))
