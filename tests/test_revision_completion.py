import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

MYCODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MYCODE))


@pytest.mark.parametrize(("method", "files"), [
    ("fmp", ("checkpoints/ckpt_round_100.pt", "checkpoints/ckpt_round_500.pt",
             "checkpoints/ckpt_round_1000.pt")),
    ("nefl", ("round_1000.pt",)),
])
def test_completion_requires_complete_metrics_and_nonempty_checkpoints(tmp_path, method, files):
    def check():
        return subprocess.run(
            [sys.executable, str(MYCODE / "fmp/revision_completion.py"), method, str(tmp_path)],
            capture_output=True,
            text=True,
        )

    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("".join(json.dumps({"round": rnd}) + "\n" for rnd in range(1, 1001)))
    summary = tmp_path / "r45_summary.json"
    summary.write_text("{")
    assert check().returncode == 3

    summary.write_text(json.dumps({"last20_rounds": list(range(981, 1001))}))
    missing = check()
    assert missing.returncode == 2
    assert all(str(tmp_path / name) in missing.stderr for name in files)

    for name in files:
        checkpoint = tmp_path / name
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")
    assert check().returncode == 0

    checkpoint.write_bytes(b"")
    empty = check()
    assert empty.returncode == 2
    assert str(checkpoint) in empty.stderr

    metrics.write_text(json.dumps({"round": 1}) + "\n")
    assert check().returncode == 3


def test_fmp_resumes_when_the_existing_summary_is_incomplete(tmp_path, monkeypatch):
    import torch
    from scripts import run_fmp as runner

    partition = tmp_path / "partition.json"
    partition.write_text(json.dumps({"clients": {"0": [0]}}))
    cfg = runner.FMPConfig(num_clients=1, partition_path=str(partition), shared_init_path="shared.pt",
                          checkpoint_rounds=[100, 500, 1000])
    config = tmp_path / "input.json"
    config.write_text(json.dumps(vars(cfg)))
    output = tmp_path / "run"
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps({"config": vars(cfg)}))
    (output / "r45_summary.json").write_text("{")
    history = [{"round": rnd} for rnd in range(1, 101)]
    torch.save({"round": 100, "history": history, "pool_state": {}}, checkpoints / "ckpt_round_100.pt")
    (checkpoints / "ckpt_round_500.pt").write_bytes(b"")

    def resumed_train(**kwargs):
        assert kwargs["start_round"] == 101
        assert kwargs["initial_history"] == history
        return history

    monkeypatch.setattr(sys, "argv", ["run_fmp", "--config", str(config), "--output-dir", str(output)])
    monkeypatch.setattr(runner, "load_dataset", lambda *args, **kwargs: SimpleNamespace(
        name="cifar10", num_classes=10, train=[0], test=[0], collate_fn=None,
    ))
    monkeypatch.setattr(runner, "run_fmp", resumed_train)
    runner.main()

    assert (output / "r45_summary.json").read_text() == "{"
    assert [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()] == history
