#!/usr/bin/env python
"""CLI runner for FMP federated training.

Usage:
    python scripts/run_fmp.py \
        --config experiments/fmp_cifar10_smoke.json \
        --partition experiments/partitions/cifar10_train_dirichlet_K8_a0.5_seed1.json \
        --run-name fmp_smoke
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch


def tprint(*args, **kwargs) -> None:
    """Drop-in replacement for print() that prepends an ISO-8601 timestamp."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if args:
        args = (f"[{ts}] {args[0]}",) + args[1:]
    print(*args, **kwargs)

# Ensure mycode/ is on sys.path
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from fmp.fmp_train import FMPConfig, load_fmp_config, run_fmp
from fmp.datasets import load_dataset
from fmp.paths import outputs_root
from fmp.io import write_json, append_jsonl
from fmp.revision_completion import has_complete_metrics, is_nonempty_file
from datasets.data_roots import resolve_dataset_root


def _make_decoder_setup(cfg):
    """Create synthetic math datasets and uniform client partitions for decoder arch."""
    import math
    from fmp.synthetic_data import SyntheticMathDataset

    prime = getattr(cfg, "prime", 97)
    n_train_total = getattr(cfg, "n_train_total", 50000)
    n_val = getattr(cfg, "n_val", 5000)

    # vocab_size and num_classes derived from prime
    cfg.vocab_size  = prime + 3
    cfg.num_classes = prime

    train_ds = SyntheticMathDataset(n_train_total, prime=prime, seed=cfg.seed)
    test_ds  = SyntheticMathDataset(n_val,         prime=prime, seed=cfg.seed + 999)

    # Uniform partition: each client gets equal-sized chunk of train data
    n = len(train_ds)
    chunk = n // cfg.num_clients
    client_indices = []
    for i in range(cfg.num_clients):
        start = i * chunk
        end = start + chunk if i < cfg.num_clients - 1 else n
        client_indices.append(list(range(start, end)))

    return train_ds, test_ds, client_indices


def main():
    ap = argparse.ArgumentParser(description="Run FMP federated training")
    ap.add_argument("--config", type=str, required=True, help="Path to JSON config")
    ap.add_argument("--partition", type=str, default=None,
                    help="Path to partition JSON (not needed for decoder arch)")
    ap.add_argument("--run-name", type=str, default="fmp_run")
    ap.add_argument("--resume", type=str, default=None,
                    help="Path to checkpoint dir to resume from (e.g. outputs/run_name_xxx/)")
    ap.add_argument("--checkpoint-interval", type=int, default=50,
                    help="Save checkpoint every N rounds (default: 50, 0=disabled)")
    ap.add_argument("--checkpoint-rounds", type=lambda value: [int(n) for n in value.split(",")],
                    help="Save numbered checkpoints only at these comma-separated rounds")
    ap.add_argument("--eval-schedule", choices=("every", "sparse_last20"))
    ap.add_argument("--output-dir", type=Path, help="Exact directory for this run's outputs")
    args = ap.parse_args()

    cfg = load_fmp_config(args.config)
    if args.checkpoint_rounds is not None:
        cfg.checkpoint_rounds = args.checkpoint_rounds
    if args.eval_schedule is not None:
        cfg.eval_schedule = args.eval_schedule
    tprint(f"FMP Config: {cfg}")

    if cfg.arch.lower() == "decoder":
        # Synthetic math dataset — no partition file needed
        tprint("Decoder arch: generating synthetic math dataset ...", flush=True)
        train_ds, test_ds, client_indices = _make_decoder_setup(cfg)
        tprint(
            f"  Dataset: synthetic_math, prime={cfg.num_classes}, "
            f"vocab={cfg.vocab_size}, train={len(train_ds)}, val={len(test_ds)}, "
            f"clients={cfg.num_clients}",
            flush=True,
        )
        collate_fn = None
    else:
        # CV dataset: load from partition file
        args.partition = args.partition or cfg.partition_path
        if args.partition is None:
            ap.error("--partition is required for non-decoder architectures")

        with open(args.partition) as f:
            partition = json.load(f)
        if "client_indices" in partition:
            client_indices = partition["client_indices"]
        elif "clients" in partition:
            clients_dict = partition["clients"]
            num_c = len(clients_dict)
            client_indices = [clients_dict[str(i)] for i in range(num_c)]
        else:
            raise ValueError(f"Partition file has unknown format. Keys: {list(partition.keys())}")
        tprint(f"Loaded partition: {len(client_indices)} clients")

        if cfg.num_clients != len(client_indices):
            tprint(
                f"WARNING: config.num_clients={cfg.num_clients} != "
                f"partition clients={len(client_indices)}. Using partition count."
            )
            cfg.num_clients = len(client_indices)

        ds_root = resolve_dataset_root(cfg.dataset)
        bundle = load_dataset(cfg.dataset, ds_root, download=cfg.shared_init_path is None)
        tprint(
            f"Dataset: {bundle.name}, classes={bundle.num_classes}, "
            f"train={len(bundle.train)}, test={len(bundle.test)}"
        )
        cfg.num_classes = bundle.num_classes
        train_ds   = bundle.train
        test_ds    = bundle.test
        collate_fn = bundle.collate_fn

    # ------------------------------------------------------------------
    # Resume from checkpoint (if requested)
    # ------------------------------------------------------------------
    start_round = 1
    initial_history = None
    pool_state = None
    checkpoint_interval = args.checkpoint_interval

    # The named revision directory is restartable even before the first
    # checkpoint. Validate its identity before replacing partial metrics.
    restart_partial = False
    if args.output_dir and args.resume is None:
        previous_config = args.output_dir / "config.json"
        named_revision = cfg.checkpoint_rounds is not None and cfg.shared_init_path is not None
        if (args.output_dir / "metrics.jsonl").exists() or (named_revision and previous_config.is_file()):
            previous = json.loads(previous_config.read_text())["config"]
            if previous != vars(cfg) or not named_revision:
                raise ValueError("Output directory contains a different run; select another directory")
            if has_complete_metrics(args.output_dir, cfg.rounds):
                raise FileExistsError(f"Completed run already exists in {args.output_dir}")
            if any(is_nonempty_file(args.output_dir / "checkpoints" / f"ckpt_round_{r}.pt")
                   for r in cfg.checkpoint_rounds):
                args.resume = str(args.output_dir)
            else:
                restart_partial = True

    if args.resume is not None:
        resume_dir = Path(args.resume).resolve()
        ckpt_dir = resume_dir / "checkpoints"
        if cfg.checkpoint_rounds is not None:
            candidates = [ckpt_dir / f"ckpt_round_{r}.pt" for r in sorted(cfg.checkpoint_rounds)]
            latest_ckpt = next((p for p in reversed(candidates) if is_nonempty_file(p)), None)
            if latest_ckpt is None:
                raise FileNotFoundError(f"No scheduled checkpoint exists in {ckpt_dir}")
        else:
            latest_ckpt = ckpt_dir / "latest.pt"
        tprint(f"Loading checkpoint from {latest_ckpt} ...")
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        start_round = ckpt["round"] + 1
        pool_state = ckpt["pool_state"]
        initial_history = ckpt["history"]
        tprint(f"  Resuming from round {start_round} "
               f"(checkpoint at round {ckpt['round']}, "
               f"{len(initial_history)} history entries)")

    # ------------------------------------------------------------------
    # Prepare output dir
    # ------------------------------------------------------------------
    if args.resume is not None:
        # Reuse the same output directory as the resumed run
        out_dir = resume_dir
    elif args.output_dir is not None:
        out_dir = args.output_dir
    else:
        run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = outputs_root() / f"{args.run_name}_{run_ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    if args.resume is not None:
        with metrics_path.open("w", encoding="utf-8") as stream:
            for row in initial_history:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    elif restart_partial:
        metrics_path.write_text("")
    elif metrics_path.exists():
        raise FileExistsError(f"Existing metrics at {metrics_path}; use --resume")
    write_json(out_dir / "config.json", {"config": vars(cfg)})

    def _save_round(row: dict) -> None:
        append_jsonl(metrics_path, row)

    # ------------------------------------------------------------------
    # Checkpoint save callback
    # ------------------------------------------------------------------
    def _on_checkpoint(round_completed: int, pool_state_dict: dict,
                       full_history: list) -> None:
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "round": round_completed,
            "pool_state": pool_state_dict,
            "history": full_history,
            "config": vars(cfg),
        }
        # Save numbered checkpoint (keep all for analysis)
        ckpt_path = ckpt_dir / f"ckpt_round_{round_completed}.pt"
        tmp_path = ckpt_path.with_suffix(".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)
        # Also save latest for easy resume
        if cfg.checkpoint_rounds is None:
            torch.save(payload, ckpt_dir / "latest.pt")
        tprint(f"  Checkpoint saved: {ckpt_path}")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    t0 = time.time()
    history = run_fmp(
        cfg=cfg,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=client_indices,
        collate_fn=collate_fn,
        on_round_end=_save_round,
        start_round=start_round,
        initial_history=initial_history,
        pool_state=pool_state,
        on_checkpoint=_on_checkpoint if checkpoint_interval > 0 or cfg.checkpoint_rounds else None,
        checkpoint_interval=checkpoint_interval,
        output_dir=out_dir,
    )
    total_time = time.time() - t0

    write_json(
        out_dir / "config.json",
        {"config": vars(cfg), "total_time_sec": total_time},
    )
    tprint(f"\nDone! Total time: {total_time:.1f}s")
    tprint(f"Results saved to {out_dir}")

    # Print summary
    if history:
        last = history[-1]
        tprint(f"\nFinal round {int(last['round'])}:")
        if "avg_submodel_acc" in last:
            tprint(f"  Avg sub-model acc:  {last['avg_submodel_acc']:.4f}")
        for dt in cfg.device_types:
            vn = dt["variant"]
            key = f"acc_{vn}"
            if key in last:
                tprint(f"  {vn:>10s} acc:  {last[key]:.4f}")


if __name__ == "__main__":
    main()
