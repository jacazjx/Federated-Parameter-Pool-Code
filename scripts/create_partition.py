#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _add_mycode_to_path() -> None:
    mycode_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(mycode_dir))


_add_mycode_to_path()

from fmp.datasets import load_dataset  # noqa: E402
from fmp.partition import (  # noqa: E402
    PartitionSpec,
    default_partition_filename,
    dirichlet_partition,
    iid_partition,
    save_partition_json,
)
from datasets.data_roots import resolve_dataset_root, dataset_root_debug_string  # noqa: E402


def partitions_root() -> Path:
    return Path(__file__).resolve().parents[1] / "experiments" / "partitions"


def main() -> int:
    p = argparse.ArgumentParser(description="Create IID or Dirichlet non-IID partitions for FL.")
    p.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100", "svhn", "mnist", "fmnist", "imagenet", "mnli"])
    p.add_argument("--num-clients", type=int, default=100)
    p.add_argument("--scheme", type=str, default="dirichlet", choices=["iid", "dirichlet"])
    p.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration (only for scheme=dirichlet)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--min-size", type=int, default=10, help="Minimum samples per client (dirichlet only)")
    p.add_argument("--split", type=str, default="train", choices=["train"], help="Currently only train split")
    p.add_argument("--out", type=str, default="", help="Output JSON path (optional)")
    args = p.parse_args()

    root = resolve_dataset_root(args.dataset)
    bundle = load_dataset(args.dataset, root, download=True)
    print(dataset_root_debug_string(args.dataset))
    targets = bundle.train_targets.numpy()

    if args.scheme == "iid":
        parts = iid_partition(len(bundle.train), args.num_clients, seed=args.seed)
        alpha = None
    else:
        parts = dirichlet_partition(
            targets,
            args.num_clients,
            alpha=float(args.alpha),
            seed=args.seed,
            min_size=int(args.min_size),
        )
        alpha = float(args.alpha)

    spec = PartitionSpec(
        dataset=args.dataset,
        split=args.split,
        num_clients=int(args.num_clients),
        scheme=args.scheme,
        alpha=alpha,
        seed=int(args.seed),
    )
    out_path = Path(args.out) if args.out else (partitions_root() / default_partition_filename(spec))
    save_partition_json(
        out_path,
        spec,
        parts,
        num_samples_total=len(bundle.train),
        num_classes=bundle.num_classes,
    )
    print(f"Wrote partition: {out_path}")
    print(f"Metadata: dataset={args.dataset} K={args.num_clients} scheme={args.scheme} alpha={alpha} seed={args.seed}")
    sizes = [len(p) for p in parts]
    print(f"Client sizes: min={min(sizes)} max={max(sizes)} mean={sum(sizes)/len(sizes):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
