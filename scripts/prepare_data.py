#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def _add_mycode_to_path() -> None:
    mycode_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(mycode_dir))


_add_mycode_to_path()

from fmp.datasets import load_dataset  # noqa: E402
from datasets.data_roots import resolve_dataset_root, dataset_root_debug_string  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Download and verify torchvision datasets.")
    p.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10", "cifar100", "mnist", "fmnist", "svhn", "mnli", "imagenet"],
        help="Dataset to prepare (MNLI/ImageNet are not auto-downloaded)",
    )
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    ds = args.dataset.lower().strip()
    if ds in {"mnli", "imagenet"}:
        # Must not auto-download.
        from datasets.data_roots import validate_external_dataset

        root = validate_external_dataset(ds)
        print(dataset_root_debug_string(ds))
        print(f"OK: {ds} exists at {root}")
        return 0

    root = resolve_dataset_root(ds)
    root.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(ds, root, download=True)
    print(dataset_root_debug_string(args.dataset))
    print(f"Dataset={bundle.name} train={len(bundle.train)} test={len(bundle.test)} root={root}")

    loader = DataLoader(bundle.train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    x, y = next(iter(loader))
    print(f"One batch: x={tuple(x.shape)} y={tuple(y.shape)} x.dtype={x.dtype} y.dtype={y.dtype}")
    # Verify a sample can be read
    x0, y0 = bundle.train[0]
    print(f"One sample: x={tuple(x0.shape)} y={int(y0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
