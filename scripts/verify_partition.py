#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np


def _add_mycode_to_path() -> None:
    mycode_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(mycode_dir))


_add_mycode_to_path()

from fmp.datasets import load_dataset  # noqa: E402
from fmp.partition import load_partition_json  # noqa: E402


def class_histogram(targets: np.ndarray, indices: list[int], num_classes: int) -> np.ndarray:
    y = targets[np.array(indices, dtype=int)]
    hist = np.bincount(y, minlength=num_classes)
    return hist.astype(int)


def entropy_from_counts(counts: np.ndarray, *, eps: float = 1e-12) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts.astype(float) / total
    p = np.clip(p, eps, 1.0)
    return float(-(p * np.log(p)).sum())


from datasets.data_roots import resolve_dataset_root, dataset_root_debug_string  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Verify a saved partition JSON (histograms, stats).")
    p.add_argument("partition_json", type=str, help="Path to partition JSON")
    p.add_argument("--max-clients", type=int, default=20, help="Print histograms for at most this many clients")
    args = p.parse_args()

    pj = Path(args.partition_json)
    obj = load_partition_json(pj)
    meta = obj["metadata"]
    dataset = meta["dataset"]
    num_clients = int(meta["num_clients"])
    num_classes = int(meta["num_classes"])

    root = resolve_dataset_root(dataset)
    bundle = load_dataset(dataset, root, download=True)
    print(dataset_root_debug_string(dataset))
    targets = bundle.train_targets.numpy()

    sizes = []
    entropies = []
    print(f"Partition: {pj}")
    print(
        f"Metadata: dataset={dataset} split={meta['split']} scheme={meta['scheme']} K={num_clients} alpha={meta.get('alpha')} seed={meta['seed']}"
    )

    for cid in range(num_clients):
        idx = obj["clients"].get(str(cid), [])
        sizes.append(len(idx))
        hist = class_histogram(targets, idx, num_classes)
        ent = entropy_from_counts(hist)
        entropies.append(ent)
        if cid < int(args.max_clients):
            top = np.argsort(-hist)[:5]
            top_str = ", ".join([f"{int(c)}:{int(hist[c])}" for c in top if hist[c] > 0])
            print(f"client {cid:03d}: n={len(idx):5d} H={ent:.3f} top5=[{top_str}]")

    sizes_arr = np.array(sizes, dtype=float)
    ent_arr = np.array(entropies, dtype=float)

    # Basic integrity checks
    all_idx = []
    for cid in range(num_clients):
        all_idx.extend(obj["clients"].get(str(cid), []))
    uniq = len(set(all_idx))
    if uniq != len(all_idx):
        print(f"Warning: duplicate indices detected: total={len(all_idx)} unique={uniq}")
    if uniq != int(meta.get("num_samples_total", uniq)):
        print(
            f"Warning: union size != num_samples_total: union={uniq} meta_num_samples_total={meta.get('num_samples_total')}"
        )
    print(
        "Stats: "
        f"samples min={int(sizes_arr.min())} max={int(sizes_arr.max())} mean={sizes_arr.mean():.1f} std={sizes_arr.std(ddof=0):.1f}; "
        f"entropy min={ent_arr.min():.3f} max={ent_arr.max():.3f} mean={ent_arr.mean():.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
