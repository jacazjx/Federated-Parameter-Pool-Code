from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class PartitionSpec:
    dataset: str
    split: str
    num_clients: int
    scheme: str  # "iid" or "dirichlet"
    alpha: Optional[float]
    seed: int


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def iid_partition(num_samples: int, num_clients: int, *, seed: int) -> List[List[int]]:
    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")
    if num_samples <= 0:
        raise ValueError("num_samples must be > 0")

    g = _rng(seed)
    idx = np.arange(num_samples)
    g.shuffle(idx)

    parts: List[List[int]] = [[] for _ in range(num_clients)]
    base = num_samples // num_clients
    rem = num_samples % num_clients
    start = 0
    for k in range(num_clients):
        size = base + (1 if k < rem else 0)
        parts[k] = idx[start : start + size].tolist()
        start += size
    return parts


def dirichlet_partition(
    targets: np.ndarray,
    num_clients: int,
    *,
    alpha: float,
    seed: int,
    min_size: int = 10,
    max_retries: int = 1000,
) -> List[List[int]]:
    """Class-wise Dirichlet partition (common FL baseline).

    We sample per-class proportions across clients ~ Dir(alpha), then allocate
    that class's indices accordingly.
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    if targets.ndim != 1:
        raise ValueError("targets must be 1D")

    g = _rng(seed)
    num_classes = int(targets.max()) + 1
    class_indices = [np.where(targets == c)[0] for c in range(num_classes)]
    for c in range(num_classes):
        g.shuffle(class_indices[c])

    for _ in range(max_retries):
        parts = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = class_indices[c]
            if len(idx_c) == 0:
                continue
            props = g.dirichlet(np.full(num_clients, alpha, dtype=float))
            # Convert proportions into counts (ensure sums match exactly)
            counts = np.floor(props * len(idx_c)).astype(int)
            diff = len(idx_c) - int(counts.sum())
            if diff > 0:
                # distribute remaining to largest fractional parts
                frac = props * len(idx_c) - np.floor(props * len(idx_c))
                for k in np.argsort(-frac)[:diff]:
                    counts[int(k)] += 1
            elif diff < 0:
                # remove extras from largest counts
                for k in np.argsort(-counts)[: (-diff)]:
                    if counts[int(k)] > 0:
                        counts[int(k)] -= 1

            start = 0
            for k in range(num_clients):
                cnt = int(counts[k])
                if cnt <= 0:
                    continue
                parts[k].extend(idx_c[start : start + cnt].tolist())
                start += cnt

        sizes = [len(p) for p in parts]
        if min(sizes) >= min_size:
            # Shuffle within each client for randomness
            for k in range(num_clients):
                g.shuffle(parts[k])
            return parts

        # If too skewed, retry with a new random stream derived from seed
        seed = int(g.integers(0, 2**31 - 1))
        g = _rng(seed)

    raise RuntimeError(f"Failed to create Dirichlet partition with min_size={min_size} after {max_retries} retries")


def save_partition_json(
    out_path: Path,
    spec: PartitionSpec,
    client_indices: List[List[int]],
    *,
    num_samples_total: int,
    num_classes: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "dataset": spec.dataset,
            "split": spec.split,
            "num_clients": spec.num_clients,
            "scheme": spec.scheme,
            "alpha": spec.alpha,
            "seed": spec.seed,
            "num_samples_total": int(num_samples_total),
            "num_classes": int(num_classes),
        },
        "clients": {str(i): idx for i, idx in enumerate(client_indices)},
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_partition_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def default_partition_filename(spec: PartitionSpec) -> str:
    alpha_str = "none" if spec.alpha is None else ("{:.4g}".format(spec.alpha))
    return f"{spec.dataset}_{spec.split}_{spec.scheme}_K{spec.num_clients}_a{alpha_str}_seed{spec.seed}.json"
