#!/usr/bin/env python
"""Generate shared partitions, tier assignments, round rosters, and initial checkpoints
for the paired aligned-template CIFAR-10 (Dirichlet alpha=0.3) FMP experiments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.data_roots import resolve_dataset_root
from fmp.datasets import load_dataset
from fmp.fmp_resnet import build_resnet_backbone
from fmp.fmp_train import _assign_device_types
from fmp.partition import (
    PartitionSpec,
    default_partition_filename,
    dirichlet_partition,
    save_partition_json,
)

EXPERIMENTS = ROOT / "experiments"
DEST = EXPERIMENTS / "paired_template"
DEPTHS = [[1, 1, 1, 1], [2, 2, 1, 1], [2, 2, 2, 1], [2, 2, 2, 2]]
MATRIX = [
    ("d", "ce"),
    ("d", "nct"),
    ("wd", "ce"),
    ("wd", "nct"),
    ("wd", "periodic4"),
]


def dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    targets = load_dataset(
        "cifar10", resolve_dataset_root("cifar10"), download=True
    ).train_targets.numpy()
    DEST.mkdir(parents=True, exist_ok=True)

    for seed in (42, 43, 44):
        spec = PartitionSpec("cifar10", "train", 100, "dirichlet", 0.3, seed)
        part = EXPERIMENTS / "partitions" / default_partition_filename(spec)
        if not part.exists():
            parts = dirichlet_partition(targets, 100, alpha=0.3, seed=seed)
            save_partition_json(
                part, spec, parts, num_samples_total=len(targets), num_classes=10
            )

        shared = DEST / f"shared_seed_{seed}"
        shared.mkdir(parents=True, exist_ok=True)
        tiers = [{"variant": i, "proportion": 0.25} for i in range(4)]
        dump(shared / "client_variants.json", _assign_device_types(100, tiers, seed + 1000))
        rng = torch.Generator().manual_seed(seed)
        dump(
            shared / "round_clients.json",
            {str(r): torch.randperm(100, generator=rng)[:10].tolist() for r in range(1, 1001)},
        )
        torch.manual_seed(seed)
        torch.save(
            build_resnet_backbone(num_classes=10, norm_type="bn").state_dict(),
            shared / "init_backbone.pt",
        )

        for mode, objective in MATRIX:
            cfg = json.loads((DEST / f"fmp_{mode}_{objective}_seed{seed}.json").read_text(encoding="utf-8"))
            cfg["partition_path"] = part.relative_to(ROOT).as_posix()
            cfg["shared_init_path"] = (shared / "init_backbone.pt").relative_to(ROOT).as_posix()
            cfg["shared_client_variants_path"] = (shared / "client_variants.json").relative_to(ROOT).as_posix()
            cfg["shared_round_clients_path"] = (shared / "round_clients.json").relative_to(ROOT).as_posix()
            dump(DEST / f"fmp_{mode}_{objective}_seed{seed}.json", cfg)

    print(f"Prepared paired-template inputs under {DEST}")


if __name__ == "__main__":
    main()
