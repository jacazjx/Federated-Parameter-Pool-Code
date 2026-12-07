from __future__ import annotations

import os
from pathlib import Path

_ALIASES = {
    "cifar-10": "cifar10",
    "cifar_10": "cifar10",
    "cifar-100": "cifar100",
    "cifar_100": "cifar100",
    "fashionmnist": "fmnist",
    "fashion-mnist": "fmnist",
    "f-mnist": "fmnist",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_dataset_root(dataset: str) -> Path:
    """Resolve per-dataset storage root.

    Priority:
    1. Environment variable ``FMP_DATA_ROOT`` (uses ``$FMP_DATA_ROOT/<dataset>``).
    2. Local ``<repo_root>/data/<dataset>`` directory.
    """
    key = _ALIASES.get(dataset.strip().lower(), dataset.strip().lower())
    env_root = os.environ.get("FMP_DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser() / key
    return _repo_root() / "data" / key
