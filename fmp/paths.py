from pathlib import Path

from datasets.data_roots import resolve_dataset_root


def repo_root() -> Path:
    """Return the root directory of the standalone FMP code repository."""
    return Path(__file__).resolve().parents[1]


def data_root() -> Path:
    """Return the parent directory of the resolved CIFAR-10 dataset root."""
    return resolve_dataset_root("cifar10").parent


def outputs_root() -> Path:
    return repo_root() / "outputs"


def experiments_root() -> Path:
    return repo_root() / "experiments"


def partitions_root() -> Path:
    return experiments_root() / "partitions"
