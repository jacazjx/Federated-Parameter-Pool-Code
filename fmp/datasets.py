from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, FashionMNIST, ImageFolder, MNIST, SVHN


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    num_classes: int
    train: Dataset
    test: Dataset
    train_targets: torch.Tensor
    test_targets: torch.Tensor
    collate_fn: Optional[Callable] = None  # custom collate for DataLoader (e.g. MNLI)


def _targets_to_tensor(ds) -> torch.Tensor:
    # torchvision uses list for CIFAR targets
    t = ds.targets
    if isinstance(t, torch.Tensor):
        return t.to(dtype=torch.long)
    return torch.tensor(t, dtype=torch.long)


# ---------------------------------------------------------------------------
# CIFAR-10
# ---------------------------------------------------------------------------
def get_cifar10(root: Path, *, download: bool = True) -> DatasetBundle:
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])

    train = CIFAR10(str(root), train=True, download=download, transform=train_tf)
    test = CIFAR10(str(root), train=False, download=download, transform=test_tf)
    return DatasetBundle(
        name="cifar10",
        num_classes=10,
        train=train,
        test=test,
        train_targets=_targets_to_tensor(train),
        test_targets=_targets_to_tensor(test),
    )


# ---------------------------------------------------------------------------
# CIFAR-100
# ---------------------------------------------------------------------------
def get_cifar100(root: Path, *, download: bool = True) -> DatasetBundle:
    normalize = transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])

    train = CIFAR100(str(root), train=True, download=download, transform=train_tf)
    test = CIFAR100(str(root), train=False, download=download, transform=test_tf)
    return DatasetBundle(
        name="cifar100",
        num_classes=100,
        train=train,
        test=test,
        train_targets=_targets_to_tensor(train),
        test_targets=_targets_to_tensor(test),
    )


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------
def get_mnist(root: Path, *, download: bool = True) -> DatasetBundle:
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train = MNIST(str(root), train=True, download=download, transform=tf)
    test = MNIST(str(root), train=False, download=download, transform=tf)
    return DatasetBundle(
        name="mnist",
        num_classes=10,
        train=train,
        test=test,
        train_targets=_targets_to_tensor(train),
        test_targets=_targets_to_tensor(test),
    )


# ---------------------------------------------------------------------------
# FashionMNIST
# ---------------------------------------------------------------------------
def get_fmnist(root: Path, *, download: bool = True) -> DatasetBundle:
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train = FashionMNIST(str(root), train=True, download=download, transform=tf)
    test = FashionMNIST(str(root), train=False, download=download, transform=tf)
    return DatasetBundle(
        name="fmnist",
        num_classes=10,
        train=train,
        test=test,
        train_targets=_targets_to_tensor(train),
        test_targets=_targets_to_tensor(test),
    )


# ---------------------------------------------------------------------------
# SVHN
# ---------------------------------------------------------------------------
def get_svhn(root: Path, *, download: bool = True) -> DatasetBundle:
    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        ]
    )
    train = SVHN(str(root), split="train", download=download, transform=tf)
    test = SVHN(str(root), split="test", download=download, transform=tf)
    y_tr = torch.as_tensor(train.labels, dtype=torch.long)
    y_te = torch.as_tensor(test.labels, dtype=torch.long)
    y_tr = torch.where(y_tr == 10, torch.zeros_like(y_tr), y_tr)
    y_te = torch.where(y_te == 10, torch.zeros_like(y_te), y_te)
    return DatasetBundle(
        name="svhn",
        num_classes=10,
        train=train,
        test=test,
        train_targets=y_tr,
        test_targets=y_te,
    )


# ---------------------------------------------------------------------------
# ImageNet 64x64 (via ImageFolder)
# ---------------------------------------------------------------------------
def get_imagenet(root: Path, *, download: bool = False, img_size: int = 64) -> DatasetBundle:
    """Load ImageNet from ``root/train`` and ``root/val`` using ImageFolder.
    
    Args:
        img_size: Target image size (64 for ImageNet-64, 224 for full ImageNet)
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            normalize,
        ]
    )

    train_dir = Path(root) / "train"
    val_dir = Path(root) / "val"
    if not train_dir.exists():
        raise FileNotFoundError(f"ImageNet train dir not found: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"ImageNet val dir not found: {val_dir}")

    train = ImageFolder(str(train_dir), transform=train_tf)
    test = ImageFolder(str(val_dir), transform=test_tf)

    # ImageFolder stores targets as a list
    y_tr = torch.tensor(train.targets, dtype=torch.long)
    y_te = torch.tensor(test.targets, dtype=torch.long)
    num_classes = len(train.classes)
    return DatasetBundle(
        name="imagenet",
        num_classes=num_classes,
        train=train,
        test=test,
        train_targets=y_tr,
        test_targets=y_te,
    )


# ---------------------------------------------------------------------------
# MNLI (MultiNLI) — loaded from local .jsonl files with BertTokenizer
# ---------------------------------------------------------------------------
_MNLI_LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}


class MNLIDataset(Dataset):
    """Multi-Genre NLI dataset backed by pre-tokenised tensors."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer,
        max_length: int = 128,
    ) -> None:
        super().__init__()
        self.input_ids: List[torch.Tensor] = []
        self.attention_mask: List[torch.Tensor] = []
        self.token_type_ids: List[torch.Tensor] = []
        self.labels: List[int] = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                gold = obj.get("gold_label", "")
                if gold not in _MNLI_LABEL_MAP:
                    continue  # skip examples with "-" label
                enc = tokenizer(
                    obj["sentence1"],
                    obj["sentence2"],
                    max_length=max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                self.input_ids.append(enc["input_ids"].squeeze(0))
                self.attention_mask.append(enc["attention_mask"].squeeze(0))
                self.token_type_ids.append(enc["token_type_ids"].squeeze(0))
                self.labels.append(_MNLI_LABEL_MAP[gold])

        self.targets = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "token_type_ids": self.token_type_ids[idx],
            "labels": self.labels[idx],
        }


def mnli_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Stack a list of MNLI sample dicts into a batched dict of tensors."""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "token_type_ids": torch.stack([b["token_type_ids"] for b in batch]),
        "labels": torch.tensor([b["labels"] for b in batch], dtype=torch.long),
    }


def get_mnli(root: Path, *, download: bool = False, max_length: int = 128) -> DatasetBundle:
    """Load MNLI from local .jsonl files.  *download* is ignored (must exist)."""
    from transformers import BertTokenizer

    train_jsonl = Path(root) / "multinli_1.0_train.jsonl"
    dev_jsonl = Path(root) / "multinli_1.0_dev_matched.jsonl"
    if not train_jsonl.exists():
        raise FileNotFoundError(f"MNLI train file not found: {train_jsonl}")
    if not dev_jsonl.exists():
        raise FileNotFoundError(f"MNLI dev file not found: {dev_jsonl}")

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    print(f"Tokenizing MNLI train ({train_jsonl}) ...")
    train_ds = MNLIDataset(train_jsonl, tokenizer, max_length=max_length)
    print(f"  -> {len(train_ds)} examples")
    print(f"Tokenizing MNLI dev ({dev_jsonl}) ...")
    test_ds = MNLIDataset(dev_jsonl, tokenizer, max_length=max_length)
    print(f"  -> {len(test_ds)} examples")

    return DatasetBundle(
        name="mnli",
        num_classes=3,
        train=train_ds,
        test=test_ds,
        train_targets=train_ds.targets,
        test_targets=test_ds.targets,
        collate_fn=mnli_collate_fn,
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def load_dataset(name: str, root: Path, *, download: bool = True, img_size: int = 64) -> DatasetBundle:
    name = name.lower().strip()
    if name == "cifar10":
        return get_cifar10(root, download=download)
    if name == "cifar100":
        return get_cifar100(root, download=download)
    if name == "mnist":
        return get_mnist(root, download=download)
    if name in {"fmnist", "fashionmnist", "fashion-mnist"}:
        return get_fmnist(root, download=download)
    if name == "svhn":
        return get_svhn(root, download=download)
    if name == "imagenet":
        return get_imagenet(root, download=False, img_size=img_size)
    if name == "mnli":
        return get_mnli(root, download=False)
    raise ValueError(f"Unsupported dataset: {name}")


def infer_input_shape(name: str) -> Tuple[int, int, int]:
    name = name.lower().strip()
    if name in {"cifar10", "cifar100"}:
        return (3, 32, 32)
    if name in {"mnist", "fmnist", "fashionmnist", "fashion-mnist"}:
        return (1, 28, 28)
    if name == "svhn":
        return (3, 32, 32)
    if name == "imagenet":
        return (3, 64, 64)
    if name == "mnli":
        return (0, 0, 0)  # not an image dataset
    raise ValueError(f"Unsupported dataset: {name}")
