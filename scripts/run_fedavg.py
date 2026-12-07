#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Subset


def _add_mycode_to_path() -> None:
    mycode_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(mycode_dir))


_add_mycode_to_path()

from fmp.datasets import load_dataset  # noqa: E402
from fmp.fedavg import FedAvgConfig, run_fedavg  # noqa: E402
from fmp.models import get_model  # noqa: E402
from fmp.partition import load_partition_json  # noqa: E402
from datasets.data_roots import resolve_dataset_root, dataset_root_debug_string  # noqa: E402


def outputs_root() -> Path:
    return Path(__file__).resolve().parents[1] / "outputs"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description="Single-process FedAvg simulator.")
    p.add_argument("--config", type=str, required=True, help="Path to JSON config")
    p.add_argument("--partition", type=str, required=True, help="Path to partition JSON")
    p.add_argument("--run-name", type=str, default="", help="Optional run name")
    args = p.parse_args()

    cfg_obj = json.loads(Path(args.config).read_text())
    part = load_partition_json(Path(args.partition))
    meta = part["metadata"]

    dataset = cfg_obj.get("dataset", meta["dataset"])
    requested_device = str(cfg_obj.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if requested_device.startswith("cuda") and (not torch.cuda.is_available()):
        device = "cpu"
        print(f"Warning: requested device={requested_device} but CUDA is unavailable; using cpu")
    else:
        device = requested_device

    # Load dataset
    root = resolve_dataset_root(dataset)
    bundle = load_dataset(dataset, root, download=True)
    print(dataset_root_debug_string(dataset))
    train_ds = bundle.train
    test_ds = bundle.test

    # Load client indices
    partition_k = int(meta["num_clients"])
    num_clients = int(cfg_obj.get("num_clients", partition_k))
    if num_clients != partition_k:
        raise ValueError(
            f"Config num_clients={num_clients} does not match partition num_clients={partition_k}. "
            "Create a partition with matching K or update the config."
        )
    client_indices = [part["clients"][str(i)] for i in range(num_clients)]
    max_samples_per_client = int(cfg_obj.get("max_samples_per_client", 0))
    if max_samples_per_client > 0:
        client_indices = [idx[:max_samples_per_client] for idx in client_indices]
        print(f"Using max_samples_per_client={max_samples_per_client} (truncate each client's indices)")

    model_name = str(cfg_obj.get("model_name", "auto"))
    model = get_model(dataset, bundle.num_classes, model_name=model_name)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_name} | params: {n_params:,}")

    optimizer_name = str(cfg_obj.get("optimizer", "sgd"))

    cfg = FedAvgConfig(
        dataset=dataset,
        num_clients=num_clients,
        sample_frac=float(cfg_obj["sample_frac"]),
        rounds=int(cfg_obj["rounds"]),
        local_epochs=int(cfg_obj["local_epochs"]),
        batch_size=int(cfg_obj["batch_size"]),
        lr=float(cfg_obj["lr"]),
        momentum=float(cfg_obj["momentum"]),
        weight_decay=float(cfg_obj.get("weight_decay", 0.0)),
        seed=int(cfg_obj.get("seed", 1)),
        device=str(device),
        num_workers=int(cfg_obj.get("num_workers", 2)),
        optimizer=optimizer_name,
    )

    run_id = args.run_name.strip() or time.strftime("fedavg_%Y%m%d_%H%M%S")
    out_dir = outputs_root() / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    ckpt_path = out_dir / "final.pt"
    cfg_out = out_dir / "config.json"

    write_json(
        cfg_out,
        {
            "config": cfg_obj,
            "partition": str(Path(args.partition).resolve()),
            "partition_metadata": meta,
            "resolved": {
                "device": cfg.device,
                "dataset_root": str(root.resolve()),
                "model_name": model_name,
                "model_params": n_params,
            },
        },
    )

    history = run_fedavg(
        cfg=cfg,
        model=model,
        train_ds=train_ds,
        test_ds=test_ds,
        client_indices=client_indices,
        collate_fn=bundle.collate_fn,
    )
    for row in history:
        append_jsonl(log_path, row)
        print(
            f"round {int(row['round'])}: test_acc={row['test_acc']:.4f} test_loss={row['test_loss']:.4f} train_loss_mean={row['train_loss_mean']:.4f}"
        )

    torch.save({"model": model.state_dict(), "config": cfg_obj, "partition": meta}, ckpt_path)
    print(f"Wrote logs: {log_path}")
    print(f"Wrote checkpoint: {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
