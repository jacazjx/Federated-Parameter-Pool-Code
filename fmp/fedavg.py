from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


@dataclass
class FedAvgConfig:
    dataset: str
    num_clients: int
    sample_frac: float
    rounds: int
    local_epochs: int
    batch_size: int
    lr: float
    momentum: float
    weight_decay: float
    seed: int
    device: str
    num_workers: int
    optimizer: str = "sgd"  # "sgd" or "adam"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_nlp_batch(batch) -> bool:
    """Return True if the batch is a dict (NLP-style), False for tuple (CV)."""
    return isinstance(batch, dict)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")

    for batch in loader:
        if _is_nlp_batch(batch):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch["token_type_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )
            # HuggingFace returns loss as mean over batch
            loss_sum += float(outputs.loss.item()) * int(labels.numel())
            logits = outputs.logits
            pred = logits.argmax(dim=1)
            correct += int((pred == labels).sum().item())
            total += int(labels.numel())
        else:
            x, y = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss_sum += float(crit(logits, y).item())
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())

    loss = loss_sum / max(total, 1)
    acc = correct / max(total, 1)
    return loss, acc


def _state_dict_to_cpu(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def _weighted_average_state_dict(
    client_states: List[Dict[str, torch.Tensor]],
    client_weights: List[float],
) -> Dict[str, torch.Tensor]:
    if len(client_states) == 0:
        raise ValueError("No client states to aggregate")
    total = float(sum(client_weights))
    if total <= 0:
        raise ValueError("Sum of client weights must be > 0")

    keys = client_states[0].keys()
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        acc = None
        for sd, w in zip(client_states, client_weights):
            t = sd[k].float() * (float(w) / total)
            acc = t if acc is None else (acc + t)
        out[k] = acc
    return out


def _make_optimizer(
    params,
    *,
    optimizer_name: str,
    lr: float,
    momentum: float,
    weight_decay: float,
):
    name = optimizer_name.lower().strip()
    if name == "adam":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    # default: SGD
    return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)


def local_train(
    model: nn.Module,
    train_ds,
    indices: List[int],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    device: torch.device,
    num_workers: int,
    optimizer_name: str = "sgd",
    collate_fn: Optional[Callable] = None,
) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, float]]:
    model = copy.deepcopy(model)
    model.to(device)
    model.train()

    subset = Subset(train_ds, indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_fn,
    )

    opt = _make_optimizer(
        model.parameters(),
        optimizer_name=optimizer_name,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    crit = nn.CrossEntropyLoss()

    n = 0
    loss_sum = 0.0
    t0 = time.time()
    for _ in range(epochs):
        for batch in loader:
            if _is_nlp_batch(batch):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                token_type_ids = batch["token_type_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels,
                )
                loss = outputs.loss
                loss.backward()
                opt.step()
                bs = int(labels.numel())
                loss_sum += float(loss.item()) * bs
                n += bs
            else:
                x, y = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = crit(logits, y)
                loss.backward()
                opt.step()
                bs = int(y.numel())
                loss_sum += float(loss.item()) * bs
                n += bs

    stats = {
        "train_loss": (loss_sum / max(n, 1)),
        "train_samples": float(n),
        "wall_time_sec": float(time.time() - t0),
    }
    return _state_dict_to_cpu(model.state_dict()), len(indices), stats


def run_fedavg(
    *,
    cfg: FedAvgConfig,
    model: nn.Module,
    train_ds,
    test_ds,
    client_indices: List[List[int]],
    collate_fn: Optional[Callable] = None,
) -> List[Dict[str, float]]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    global_model = model.to(device)
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    history: List[Dict[str, float]] = []
    num_clients = cfg.num_clients
    m = max(1, int(round(cfg.sample_frac * num_clients)))

    for rnd in range(1, cfg.rounds + 1):
        t_round0 = time.time()
        selected = torch.randperm(num_clients, generator=g)[:m].tolist()

        client_states: List[Dict[str, torch.Tensor]] = []
        client_weights: List[float] = []
        train_losses = []

        base_sd = _state_dict_to_cpu(global_model.state_dict())
        for cid in selected:
            local_model = copy.deepcopy(global_model)
            local_model.load_state_dict(base_sd, strict=True)

            sd, n, stats = local_train(
                local_model,
                train_ds,
                client_indices[cid],
                epochs=cfg.local_epochs,
                batch_size=cfg.batch_size,
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                device=device,
                num_workers=cfg.num_workers,
                optimizer_name=cfg.optimizer,
                collate_fn=collate_fn,
            )
            client_states.append(sd)
            client_weights.append(float(n))
            train_losses.append(float(stats["train_loss"]))

        agg_sd = _weighted_average_state_dict(client_states, client_weights)
        global_model.load_state_dict(agg_sd, strict=True)

        test_loss, test_acc = evaluate(global_model, test_loader, device)
        row = {
            "round": float(rnd),
            "num_selected": float(len(selected)),
            "train_loss_mean": float(sum(train_losses) / max(len(train_losses), 1)),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "round_wall_time_sec": float(time.time() - t_round0),
        }
        history.append(row)

    return history
