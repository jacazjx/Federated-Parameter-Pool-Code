"""Measurements shared by the aligned CIFAR-10 revision runs."""
from __future__ import annotations

from statistics import mean

import torch
from torch import nn


def should_evaluate(rnd, schedule):
    if schedule == "every":
        return True
    if schedule == "sparse_last20":
        return rnd == 1 or (rnd <= 980 and rnd % 10 == 0) or 981 <= rnd <= 1000
    raise ValueError(f"Unknown evaluation schedule {schedule!r}")


def profile_model(model):
    """Count resident parameters and conv/linear arithmetic per CIFAR input."""
    macs = 0

    def count(module, inputs, output):
        nonlocal macs
        # Every output element costs one dot product with a filter row.
        macs += output.numel() * module.weight[0].numel()

    hooks = [m.register_forward_hook(count) for m in model.modules()
             if isinstance(m, (nn.Linear, nn.Conv2d))]
    training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(next(model.parameters()).new_zeros(1, 3, 32, 32))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(training)
    stored = sum(p.numel() for p in model.parameters())
    active = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bn = sum(p.numel() for m in model.modules() if isinstance(m, nn.BatchNorm2d)
             for p in m.parameters(recurse=False))
    step = sum(p.numel() for name, p in model.named_parameters() if name.endswith("step_size"))
    return dict(stored_params=stored, active_trainable_params=active,
                flops=2 * macs, uplink_fp32_bytes=4 * active, uplink_mib=4 * active / 2**20,
                bn_affine_params=bn, step_size_params=step)


def _fraction(active, total):
    return active / total if total else None


def step_metrics(tiers, active, total):
    """Report actual optimizer steps involving at least one student forward."""
    result = {}
    for tier in tiers:
        n, d = active.get(tier, 0), total.get(tier, 0)
        result[f"nct_active_steps_{tier}"] = n
        result[f"total_local_steps_{tier}"] = d
        result[f"nct_active_step_fraction_{tier}"] = _fraction(n, d)
    for suffix, included in (("", tiers), ("_non_tiny", tiers[1:])):
        n = sum(active.get(t, 0) for t in included)
        d = sum(total.get(t, 0) for t in included)
        result["nct_active_steps" + suffix] = n
        result["total_local_steps" + suffix] = d
        result["nct_active_step_fraction" + suffix] = _fraction(n, d)
    return result


def summarize(history, tiers, client_variants, client_indices, final_round=1000):
    rows = {int(row["round"]): row for row in history}
    rounds = list(range(final_round - 19, final_round + 1))
    accuracies = {t: mean(rows[r][f"acc_{t}"] for r in rounds) for t in tiers}
    counts = {t: client_variants.count(t) for t in tiers}
    samples = {t: sum(len(indices) for v, indices in zip(client_variants, client_indices)
                      if v == t) for t in tiers}
    active = {t: sum(row[f"nct_active_steps_{t}"] for row in history) for t in tiers}
    total = {t: sum(row[f"total_local_steps_{t}"] for row in history) for t in tiers}

    def weighted(weights):
        return sum(accuracies[t] * weights[t] for t in tiers) / sum(weights.values())

    return dict(C_k=counts, N_k=samples, last20_rounds=rounds, last20_accuracy=accuracies,
                equal_tier_accuracy=mean(accuracies.values()),
                client_weighted_accuracy=weighted(counts), sample_weighted_accuracy=weighted(samples),
                weakest_tier_accuracy=min(accuracies.values()), **step_metrics(tiers, active, total))
