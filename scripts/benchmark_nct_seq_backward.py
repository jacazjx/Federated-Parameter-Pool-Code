"""Paired, interleaved CUDA measurements for the P0 WD local training objective."""
from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
from pathlib import Path

import torch

from revision_diagnostic_common import (CONFIGS, OUT, Dispatch, backward_step,
                                        fixed_batches, get_cifar10, sgd)
from fmp.distill import sample_local_width_student_variant
from datasets.data_roots import resolve_dataset_root
from fmp.fmp_train import load_fmp_config, set_seed

CONDITIONS = {
    "CE-only": (0, False), "Full, simultaneous": (1, False),
    "Periodic-4, simultaneous": (4, False), "Full, sequential": (1, True),
    "Periodic-4, sequential": (4, True),
}


def gradients(base, batch, cfg, view, sequential, auxiliary=True):
    model = copy.deepcopy(base).cuda()
    backward_step(model, *batch, cfg, view, auxiliary, cfg.distill_lambda, sequential,
                  torch.Generator().manual_seed(cfg.seed))
    return {k: p.grad.cpu() for k, p in model.named_parameters()}


def equivalence(base, batch, cfg, view):
    a, b = [gradients(base, batch, cfg, view, seq) for seq in (False, True)]
    ce = gradients(base, batch, cfg, view, False, auxiliary=False)
    maximum = squared = reference = aux_delta = 0.
    for k in a:
        delta = (a[k] - b[k]).double()
        maximum = max(maximum, delta.abs().max().item())
        squared += delta.square().sum().item()
        reference += a[k].double().square().sum().item()
        aux_delta += (a[k] - ce[k]).double().square().sum().item()
    relative = (squared / reference) ** 0.5
    return dict(max_abs_diff=maximum, relative_l2=relative, parameters=len(a),
                reference_l2=reference**0.5, nct_vs_ce_l2=aux_delta**0.5,
                passed=maximum < 1e-4 and relative < 1e-4 and aux_delta > 0.)


def trial(base, batches, cfg, view, condition, seed, warmup=False):
    period, sequential = CONDITIONS[condition]
    model = copy.deepcopy(base).cuda()
    optimizer = sgd(model, cfg, cfg.lr)
    gen = torch.Generator().manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    steps = 1 if warmup else 50
    for i in range(steps):
        x, y = (v.cuda() for v in batches[i % 10])
        optimizer.zero_grad(set_to_none=True)
        active = bool(period and i % period == 0)
        backward_step(model, x, y, cfg, view, active, cfg.distill_lambda, sequential, gen)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if i == 0:
            peak1 = torch.cuda.max_memory_allocated() / 2**20
    end.record()
    torch.cuda.synchronize()
    return dict(time_ms=start.elapsed_time(end), peak_one_step_MiB=peak1,
                peak_50_steps_MiB=torch.cuda.max_memory_allocated() / 2**20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIGS / "fmp_wd_nct_seed42.json")
    ap.add_argument("--data-root", type=Path, default=resolve_dataset_root("cifar10"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    cfg = load_fmp_config(args.config)
    set_seed(cfg.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dispatch = Dispatch(cfg)
    ds = get_cifar10(args.data_root, download=False).train
    indices = torch.randperm(len(ds), generator=torch.Generator().manual_seed(cfg.seed))[:500].tolist()
    batches = fixed_batches(ds, indices, 50, 10, cfg.seed)
    models = {name: dispatch.teacher(name) for name in dispatch.specs}
    def view_for(name, seed):
        student = sample_local_width_student_variant(name, variant_specs=dispatch.specs,
                                                       generator=torch.Generator().manual_seed(seed))
        return student, dispatch.width_view(*models[name], student)

    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, config=str(args.config),
                  seed=cfg.seed, gradient_tolerance=1e-4, trials=[], gradients={},
                  local_samples=500, epochs=5, steps=50, batch_size=50, lr=cfg.lr,
                  kd_lambda=cfg.distill_lambda, temperature=cfg.distill_temp, repeats=args.repeats,
                  scope="SGD steps plus host-to-device batch transfers; fixed augmentation and order",
                  initialization="shared seed backbone, round-independent steady-state KD weight")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dest = args.output_dir / "nct_seq_backward_benchmark.json"
    for name in ("wd2", "wd3", "wd4"):
        student, view = view_for(name, cfg.seed)
        grad = equivalence(models[name][0], tuple(v.cuda() for v in batches[0]), cfg, view)
        report["gradients"][name] = dict(student=student, **grad)
        if not grad["passed"]:
            dest.write_text(json.dumps(report, indent=2))
            raise RuntimeError(f"{name} gradient mismatch: {grad}")

    cases = [(n, c) for n in models for c in CONDITIONS]
    for rep in range(-1, args.repeats):
        random.Random(cfg.seed + rep).shuffle(cases)
        for name, condition in cases:
            student, view = view_for(name, cfg.seed + rep)
            effective = "CE-only" if name == "wd1" else condition
            stats = trial(models[name][0], batches, cfg, view, effective, cfg.seed + rep, rep < 0)
            if rep >= 0:
                row = dict(variant=name, condition=condition, block=rep, student=student, **stats)
                report["trials"].append(row)
                print(row, flush=True)
        dest.write_text(json.dumps(report, indent=2))
    lines = ["# V100 local training", "", "Medians across paired, interleaved blocks. "
             "Tiny uses CE for every condition. Time covers 50 SGD steps on 500 fixed CIFAR images over five epochs.",
             "", "|Tier|Condition|50 steps (ms)|1-step peak (MiB)|50-step peak (MiB)|",
             "|---|---|---:|---:|---:|"]
    for name in models:
        for condition in CONDITIONS:
            rows = [r for r in report["trials"] if (r["variant"], r["condition"]) == (name, condition)]
            values = [statistics.median(r[k] for r in rows)
                      for k in ("time_ms", "peak_one_step_MiB", "peak_50_steps_MiB")]
            lines.append(f"|{name}|{condition}|" + "|".join(f"{v:.2f}" for v in values) + "|")
    lines.extend(["", "|Tier|Gradient max abs|Gradient relative L2|", "|---|---:|---:|"])
    for n, v in report["gradients"].items():
        lines.append(f"|{n}|{v['max_abs_diff']:.6g}|{v['relative_l2']:.6g}|")
    dest.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

