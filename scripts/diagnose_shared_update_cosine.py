"""Post-P0 paired block comparisons at numbered FMP checkpoints.

Default invocation processes the complete seed/round matrix. To inspect one run,
supply --checkpoint and --config. All local steps use the same five frozen batches
for every participating model, path choice and loss condition within a data source.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from revision_diagnostic_common import (CONFIGS, OUT, ROOT, Dispatch, backward_step, fixed_batches,
                                        get_cifar10, sgd)
from fmp.distill import get_local_width_student_variants
from datasets.data_roots import resolve_dataset_root
from fmp.fmp_train import _distill_rampup, load_fmp_config, set_seed
from fmp.module_pool import _remap_layer_in_name


def canonical_blocks(dispatch, plan, update):
    schema = dispatch.pool.pool.schema
    blocks = {}
    for name, choices in plan["param_selections"].items():
        mapping = schema.param_map[name]
        pool_type = schema.get_pool_type(mapping.pool_type)
        local = name
        if pool_type.is_layered:
            local = _remap_layer_in_name(name, mapping.layer_idx, plan["layer_map"][mapping.layer_idx])
        tensor = update[local]
        for offsets in itertools.product(*(range(len(axis)) for axis in choices)):
            ids = tuple(axis[i] for axis, i in zip(choices, offsets))
            slices = tuple(slice(i*n, (i+1)*n) for i, n in zip(offsets, pool_type.block_shape))
            blocks[name, ids] = tensor[slices].reshape(-1)
    return blocks


def local_updates(dispatch, name, base, plan, width_student, batches, condition, rnd, device):
    cfg = dispatch.cfg
    view = dispatch.width_view(base, plan, width_student)
    model = copy.deepcopy(base).to(device)
    # Probe the just-saved state with the documented round's learning rate and KD ramp.
    opt = sgd(model, cfg, cfg.lr * cfg.lr_decay ** (rnd - 1))
    gen = torch.Generator().manual_seed(cfg.seed)
    kd = _distill_rampup(rnd, cfg.distill_lambda, cfg.distill_rampup_rounds) if condition == "Full NCT" else 0.
    auxiliary = condition != "CE-only" and name not in ("wd1", "d1")
    for step, (x, y) in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        backward_step(model, x.to(device), y.to(device), cfg, view, auxiliary, kd, False, gen)
        if step == 0:
            raw = {n: p.grad.detach().to("cpu", copy=True) for n, p in model.named_parameters()}
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
    final = dict(model.named_parameters())
    delta = {k: final[k].detach().cpu() - p.detach() for k, p in base.named_parameters()}
    return {k: canonical_blocks(dispatch, plan, u) for k, u in
            (("K1_raw_gradient", raw), ("K5_SGD_delta", delta))}


def block_cosines(a, b):
    results = {}
    for key in a.keys() & b.keys():
        x, y = a[key].double(), b[key].double()
        nx, ny = x.norm().item(), y.norm().item()
        cosine = torch.dot(x, y).item() / (nx * ny) if nx and ny else None
        results[key] = (cosine, nx * nx, ny * ny)
    if not results:
        raise ValueError("No overlapping coordinates between compared tiers")
    return results


def labels(name):
    stage = name.split(".")[0] if name.startswith("layer") else ("head" if name.startswith("fc.") else "stem")
    layer = ".".join(name.split(".")[:2]) if name.startswith("layer") else stage
    return ("all", "stage/" + stage, "layer/" + layer, "parameter/" + name)


def summarize(blocks):
    grouped = defaultdict(list)
    for (name, _), values in blocks.items():
        for group in labels(name):
            grouped[group].append(values)
    result = {}
    for group, values in grouped.items():
        cos = [v[0] for v in values if v[0] is not None]
        a2 = sum(v[1] for v in values)
        b2 = sum(v[2] for v in values)
        q = np.quantile(cos, [.25, .5, .75]) if cos else [None]*3
        result[group] = dict(blocks=len(values), nonzero_pairs=len(cos),
                             zero_lower=sum(v[1] == 0 for v in values),
                             zero_large=sum(v[2] == 0 for v in values),
                             zero_both=sum(v[1] == v[2] == 0 for v in values),
                             mean=float(np.mean(cos)) if cos else None, median=q[1],
                             iqr=q[2]-q[0] if cos else None, q1=q[0], q3=q[2],
                             negative_fraction=sum(v < 0 for v in cos)/len(cos) if cos else None,
                             lower_to_large_norm_ratio=(a2 / b2)**0.5 if b2 else None)
    return result


def measure(dispatch, batches, rnd, device):
    specs = dispatch.specs
    models = {n: dispatch.teacher(n) for n in specs}
    cfg = dispatch.cfg
    result = []
    is_depth = "d4" in specs
    small_names = ["d1", "d2", "d3"] if is_depth else ["wd1", "wd2"]
    large_name = "d4" if is_depth else "wd4"
    conditions = (["Full NCT" if cfg.distill_scheme_b else "CE-only"] if is_depth
                  else ["CE-only", "CE+AuxCE", "Full NCT"])
    for condition in conditions:
        use_width = not is_depth and condition != "CE-only"
        choices = get_local_width_student_variants(large_name, specs) if use_width else [None]
        large = {s: local_updates(dispatch, large_name, *models[large_name], s, batches,
                                  condition, rnd, device) for s in choices}
        for low_name in small_names:
            low_students = get_local_width_student_variants(low_name, specs) if use_width else []
            low = local_updates(dispatch, low_name, *models[low_name],
                                low_students[0] if low_students else None, batches, condition, rnd, device)
            for mode in low:
                by_student = {s: block_cosines(low[mode], big[mode]) for s, big in large.items()}
                comparisons = {"matched_student": by_student[low_name if use_width else None]}
                if use_width:
                    # Equal probability per legal Large student; take the mean of cosines,
                    # not the cosine of the mean gradient. Preserve undefined observations.
                    distribution = {}
                    for student, rows in by_student.items():
                        distribution.update({(n, (student, ids)): v for (n, ids), v in rows.items()})
                    comparisons["uniform_over_legal_students"] = distribution
                for policy, values in comparisons.items():
                    result.append(dict(condition=condition, mode=mode, lower=low_name, large=large_name,
                                       policy=policy, large_students=choices if policy.startswith("uniform") else
                                       [low_name if use_width else None], groups=summarize(values)))
    return result


def run_one(config, checkpoint, ds, args, output):
    cfg = load_fmp_config(config)
    set_seed(cfg.seed)
    ck = torch.load(checkpoint, map_location="cpu")
    rnd = ck["round"]
    dispatch = Dispatch(cfg, ck["pool_state"])
    del ck
    metadata = json.loads(config.read_text())
    client_ids = json.loads((ROOT / metadata["partition_path"]).read_text())["clients"][str(args.client)]
    cases = {"client_shard": client_ids, "iid": list(range(len(ds)))}
    report = dict(config=str(config), checkpoint=str(checkpoint), seed=cfg.seed, round=rnd,
                  client=args.client, batch_size=args.batch_size, fixed_batch_seed=cfg.seed,
                  K1="raw before clipping and SGD weight decay", K5="trained minus initial after 5 SGD steps",
                  learning_rate=cfg.lr*cfg.lr_decay**(rnd-1), cases={})
    for label, indices in cases.items():
        batches = fixed_batches(ds, indices, args.batch_size, 5, cfg.seed)
        report["cases"][label] = measure(dispatch, batches, rnd, args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(output, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--output-dir", type=Path, default=OUT / "shared_updates")
    ap.add_argument("--run-root", type=Path, default=OUT.parent / "fmp")
    ap.add_argument("--data-root", type=Path, default=resolve_dataset_root("cifar10"))
    ap.add_argument("--client", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if bool(args.config) != bool(args.checkpoint):
        ap.error("--config and --checkpoint must be supplied together")
    ds = get_cifar10(args.data_root, download=False).train
    if args.checkpoint:
        run_one(args.config, args.checkpoint, ds, args, args.output_dir / f"{args.config.stem}_{args.checkpoint.stem}.json")
        return
    for seed, method, rnd in itertools.product([42,43,44], ["wd_ce","wd_nct","d_ce","d_nct"], [100,500,1000]):
        name = f"fmp_{method}_seed{seed}"
        ck = args.run_root / name / "checkpoints" / f"ckpt_round_{rnd}.pt"
        run_one(CONFIGS / f"{name}.json", ck, ds, args, args.output_dir / f"{name}_r{rnd}.json")


if __name__ == "__main__":
    main()
