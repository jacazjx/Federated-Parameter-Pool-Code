#!/usr/bin/env python3
"""Importance evolution across rounds for each G experiment.

For each rq2_msgd2_G* experiment, loads multiple checkpoints at different
rounds, recomputes importance with the fixed code, and generates:
  1. Per-experiment: round comparison heatmap (columns=blocks, rows=layers,
     one subplot per round)
  2. Per-experiment: per-layer importance curve over rounds

Usage:
    python scripts/plot_importance_round_evolution.py \
        --exp-dir outputs/rq2_msgd2_G16_* \
        --rounds 50 100 200 500 1000
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "mycode")

LARGE_W0 = 64


def layer_to_stage(lidx, depths=[2, 2, 2, 2]):
    off = 0
    for s, d in enumerate(depths):
        if lidx < off + d:
            return s
        off += d
    return len(depths) - 1


def ctx_label(ctx):
    m = re.search(r"layer(\d+)", ctx)
    if m:
        lidx = int(m.group(1))
        return f"L{lidx}(S{layer_to_stage(lidx)})"
    if "stem" in ctx:
        return "Stem"
    if "head" in ctx:
        return "Head"
    return ctx.split(":")[-1]


def context_sort_key(ctx):
    if "stem" in ctx:
        return (-1, ctx)
    m = re.search(r"layer(\d+)", ctx)
    if m:
        return (int(m.group(1)), ctx)
    if "head" in ctx:
        return (999, ctx)
    return (500, ctx)


def group_to_n_h(scores, n_h):
    n = len(scores)
    if n == n_h:
        return scores
    if n < n_h:
        return scores + [0.0] * (n_h - n)
    group_size = n / n_h
    result = []
    for i in range(n_h):
        s = int(round(i * group_size))
        e = int(round((i + 1) * group_size))
        chunk = scores[s:e]
        result.append(sum(chunk) / len(chunk) if chunk else 0.0)
    return result


def recompute_importance(ckpt_path):
    from fmp.module_pool import BlockPool, FixedImportanceSelector
    from fmp.fmp_resnet import (
        build_resnet_schema, ResNetBlockPoolWrapper,
        set_resnet_block_importance,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    G = ckpt["config"].get("block_size_G", 16)
    rnd = ckpt.get("round", 0)
    nc = ckpt["config"].get("num_classes", 10)
    schema = build_resnet_schema(block_size_G=G, num_classes=nc)
    pool = BlockPool(schema)
    pool.load_state_dict(ckpt["pool_state"])
    wrapper = ResNetBlockPoolWrapper(pool)
    selector = FixedImportanceSelector(smoothing="none")
    set_resnet_block_importance(wrapper, selector)
    return G, rnd, selector._importance


def normalize(imp, G):
    n_h = LARGE_W0 // G
    return {ctx: group_to_n_h(scores, n_h) for ctx, scores in imp.items()}


# ─────────────────────────────────────────────────────────────────────
# Plot 1: Round comparison heatmap (one subplot per round)
# ─────────────────────────────────────────────────────────────────────

def plot_round_comparison(round_data, G, out_dir, exp_name):
    """round_data: {round: {ctx: [scores]}}"""
    n_h = LARGE_W0 // G
    rounds = sorted(round_data.keys())
    n_rounds = len(rounds)

    # Get all contexts
    all_ctxs = set()
    for imp in round_data.values():
        all_ctxs.update(imp.keys())
    ctxs = sorted(all_ctxs, key=context_sort_key)
    n_layers = len(ctxs)

    # Global colormap
    all_vals = []
    for imp in round_data.values():
        for scores in imp.values():
            all_vals.extend(scores)
    vmin, vmax = min(all_vals), max(all_vals)

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="lightgray")

    fig_w = n_rounds * 3 + 2
    fig_h = n_layers * 0.5 + 2
    fig, axes = plt.subplots(1, n_rounds, figsize=(fig_w, fig_h))
    if n_rounds == 1:
        axes = [axes]

    for r_idx, rnd in enumerate(rounds):
        ax = axes[r_idx]
        imp = round_data[rnd]

        matrix = np.full((n_layers, n_h), np.nan)
        y_labels = []
        for row, ctx in enumerate(ctxs):
            scores = imp.get(ctx, [0.0] * n_h)
            for j in range(min(len(scores), n_h)):
                matrix[row, j] = scores[j]
            y_labels.append(ctx_label(ctx))

        masked = np.ma.masked_invalid(matrix)
        im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation="nearest")

        ax.set_yticks(range(n_layers))
        if r_idx == 0:
            ax.set_yticklabels(y_labels, fontsize=8)
        else:
            ax.set_yticklabels([""] * n_layers)

        if n_h <= 16:
            ax.set_xticks(range(n_h))
            ax.set_xticklabels(range(n_h), fontsize=6)
        else:
            step = max(1, n_h // 8)
            ax.set_xticks(range(0, n_h, step))
            ax.set_xticklabels(range(0, n_h, step), fontsize=6)

        ax.set_title(f"R{rnd}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Block", fontsize=8)

    fig.suptitle(f"Importance Evolution — G={G} (n_h={n_h})\n{exp_name}",
                 fontsize=12, y=1.02)
    cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.04)
    cbar.set_label("Importance", fontsize=9)
    fig.tight_layout()
    p = out_dir / f"importance_round_comparison_G{G}.png"
    fig.savefig(str(p), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")


# ─────────────────────────────────────────────────────────────────────
# Plot 2: Per-layer importance curves over rounds
# ─────────────────────────────────────────────────────────────────────

def plot_importance_curves(round_data, G, out_dir, exp_name):
    """Line plots: x=round, y=importance, one line per block, subplots per layer."""
    n_h = LARGE_W0 // G
    rounds = sorted(round_data.keys())

    all_ctxs = set()
    for imp in round_data.values():
        all_ctxs.update(imp.keys())
    ctxs = sorted([c for c in all_ctxs if "layer" in c or "stem" in c],
                  key=context_sort_key)
    n_ctx = len(ctxs)

    cols = min(4, n_ctx)
    rows_fig = (n_ctx + cols - 1) // cols
    fig, axes = plt.subplots(rows_fig, cols, figsize=(cols * 3.5, rows_fig * 2.5),
                              squeeze=False)

    colors = plt.cm.tab10(np.linspace(0, 1, min(n_h, 10)))

    for idx, ctx in enumerate(ctxs):
        r, c = divmod(idx, cols)
        ax = axes[r][c]

        # Collect importance per block over rounds
        for blk in range(min(n_h, 10)):  # Show at most 10 blocks
            vals = []
            for rnd in rounds:
                scores = round_data[rnd].get(ctx, [0.0] * n_h)
                vals.append(scores[blk] if blk < len(scores) else 0.0)
            ax.plot(rounds, vals, marker="o", markersize=3, linewidth=1.2,
                    color=colors[blk], label=f"b{blk}")

        ax.set_title(ctx_label(ctx), fontsize=9)
        ax.set_xlabel("Round", fontsize=7)
        ax.set_ylabel("Imp", fontsize=7)
        ax.tick_params(labelsize=6)
        if idx == 0:
            ax.legend(fontsize=5, ncol=2, loc="upper right")

    # Hide unused subplots
    for idx in range(n_ctx, rows_fig * cols):
        r, c = divmod(idx, cols)
        axes[r][c].set_visible(False)

    fig.suptitle(f"Block Importance Over Rounds — G={G} (n_h={n_h})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = out_dir / f"importance_curves_G{G}.png"
    fig.savefig(str(p), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")


# ─────────────────────────────────────────────────────────────────────
# Plot 3: Max/Min ratio evolution over rounds
# ─────────────────────────────────────────────────────────────────────

def plot_disparity_evolution(round_data, G, out_dir, exp_name):
    """Line plot: x=round, y=max/min ratio, one line per layer."""
    rounds = sorted(round_data.keys())

    all_ctxs = set()
    for imp in round_data.values():
        all_ctxs.update(imp.keys())
    ctxs = sorted([c for c in all_ctxs if "layer" in c], key=context_sort_key)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(ctxs)))

    for idx, ctx in enumerate(ctxs):
        ratios = []
        for rnd in rounds:
            scores = round_data[rnd].get(ctx, [])
            nonzero = [s for s in scores if s > 1e-10]
            if nonzero and min(nonzero) > 1e-10:
                ratios.append(max(nonzero) / min(nonzero))
            else:
                ratios.append(1.0)
        ax.plot(rounds, ratios, marker="o", markersize=4, linewidth=1.5,
                color=colors[idx], label=ctx_label(ctx))

    ax.set_xlabel("Round", fontsize=10)
    ax.set_ylabel("Max / Min Ratio", fontsize=10)
    ax.set_title(f"Importance Disparity Evolution — G={G}", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out_dir / f"importance_disparity_evolution_G{G}.png"
    fig.savefig(str(p), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dirs", nargs="+", required=True,
                        help="Experiment directories (e.g. outputs/rq2_msgd2_G16_*)")
    parser.add_argument("--rounds", nargs="+", type=int,
                        default=[50, 100, 200, 500, 1000])
    args = parser.parse_args()

    for exp_dir_pattern in args.exp_dirs:
        for exp_dir_str in sorted(glob.glob(exp_dir_pattern)):
            exp_dir = Path(exp_dir_str)
            exp_name = exp_dir.name
            print(f"\n[{exp_name}]")

            # Load all rounds
            round_data = {}
            G_val = None
            for rnd in args.rounds:
                ckpt_path = exp_dir / "checkpoints" / f"ckpt_round_{rnd}.pt"
                if not ckpt_path.exists():
                    print(f"  R{rnd}: checkpoint not found, skipping")
                    continue
                G, actual_rnd, imp = recompute_importance(str(ckpt_path))
                G_val = G
                n_h = LARGE_W0 // G
                round_data[rnd] = normalize(imp, G)
                print(f"  R{rnd}: OK (n_h={n_h})")

            if not round_data or G_val is None:
                print("  No data loaded")
                continue

            plot_round_comparison(round_data, G_val, exp_dir, exp_name)
            plot_importance_curves(round_data, G_val, exp_dir, exp_name)
            plot_disparity_evolution(round_data, G_val, exp_dir, exp_name)


if __name__ == "__main__":
    main()
