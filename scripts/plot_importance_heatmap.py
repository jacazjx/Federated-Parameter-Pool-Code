#!/usr/bin/env python3
"""Importance distribution heatmap for FMP block pool.

Generates two heatmaps from block_timeseries CSV:
  1. Snapshot heatmap: importance per (layer, block) at a given round
  2. Evolution heatmap: importance of selected blocks over training rounds

Automatically adapts to any G (block granularity) by reading actual
block indices from the CSV data.

Usage:
    python scripts/plot_importance_heatmap.py <timeseries_csv> [--round R] [--out DIR]
    python scripts/plot_importance_heatmap.py outputs/analysis/block_timeseries_*.csv

Examples:
    # Snapshot at final round (default)
    python scripts/plot_importance_heatmap.py data.csv

    # Snapshot at round 100
    python scripts/plot_importance_heatmap.py data.csv --round 100

    # Also generate evolution heatmap for layer0
    python scripts/plot_importance_heatmap.py data.csv --evolution
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


# ─────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────

def load_timeseries(csv_path: str) -> List[dict]:
    """Load block timeseries CSV into list of dicts."""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            rows.append({
                "round": int(r["round"]),
                "stage": int(r["stage"]) if r["stage"] not in ("", "-1") else -1,
                "context": r["context"],
                "block_idx": int(r["block_idx"]),
                "importance": float(r["importance_score"]) if r["importance_score"] else float("nan"),
                "update_norm_avg": float(r["update_norm_avg"]) if r["update_norm_avg"] else 0.0,
                "update_norm_tiny": float(r["update_norm_tiny"]) if r["update_norm_tiny"] else 0.0,
                "update_norm_small": float(r["update_norm_small"]) if r["update_norm_small"] else 0.0,
                "update_norm_base": float(r["update_norm_base"]) if r["update_norm_base"] else 0.0,
                "update_norm_large": float(r["update_norm_large"]) if r["update_norm_large"] else 0.0,
                "sel_count": int(r["selection_count_round"]) if r["selection_count_round"] else 0,
            })
    return rows


def get_structure(rows: List[dict]) -> Dict[str, List[int]]:
    """Extract {context: sorted list of block indices} from data."""
    struct: Dict[str, set] = defaultdict(set)
    for r in rows:
        struct[r["context"]].add(r["block_idx"])
    return {ctx: sorted(blocks) for ctx, blocks in struct.items()}


def context_sort_key(ctx: str) -> Tuple[int, str]:
    """Sort contexts: layers by index, 'other' at end."""
    if "layer" in ctx:
        try:
            idx = int(ctx.split("layer")[-1])
            return (0, f"{idx:04d}")
        except ValueError:
            pass
    if "other" in ctx or "stem" in ctx:
        return (1, ctx)
    return (2, ctx)


def layer_to_stage(layer_idx: int, stage_depths: List[int] = [2, 2, 2, 2]) -> int:
    """Map flat layer index to stage index."""
    offset = 0
    for s, d in enumerate(stage_depths):
        if layer_idx < offset + d:
            return s
        offset += d
    return len(stage_depths) - 1


# ─────────────────────────────────────────────────────────────────────
# Plot 1: Importance snapshot heatmap at a given round
# ─────────────────────────────────────────────────────────────────────

def plot_snapshot_heatmap(
    rows: List[dict],
    target_round: int,
    out_path: str,
    title_suffix: str = "",
) -> None:
    """Heatmap: rows = layers (contexts), columns = block indices, color = importance."""
    # Filter to target round
    round_data = [r for r in rows if r["round"] == target_round]
    if not round_data:
        print(f"No data for round {target_round}")
        return

    structure = get_structure(rows)
    contexts = sorted(structure.keys(), key=context_sort_key)
    # Exclude 'other' (stem/head) for cleaner viz
    contexts = [c for c in contexts if "layer" in c]

    max_blocks = max(len(structure[c]) for c in contexts)

    # Build matrix
    matrix = np.full((len(contexts), max_blocks), np.nan)
    for r in round_data:
        if r["context"] not in contexts:
            continue
        row_idx = contexts.index(r["context"])
        col_idx = r["block_idx"]
        if col_idx < max_blocks:
            matrix[row_idx, col_idx] = r["importance"]

    # Derive stage info for y-labels
    y_labels = []
    for ctx in contexts:
        if "layer" in ctx:
            try:
                lidx = int(ctx.split("layer")[-1])
                stage = layer_to_stage(lidx)
                y_labels.append(f"L{lidx} (S{stage})")
            except ValueError:
                y_labels.append(ctx.split(":")[-1])
        else:
            y_labels.append(ctx.split(":")[-1])

    # Determine per-row block count for annotation
    n_blocks_per_row = [len(structure[c]) for c in contexts]

    # Plot
    fig, ax = plt.subplots(figsize=(max(10, max_blocks * 0.5), max(4, len(contexts) * 0.6)))

    # Use diverging colormap centered on mean importance
    valid = matrix[~np.isnan(matrix)]
    if len(valid) == 0:
        print("No valid importance data")
        return

    vmin, vmax = np.nanmin(matrix), np.nanmax(matrix)
    vmean = np.nanmean(matrix)

    # Masked array for NaN cells
    masked = np.ma.masked_invalid(matrix)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="lightgray")

    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")

    # Annotate cells with values
    for i in range(matrix.shape[0]):
        for j in range(n_blocks_per_row[i]):
            val = matrix[i, j]
            if not np.isnan(val):
                # Text color: white on dark cells, black on light cells
                text_color = "white" if val > (vmin + vmax) / 2 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=max(5, min(8, 200 // max_blocks)), color=text_color)

    # Draw block boundaries for each row
    for i, nb in enumerate(n_blocks_per_row):
        ax.plot([nb - 0.5, nb - 0.5], [i - 0.5, i + 0.5],
                color="black", linewidth=1.5, linestyle="--", alpha=0.5)

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Block Index")
    ax.set_ylabel("Layer (Stage)")
    ax.set_title(f"Importance Distribution at Round {target_round}" +
                 (f" — {title_suffix}" if title_suffix else ""))

    # X ticks
    ax.set_xticks(range(max_blocks))
    ax.set_xticklabels(range(max_blocks), fontsize=max(5, min(8, 200 // max_blocks)))

    # Add block count annotation on right side
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(range(len(n_blocks_per_row)))
    ax2.set_yticklabels([f"({n})" for n in n_blocks_per_row], fontsize=8)
    ax2.set_ylabel("(n_blocks)")

    plt.colorbar(im, ax=[ax, ax2], label="Importance Score", shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved snapshot heatmap: {out_path}")


# ─────────────────────────────────────────────────────────────────────
# Plot 2: Importance evolution heatmap (blocks × rounds)
# ─────────────────────────────────────────────────────────────────────

def plot_evolution_heatmap(
    rows: List[dict],
    out_path: str,
    title_suffix: str = "",
) -> None:
    """One subplot per layer: x=round, y=block_idx, color=importance."""
    structure = get_structure(rows)
    contexts = sorted(
        [c for c in structure.keys() if "layer" in c],
        key=context_sort_key,
    )
    if not contexts:
        print("No layer contexts found")
        return

    rounds = sorted(set(r["round"] for r in rows))
    n_rounds = len(rounds)
    round_to_idx = {r: i for i, r in enumerate(rounds)}

    n_layers = len(contexts)
    fig, axes = plt.subplots(n_layers, 1, figsize=(max(10, n_rounds * 0.06), n_layers * 1.8),
                              sharex=True)
    if n_layers == 1:
        axes = [axes]

    # Global min/max for consistent colormap
    all_imp = [r["importance"] for r in rows
               if not np.isnan(r["importance"]) and "layer" in r["context"]]
    if not all_imp:
        print("No importance data")
        return
    vmin, vmax = min(all_imp), max(all_imp)

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="lightgray")

    for ax_idx, ctx in enumerate(contexts):
        ax = axes[ax_idx]
        blocks = structure[ctx]
        n_blocks = len(blocks)

        matrix = np.full((n_blocks, n_rounds), np.nan)
        for r in rows:
            if r["context"] != ctx:
                continue
            ridx = round_to_idx.get(r["round"])
            if ridx is None:
                continue
            bidx = r["block_idx"]
            if bidx < n_blocks:
                matrix[bidx, ridx] = r["importance"]

        masked = np.ma.masked_invalid(matrix)
        im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation="nearest", origin="lower")

        # Label
        if "layer" in ctx:
            try:
                lidx = int(ctx.split("layer")[-1])
                stage = layer_to_stage(lidx)
                label = f"L{lidx}(S{stage}) [{n_blocks}blk]"
            except ValueError:
                label = ctx.split(":")[-1]
        else:
            label = ctx.split(":")[-1]

        ax.set_ylabel(label, fontsize=8)
        ax.set_yticks(range(n_blocks))
        ax.set_yticklabels(range(n_blocks), fontsize=max(5, min(7, 100 // n_blocks)))

    axes[-1].set_xlabel("Round")
    # Set x ticks at intervals
    tick_interval = max(1, n_rounds // 10)
    tick_positions = list(range(0, n_rounds, tick_interval))
    tick_labels = [rounds[i] for i in tick_positions]
    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels(tick_labels, fontsize=8)

    fig.suptitle(f"Importance Evolution Over Training" +
                 (f" — {title_suffix}" if title_suffix else ""),
                 fontsize=12)
    fig.colorbar(im, ax=axes, label="Importance", shrink=0.6)
    fig.tight_layout(rect=[0, 0, 0.92, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved evolution heatmap: {out_path}")


# ─────────────────────────────────────────────────────────────────────
# Plot 3: Update norm per tier heatmap (sharing degree visualization)
# ─────────────────────────────────────────────────────────────────────

def plot_tier_update_norm_heatmap(
    rows: List[dict],
    target_round: int,
    out_path: str,
    title_suffix: str = "",
) -> None:
    """Heatmap: rows=layers, columns=block_idx, 4 sub-heatmaps for each tier's update norm."""
    round_data = [r for r in rows if r["round"] == target_round]
    if not round_data:
        print(f"No data for round {target_round}")
        return

    structure = get_structure(rows)
    contexts = sorted(
        [c for c in structure.keys() if "layer" in c],
        key=context_sort_key,
    )
    max_blocks = max(len(structure[c]) for c in contexts)
    tiers = ["tiny", "small", "base", "large"]
    tier_keys = ["update_norm_tiny", "update_norm_small", "update_norm_base", "update_norm_large"]

    fig, axes = plt.subplots(1, 4, figsize=(max(12, max_blocks * 2), max(4, len(contexts) * 0.6)),
                              sharey=True)

    # Global vmax for consistent coloring
    all_norms = []
    for r in round_data:
        for tk in tier_keys:
            v = r[tk]
            if v > 0:
                all_norms.append(v)
    vmax = max(all_norms) if all_norms else 1.0

    cmap = plt.cm.Blues.copy()
    cmap.set_bad(color="white")

    y_labels = []
    for ctx in contexts:
        if "layer" in ctx:
            try:
                lidx = int(ctx.split("layer")[-1])
                stage = layer_to_stage(lidx)
                y_labels.append(f"L{lidx}(S{stage})")
            except ValueError:
                y_labels.append(ctx.split(":")[-1])
        else:
            y_labels.append(ctx.split(":")[-1])

    for t_idx, (tier, tk) in enumerate(zip(tiers, tier_keys)):
        ax = axes[t_idx]
        matrix = np.full((len(contexts), max_blocks), np.nan)

        for r in round_data:
            if r["context"] not in contexts:
                continue
            row_idx = contexts.index(r["context"])
            col_idx = r["block_idx"]
            val = r[tk]
            if col_idx < max_blocks:
                matrix[row_idx, col_idx] = val if val > 0 else np.nan

        masked = np.ma.masked_invalid(matrix)
        im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                       interpolation="nearest")

        ax.set_title(tier, fontsize=10, fontweight="bold")
        ax.set_xlabel("Block Index")
        if t_idx == 0:
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels)

        ax.set_xticks(range(max_blocks))
        ax.set_xticklabels(range(max_blocks), fontsize=max(5, min(7, 150 // max_blocks)))

    fig.suptitle(f"Per-Tier Update Norm at Round {target_round}" +
                 (f" — {title_suffix}" if title_suffix else ""),
                 fontsize=12)
    fig.colorbar(im, ax=axes, label="Update Norm", shrink=0.6)
    fig.tight_layout(rect=[0, 0, 0.92, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved tier update norm heatmap: {out_path}")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FMP Importance Heatmap Visualization")
    parser.add_argument("csv_path", help="Path to block_timeseries CSV")
    parser.add_argument("--round", type=int, default=-1,
                        help="Target round for snapshot (-1 = last round)")
    parser.add_argument("--evolution", action="store_true",
                        help="Also generate importance evolution heatmap")
    parser.add_argument("--tier-norms", action="store_true",
                        help="Also generate per-tier update norm heatmap")
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory (default: same as CSV)")
    parser.add_argument("--suffix", type=str, default="",
                        help="Title suffix for plot labeling")
    args = parser.parse_args()

    csv_path = args.csv_path
    if not Path(csv_path).exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    rows = load_timeseries(csv_path)
    if not rows:
        print("No data in CSV")
        sys.exit(1)

    rounds = sorted(set(r["round"] for r in rows))
    target_round = args.round if args.round > 0 else rounds[-1]

    out_dir = Path(args.out) if args.out else Path(csv_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(csv_path).stem

    # Detect G from data
    structure = get_structure(rows)
    layer_contexts = [c for c in structure if "layer" in c]
    if layer_contexts:
        first_layer = sorted(layer_contexts, key=context_sort_key)[0]
        n_blocks_first = len(structure[first_layer])
        # Infer: layer0 with 2 BasicBlocks has 2× blocks in the timeseries
        # For ResNet-18 stage 0 (64 channels), n_blocks = 64/G
        # But timeseries groups by context (flat layer index), so this is per-layer blocks
        print(f"Data structure: {len(layer_contexts)} layers, "
              f"first layer has {n_blocks_first} blocks")

    suffix = args.suffix

    # 1. Snapshot heatmap
    plot_snapshot_heatmap(
        rows, target_round,
        str(out_dir / f"{stem}_snapshot_R{target_round}.png"),
        title_suffix=suffix,
    )

    # 2. Evolution heatmap
    if args.evolution:
        plot_evolution_heatmap(
            rows,
            str(out_dir / f"{stem}_evolution.png"),
            title_suffix=suffix,
        )

    # 3. Tier update norm heatmap
    if args.tier_norms:
        plot_tier_update_norm_heatmap(
            rows, target_round,
            str(out_dir / f"{stem}_tier_norms_R{target_round}.png"),
            title_suffix=suffix,
        )


if __name__ == "__main__":
    main()
