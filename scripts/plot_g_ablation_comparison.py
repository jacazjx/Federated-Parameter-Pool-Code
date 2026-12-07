#!/usr/bin/env python3
"""Cross-G comparison plots for the G ablation study (RQ2).

Generates:
1. Intrinsic dimensionality vs G (per stage, final round)
2. Effective rank vs G (per tier, final round)
3. Cross-tier CKA vs G (per stage, final round)
4. Accuracy curves vs G (from metrics.jsonl)
5. SV concentration vs G (per stage, final round)
"""
from __future__ import annotations

import csv, json, sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TIERS = ["tiny", "small", "base", "large"]
TIER_COLORS = {"tiny": "#1f77b4", "small": "#ff7f0e", "base": "#2ca02c", "large": "#d62728"}
TIER_MARKERS = {"tiny": "o", "small": "s", "base": "^", "large": "D"}
STAGE_COLORS = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c", 3: "#d62728"}
G_VALUES = [1, 2, 4, 8, 16]
REP_BLOCKS = {0: "layer1.0", 1: "layer2.0", 2: "layer3.0", 3: "layer4.0"}

try:
    plt.style.use("seaborn-v0_8-white")
except OSError:
    plt.style.use("seaborn-white")
plt.rcParams["axes.grid"] = False


def load_csv(path: Path) -> List[dict]:
    INT_KEYS = {"round", "stage"}
    FLOAT_KEYS = {"intrinsic_dim", "effective_rank", "sv_top1_ratio", "sv_top5_ratio", "cka_score"}
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: int(v) if k in INT_KEYS else float(v) if k in FLOAT_KEYS else v
                         for k, v in r.items()})
    return rows


def load_metrics_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def plot_accuracy_curves(g_data: Dict[int, List[dict]], out_dir: Path) -> None:
    """Accuracy over rounds for each G, per tier + average."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.5), sharey=True)
    fig.suptitle("Accuracy Curves by Block Granularity (G)", fontsize=12)

    plot_keys = TIERS + ["avg"]
    plot_titles = TIERS + ["average"]

    g_colors = {1: "#e41a1c", 2: "#377eb8", 4: "#4daf4a", 8: "#984ea3", 16: "#ff7f00"}

    for ax_idx, (key, title) in enumerate(zip(plot_keys, plot_titles)):
        ax = axes[ax_idx]
        for G in G_VALUES:
            if G not in g_data:
                continue
            metrics = g_data[G]
            rounds = [int(r["round"]) for r in metrics]
            if key == "avg":
                accs = [r.get("avg_submodel_acc", r.get("avg_acc", 0)) for r in metrics]
            else:
                accs = [r.get(f"acc_{key}", 0) for r in metrics]
            ax.plot(rounds, accs, color=g_colors[G], linewidth=1.0, alpha=0.85, label=f"G={G}")
        ax.set_title(title.capitalize(), fontsize=10)
        ax.set_xlabel("Round", fontsize=9)
        if ax_idx == 0:
            ax.set_ylabel("Accuracy", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, out_dir / "accuracy_vs_G")


def plot_intrinsic_dim_vs_g(g_manifold: Dict[int, List[dict]], out_dir: Path) -> None:
    """Final-round intrinsic dimensionality vs G, one subplot per stage."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    fig.suptitle("Intrinsic Dimensionality vs Block Granularity (G) — Final Round", fontsize=11)

    for si, stage in enumerate(range(4)):
        ax = axes[si]
        rep_block = REP_BLOCKS[stage]
        for tier in TIERS:
            xs, ys = [], []
            for G in G_VALUES:
                if G not in g_manifold:
                    continue
                rows = g_manifold[G]
                final_round = max(r["round"] for r in rows)
                vals = [r["intrinsic_dim"] for r in rows
                        if r["round"] == final_round and r["tier"] == tier and r["block_name"] == rep_block]
                if vals:
                    xs.append(G)
                    ys.append(np.mean(vals))
            if xs:
                ax.plot(xs, ys, "-o", color=TIER_COLORS[tier], marker=TIER_MARKERS[tier],
                        markersize=5, linewidth=1.2, label=tier)
        ax.set_title(f"Stage {stage} ({rep_block})", fontsize=10)
        ax.set_xlabel("G", fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(G_VALUES)
        ax.set_xticklabels([str(g) for g in G_VALUES])
        if si == 0:
            ax.set_ylabel("Intrinsic Dim (PR)", fontsize=9)
        ax.legend(fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, out_dir / "intrinsic_dim_vs_G")


def plot_effective_rank_vs_g(g_manifold: Dict[int, List[dict]], out_dir: Path) -> None:
    """Final-round effective rank vs G, one subplot per tier."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    fig.suptitle("Effective Rank vs Block Granularity (G) — Final Round", fontsize=11)

    for ti, tier in enumerate(TIERS):
        ax = axes[ti]
        for stage in range(4):
            rep_block = REP_BLOCKS[stage]
            xs, ys = [], []
            for G in G_VALUES:
                if G not in g_manifold:
                    continue
                rows = g_manifold[G]
                final_round = max(r["round"] for r in rows)
                vals = [r["effective_rank"] for r in rows
                        if r["round"] == final_round and r["tier"] == tier and r["block_name"] == rep_block]
                if vals:
                    xs.append(G)
                    ys.append(np.mean(vals))
            if xs:
                ax.plot(xs, ys, "-o", color=STAGE_COLORS[stage], markersize=5,
                        linewidth=1.2, label=f"stage {stage}")
        ax.set_title(tier.capitalize(), fontsize=10)
        ax.set_xlabel("G", fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(G_VALUES)
        ax.set_xticklabels([str(g) for g in G_VALUES])
        if ti == 0:
            ax.set_ylabel("Effective Rank", fontsize=9)
        ax.legend(fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, out_dir / "effective_rank_vs_G")


def plot_cka_vs_g(g_cka: Dict[int, List[dict]], out_dir: Path) -> None:
    """Final-round avg CKA vs G, one subplot per stage. Shows tier-pair similarity."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    fig.suptitle("Cross-Tier CKA vs Block Granularity (G) — Final Round", fontsize=11)

    pair_colors = {
        ("tiny", "small"): "#1f77b4",
        ("tiny", "large"): "#d62728",
        ("small", "base"): "#2ca02c",
        ("base", "large"): "#ff7f0e",
        ("tiny", "base"): "#9467bd",
        ("small", "large"): "#8c564b",
    }

    for si, stage in enumerate(range(4)):
        ax = axes[si]
        rep_block = REP_BLOCKS[stage]

        for pair, color in pair_colors.items():
            xs, ys = [], []
            for G in G_VALUES:
                if G not in g_cka:
                    continue
                rows = g_cka[G]
                final_round = max(r["round"] for r in rows)
                vals = [r["cka_score"] for r in rows
                        if r["round"] == final_round and r["block_name"] == rep_block
                        and ((r["tier1"] == pair[0] and r["tier2"] == pair[1])
                             or (r["tier1"] == pair[1] and r["tier2"] == pair[0]))]
                if vals:
                    xs.append(G)
                    ys.append(np.mean(vals))
            if xs:
                label = f"{pair[0][0].upper()}-{pair[1][0].upper()}"
                ax.plot(xs, ys, "-o", color=color, markersize=4, linewidth=1.0, label=label)

        ax.set_title(f"Stage {stage}", fontsize=10)
        ax.set_xlabel("G", fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(G_VALUES)
        ax.set_xticklabels([str(g) for g in G_VALUES])
        ax.set_ylim(0, 1.05)
        if si == 0:
            ax.set_ylabel("CKA Score", fontsize=9)
        ax.legend(fontsize=6, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, out_dir / "cka_vs_G")


def plot_sv_concentration_vs_g(g_manifold: Dict[int, List[dict]], out_dir: Path) -> None:
    """Final-round SV top-5 ratio vs G, per stage."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    fig.suptitle("SV Concentration (Top-5 Ratio) vs G — Final Round", fontsize=11)

    for si, stage in enumerate(range(4)):
        ax = axes[si]
        rep_block = REP_BLOCKS[stage]
        for tier in TIERS:
            xs, ys = [], []
            for G in G_VALUES:
                if G not in g_manifold:
                    continue
                rows = g_manifold[G]
                final_round = max(r["round"] for r in rows)
                vals = [r["sv_top5_ratio"] for r in rows
                        if r["round"] == final_round and r["tier"] == tier and r["block_name"] == rep_block]
                if vals:
                    xs.append(G)
                    ys.append(np.mean(vals))
            if xs:
                ax.plot(xs, ys, "-o", color=TIER_COLORS[tier], marker=TIER_MARKERS[tier],
                        markersize=5, linewidth=1.2, label=tier)
        ax.set_title(f"Stage {stage}", fontsize=10)
        ax.set_xlabel("G", fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(G_VALUES)
        ax.set_xticklabels([str(g) for g in G_VALUES])
        if si == 0:
            ax.set_ylabel("SV Top-5 Ratio", fontsize=9)
        ax.legend(fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, out_dir / "sv_concentration_vs_G")


def _save(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight", dpi=150)
    fig.savefig(str(stem) + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  saved {stem.name}.pdf / .png")


def main():
    import argparse
    p = argparse.ArgumentParser(description="Cross-G comparison plots for RQ2 G ablation")
    p.add_argument("--run-dirs", nargs="+", required=True,
                    help="Run output dirs, one per G value (auto-detects G from dir name)")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect G from dir name (e.g., "rq2_v7_G16_..." -> G=16)
    g_metrics: Dict[int, List[dict]] = {}
    g_manifold: Dict[int, List[dict]] = {}
    g_cka: Dict[int, List[dict]] = {}

    for d in args.run_dirs:
        d = Path(d)
        # Extract G from dir name
        name = d.name
        g_val = None
        for part in name.split("_"):
            if part.startswith("G") and part[1:].isdigit():
                g_val = int(part[1:])
                break
        if g_val is None:
            print(f"Warning: cannot extract G from {name}, skipping")
            continue

        # Load data
        metrics_jsonl = d / "metrics.jsonl"
        manifold_csv = d / "manifold_metrics.csv"
        cka_csv = d / "manifold_cka.csv"

        if metrics_jsonl.exists():
            g_metrics[g_val] = load_metrics_jsonl(metrics_jsonl)
            print(f"G={g_val}: loaded {len(g_metrics[g_val])} metric rows")
        if manifold_csv.exists():
            g_manifold[g_val] = load_csv(manifold_csv)
            print(f"G={g_val}: loaded {len(g_manifold[g_val])} manifold rows")
        if cka_csv.exists():
            g_cka[g_val] = load_csv(cka_csv)
            print(f"G={g_val}: loaded {len(g_cka[g_val])} CKA rows")

    # Generate comparison plots
    print("\n--- Generating cross-G comparison plots ---")

    if g_metrics:
        print("1. Accuracy curves...")
        plot_accuracy_curves(g_metrics, args.output_dir)

    if g_manifold:
        print("2. Intrinsic dimensionality vs G...")
        plot_intrinsic_dim_vs_g(g_manifold, args.output_dir)
        print("3. Effective rank vs G...")
        plot_effective_rank_vs_g(g_manifold, args.output_dir)
        print("4. SV concentration vs G...")
        plot_sv_concentration_vs_g(g_manifold, args.output_dir)

    if g_cka:
        print("5. Cross-tier CKA vs G...")
        plot_cka_vs_g(g_cka, args.output_dir)

    print(f"\nAll comparison plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()
