#!/usr/bin/env python3
"""Plot manifold analysis results from ManifoldAnalyzer CSV outputs."""
from __future__ import annotations

import argparse, csv, sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TIERS = ["tiny", "small", "base", "large"]
STAGE_COLORS = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c", 3: "#d62728"}
TIER_COLORS = {"tiny": "#1f77b4", "small": "#ff7f0e", "base": "#2ca02c", "large": "#d62728"}
BLOCK_ORDER = [f"layer{s}.{b}" for s in range(1, 5) for b in range(2)]
REP_BLOCKS = {0: "layer1.0", 1: "layer2.0", 2: "layer3.0", 3: "layer4.0"}

try:
    plt.style.use("seaborn-v0_8-white")
except OSError:
    plt.style.use("seaborn-white")
plt.rcParams["axes.grid"] = False


# ── CSV loaders ──────────────────────────────────────────────────────

_INT_KEYS = {"round", "stage"}
_FLOAT_KEYS = {"intrinsic_dim", "effective_rank", "sv_top1_ratio", "sv_top5_ratio", "cka_score"}

def _load_csv(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: int(v) if k in _INT_KEYS else float(v) if k in _FLOAT_KEYS else v
                         for k, v in r.items()})
    return rows

def _pick_rounds(available: List[int], requested: Optional[List[int]]) -> List[int]:
    s = sorted(set(available))
    if not s:
        return []
    if requested:
        p = [r for r in requested if r in s]
        return p if p else s[-1:]
    if len(s) <= 4:
        return s
    idx = [0, len(s) // 3, 2 * len(s) // 3, len(s) - 1]
    return sorted(set(s[i] for i in idx))

def _block_idx(name: str) -> int:
    parts = name.split(".")
    try:
        return int(parts[1]) if len(parts) >= 2 else 0
    except ValueError:
        return 0


# ── Plot 1: intrinsic dimensionality time series ─────────────────────

def plot_intrinsic_dim(
    metrics: List[dict], out_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    fig.suptitle("Intrinsic Dimensionality (PR) Over Rounds", fontsize=11)

    for ax_idx, tier in enumerate(TIERS):
        ax = axes[ax_idx]
        tier_rows = [r for r in metrics if r["tier"] == tier]
        if not tier_rows:
            ax.set_title(tier, fontsize=10)
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="gray")
            continue

        # group by block_name
        by_block: Dict[str, Tuple[List[int], List[float]]] = defaultdict(
            lambda: ([], [])
        )
        for r in tier_rows:
            xs, ys = by_block[r["block_name"]]
            xs.append(r["round"])
            ys.append(r["intrinsic_dim"])

        for block_name in BLOCK_ORDER:
            if block_name not in by_block:
                continue
            xs, ys = by_block[block_name]
            stage = int(block_name.split(".")[0].replace("layer", "")) - 1
            idx_in_stage = _block_idx(block_name)
            style = "-" if idx_in_stage == 0 else "--"
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            ax.plot(
                [xs[i] for i in order],
                [ys[i] for i in order],
                style,
                color=STAGE_COLORS.get(stage, "black"),
                linewidth=1.2,
                alpha=0.85,
                label=block_name,
            )
        ax.set_title(tier, fontsize=10)
        ax.set_xlabel("Round", fontsize=9)
        if ax_idx == 0:
            ax.set_ylabel("Intrinsic Dimensionality (PR)", fontsize=9)

    # Legend: stage colors
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=STAGE_COLORS[s], lw=1.5, label=f"stage {s}")
        for s in sorted(STAGE_COLORS)
    ]
    handles += [
        Line2D([0], [0], color="gray", ls="-", lw=1.2, label="block .0 (shared)"),
        Line2D([0], [0], color="gray", ls="--", lw=1.2, label="block .1 (secondary)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8,
               frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    _save(fig, out_dir / "intrinsic_dim_timeseries")


# ── Plot 2: effective rank heatmap ───────────────────────────────────

def plot_effective_rank_heatmap(
    metrics: List[dict], out_dir: Path,
    snapshot_rounds: Optional[List[int]] = None,
) -> None:
    all_rounds = [r["round"] for r in metrics]
    rounds = _pick_rounds(all_rounds, snapshot_rounds)
    if not rounds:
        print("[plot_manifold] No rounds available for heatmap, skipping.")
        return

    n_cols = len(rounds)
    fig, axes = plt.subplots(
        1, n_cols, figsize=(3.0 * n_cols + 0.8, 2.8), squeeze=False
    )
    fig.suptitle("Effective Rank by Block and Tier", fontsize=11)

    blocks_present = sorted(
        {r["block_name"] for r in metrics},
        key=lambda b: BLOCK_ORDER.index(b) if b in BLOCK_ORDER else 999,
    )
    n_blocks = len(blocks_present)
    n_tiers = len(TIERS)

    vmin = min((r["effective_rank"] for r in metrics), default=0)
    vmax = max((r["effective_rank"] for r in metrics), default=1)

    for col, rnd in enumerate(rounds):
        ax = axes[0, col]
        mat = np.full((n_tiers, n_blocks), np.nan)
        rnd_rows = [r for r in metrics if r["round"] == rnd]
        for r in rnd_rows:
            bi = blocks_present.index(r["block_name"]) if r["block_name"] in blocks_present else -1
            ti = TIERS.index(r["tier"]) if r["tier"] in TIERS else -1
            if bi >= 0 and ti >= 0:
                mat[ti, bi] = r["effective_rank"]

        im = ax.imshow(
            mat, aspect="auto", cmap="YlOrRd", vmin=vmin, vmax=vmax,
            origin="lower",
        )
        ax.set_xticks(range(n_blocks))
        ax.set_xticklabels(blocks_present, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(n_tiers))
        ax.set_yticklabels(TIERS, fontsize=8)
        ax.set_title(f"Round {rnd}", fontsize=9)

        for ti in range(n_tiers):
            for bi in range(n_blocks):
                val = mat[ti, bi]
                if not np.isnan(val):
                    ax.text(bi, ti, f"{val:.1f}", ha="center", va="center",
                            fontsize=6, color="black" if val < (vmin + vmax) / 2 else "white")

    fig.subplots_adjust(right=0.88, top=0.90)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Effective Rank")
    _save(fig, out_dir / "effective_rank_heatmap")


# ── Plot 3: cross-tier CKA matrices ─────────────────────────────────

def plot_cka_matrices(
    cka_rows: List[dict], out_dir: Path,
    snapshot_rounds: Optional[List[int]] = None,
) -> None:
    all_rounds = [r["round"] for r in cka_rows]
    rounds = _pick_rounds(all_rounds, snapshot_rounds)
    if not rounds:
        print("[plot_manifold] No rounds available for CKA matrices, skipping.")
        return

    stages = sorted(REP_BLOCKS.keys())
    n_stages = len(stages)
    n_cols = len(rounds)

    fig, axes = plt.subplots(
        n_stages, n_cols, figsize=(2.8 * n_cols + 0.6, 2.5 * n_stages),
        squeeze=False,
    )
    fig.suptitle("Cross-Tier CKA (Representative Blocks)", fontsize=11, y=0.98)

    for si, stage in enumerate(stages):
        rep_block = REP_BLOCKS[stage]
        for ci, rnd in enumerate(rounds):
            ax = axes[si, ci]
            mat = np.full((4, 4), np.nan)
            np.fill_diagonal(mat, 1.0)

            relevant = [
                r for r in cka_rows
                if r["round"] == rnd and r["block_name"] == rep_block
            ]
            for r in relevant:
                i1 = TIERS.index(r["tier1"]) if r["tier1"] in TIERS else -1
                i2 = TIERS.index(r["tier2"]) if r["tier2"] in TIERS else -1
                if i1 >= 0 and i2 >= 0:
                    mat[i1, i2] = r["cka_score"]
                    mat[i2, i1] = r["cka_score"]

            im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues", origin="upper")
            ax.set_xticks(range(4))
            ax.set_yticks(range(4))
            tl = [t[0].upper() for t in TIERS]  # T, S, B, L
            ax.set_xticklabels(tl, fontsize=7)
            ax.set_yticklabels(tl, fontsize=7)

            for yi in range(4):
                for xi in range(4):
                    val = mat[yi, xi]
                    if not np.isnan(val):
                        ax.text(xi, yi, f"{val:.2f}", ha="center", va="center",
                                fontsize=6,
                                color="white" if val > 0.6 else "black")

            if si == 0:
                ax.set_title(f"Rnd {rnd}", fontsize=9)
            if ci == 0:
                ax.set_ylabel(f"Stage {stage}\n({rep_block})", fontsize=8)

    fig.tight_layout(rect=[0, 0, 0.95, 0.95])
    cbar_ax = fig.add_axes([0.96, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="CKA")
    _save(fig, out_dir / "cka_matrices")


# ── Plot 4: singular value concentration ─────────────────────────────

def plot_sv_concentration(
    metrics: List[dict], out_dir: Path
) -> None:
    stages = sorted({r["stage"] for r in metrics if r["stage"] >= 0})
    if not stages:
        print("[plot_manifold] No stage data for SV concentration, skipping.")
        return

    n_stages = len(stages)
    fig, axes = plt.subplots(1, n_stages, figsize=(3.5 * n_stages, 3.0), sharey=True)
    if n_stages == 1:
        axes = [axes]
    fig.suptitle("Singular Value Concentration (Top-5 Ratio)", fontsize=11)

    for ax_idx, stage in enumerate(stages):
        ax = axes[ax_idx]
        stage_rows = [r for r in metrics if r["stage"] == stage]

        # average across blocks within same stage for each (round, tier)
        agg: Dict[Tuple[int, str], List[float]] = defaultdict(list)
        for r in stage_rows:
            agg[(r["round"], r["tier"])].append(r["sv_top5_ratio"])

        for tier in TIERS:
            points = sorted(
                ((rnd, np.mean(vals)) for (rnd, t), vals in agg.items() if t == tier),
                key=lambda p: p[0],
            )
            if not points:
                continue
            xs, ys = zip(*points)
            ax.plot(xs, ys, "-o", color=TIER_COLORS[tier], markersize=2.5,
                    linewidth=1.2, label=tier, alpha=0.85)

        ax.set_title(f"Stage {stage}", fontsize=10)
        ax.set_xlabel("Round", fontsize=9)
        if ax_idx == 0:
            ax.set_ylabel("SV Top-5 Ratio", fontsize=9)
        ax.legend(fontsize=7, loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, out_dir / "sv_concentration")


# ── save helper ──────────────────────────────────────────────────────

def _save(fig: plt.Figure, stem: Path) -> None:
    """Save figure as both PDF and PNG."""
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight", dpi=150)
    fig.savefig(str(stem) + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  saved {stem.name}.pdf / .png")


# ── CLI ──────────────────────────────────────────────────────────────

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot manifold analysis results from ManifoldAnalyzer CSVs."
    )
    p.add_argument("--metrics-csv", type=Path, required=True, help="manifold_metrics.csv")
    p.add_argument("--cka-csv", type=Path, default=None, help="manifold_cka.csv (optional)")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for plots")
    p.add_argument("--rounds", type=str, default=None, help="Snapshot rounds (e.g. 50,200,500,1000)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_rounds: Optional[List[int]] = None
    if args.rounds:
        snapshot_rounds = [int(x.strip()) for x in args.rounds.split(",")]

    # Load metrics CSV
    if not args.metrics_csv.is_file():
        print(f"Error: metrics CSV not found: {args.metrics_csv}", file=sys.stderr)
        sys.exit(1)
    metrics = _load_csv(args.metrics_csv)
    print(f"Loaded {len(metrics)} metric rows from {args.metrics_csv}")

    # Plot 1 & 2 & 4 from metrics
    print("Plotting intrinsic dimensionality time series...")
    plot_intrinsic_dim(metrics, args.output_dir)

    print("Plotting effective rank heatmaps...")
    plot_effective_rank_heatmap(metrics, args.output_dir, snapshot_rounds)

    print("Plotting SV concentration...")
    plot_sv_concentration(metrics, args.output_dir)

    # Plot 3 from CKA CSV
    if args.cka_csv and args.cka_csv.is_file():
        cka_rows = _load_csv(args.cka_csv)
        print(f"Loaded {len(cka_rows)} CKA rows from {args.cka_csv}")
        print("Plotting CKA matrices...")
        plot_cka_matrices(cka_rows, args.output_dir, snapshot_rounds)
    elif args.cka_csv:
        print(f"Warning: CKA CSV not found: {args.cka_csv}, skipping CKA plot.")
    else:
        print("No --cka-csv provided, skipping CKA plot.")

    print(f"All plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()
