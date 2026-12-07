"""Neural manifold analysis for FMP.

Measures intrinsic dimensionality, effective rank, singular value spectra,
and cross-tier representational similarity (CKA) to understand how parameter
sharing affects manifold geometry across heterogeneous tiers.

Usage:
    analyzer = ManifoldAnalyzer(block_names, probe_loader, device)
    metrics = analyzer.analyze_tier(model, "large")
    cka = analyzer.compute_cross_tier_cka({"tiny": m1, "large": m2})
    analyzer.write_metrics_csv("metrics.csv", round_idx, all_metrics)
    analyzer.write_cka_csv("cka.csv", round_idx, cka)
"""

from __future__ import annotations

import csv
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ─────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────

@dataclass
class ManifoldMetrics:
    """Per-block manifold geometry metrics for a single tier."""
    block_name: str
    tier_name: str
    intrinsic_dim: float      # participation ratio
    eff_rank: float            # effective rank
    sv_spectrum: List[float]   # top-k normalized singular values


# ─────────────────────────────────────────────────────────────────────
# SVD helper (single computation + OOM guard)
# ─────────────────────────────────────────────────────────────────────

def _compute_svdvals(activations: torch.Tensor) -> Optional[torch.Tensor]:
    """Center activations and compute singular values with OOM protection.

    Returns None if SVD fails (e.g., OOM or degenerate input).
    """
    A = activations.float()
    A = A - A.mean(dim=0, keepdim=True)
    try:
        return torch.linalg.svdvals(A)
    except RuntimeError:
        return None


# ─────────────────────────────────────────────────────────────────────
# _from_sv variants (operate on precomputed singular values)
# ─────────────────────────────────────────────────────────────────────

def participation_ratio_from_sv(sv: torch.Tensor) -> float:
    """Participation ratio from precomputed singular values.

    PR = (sum(lambda_i))^2 / sum(lambda_i^2) where lambda_i = sigma_i^2.
    Returns NaN for degenerate (all-zero) layers.
    """
    lambdas = sv ** 2
    sum_l = lambdas.sum().item()
    sum_l2 = (lambdas ** 2).sum().item()
    if sum_l2 < 1e-12:
        return float("nan")
    return (sum_l ** 2) / sum_l2


def effective_rank_from_sv(sv: torch.Tensor) -> float:
    """Effective rank from precomputed singular values.

    ER = exp(-sum(p_i * log(p_i))) where p_i = sigma_i / sum(sigma_j).
    Returns NaN when all singular values are near-zero.
    """
    sv = sv[sv > 1e-10]
    if len(sv) == 0:
        return float("nan")
    p = sv / sv.sum()
    entropy = -(p * torch.log(p)).sum().item()
    return math.exp(entropy)


def singular_value_spectrum_from_sv(sv: torch.Tensor, top_k: int = 20) -> List[float]:
    """Normalized top-k singular values from precomputed sv (sigma_i / sigma_1).

    Returns empty list if sv is empty.
    """
    if len(sv) == 0:
        return []
    k = min(top_k, len(sv))
    sv_top = sv[:k]
    if sv_top[0].item() < 1e-10:
        return [0.0] * k
    return (sv_top / sv_top[0]).tolist()


# ─────────────────────────────────────────────────────────────────────
# Public convenience wrappers (original API preserved)
# ─────────────────────────────────────────────────────────────────────

def participation_ratio(activations: torch.Tensor) -> float:
    """Intrinsic dimensionality via participation ratio.

    PR = (sum(lambda_i))^2 / sum(lambda_i^2) where lambda_i are squared
    singular values of the centered activation matrix.
    Returns float in [1, min(N, D)], or NaN for degenerate layers.
    """
    sv = _compute_svdvals(activations)
    if sv is None:
        return float("nan")
    return participation_ratio_from_sv(sv)


def effective_rank(activations: torch.Tensor) -> float:
    """Effective rank via entropy of normalized singular values.

    ER = exp(-sum(p_i * log(p_i))) where p_i = sigma_i / sum(sigma_j).
    Returns float in [1, min(N, D)], or NaN for degenerate layers.
    """
    sv = _compute_svdvals(activations)
    if sv is None:
        return float("nan")
    return effective_rank_from_sv(sv)


def singular_value_spectrum(activations: torch.Tensor, top_k: int = 20) -> List[float]:
    """Return normalized top-k singular values (sigma_i / sigma_1)."""
    sv = _compute_svdvals(activations)
    if sv is None:
        return []
    return singular_value_spectrum_from_sv(sv, top_k)


def linear_cka(A1: torch.Tensor, A2: torch.Tensor) -> float:
    """Linear CKA between two activation matrices (same N samples).

    CKA = ||A2^T A1||_F^2 / (||A1^T A1||_F * ||A2^T A2||_F).
    Both inputs are centered before computing. Returns float in [0, 1].
    """
    X = A1.float()
    Y = A2.float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    cross = Y.T @ X
    numerator = (cross ** 2).sum().item()
    XX = X.T @ X
    YY = Y.T @ Y
    denom = math.sqrt((XX ** 2).sum().item() * (YY ** 2).sum().item())
    if denom < 1e-12:
        return 0.0
    return numerator / denom


# ─────────────────────────────────────────────────────────────────────
# ManifoldProbe — forward hook based activation collector
# ─────────────────────────────────────────────────────────────────────

class ManifoldProbe:
    """Collects per-block activations using PyTorch forward hooks.

    Conv outputs are spatially average-pooled to (N, C).
    """

    def __init__(self) -> None:
        self._hooks: list = []
        self._activations: Dict[str, List[torch.Tensor]] = {}

    def register_hooks(self, model: nn.Module, block_names: List[str]) -> None:
        """Attach forward hooks to named modules.

        block_names: e.g. ["layer1.0", "layer1.1", "layer2.0", ...].
        Resolved via model.get_submodule(name).
        """
        self.remove_hooks()
        self._activations.clear()
        for name in block_names:
            try:
                module = model.get_submodule(name)
            except AttributeError:
                warnings.warn(
                    f"Block name '{name}' not found in model, skipping hook registration.",
                    stacklevel=2,
                )
                continue
            self._activations[name] = []
            self._hooks.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        """Create a closure that captures the block name."""
        def hook_fn(_module, _input, output):
            act = output.detach()
            if act.dim() == 4:
                act = act.mean(dim=[2, 3])  # spatial avg pool
            if act.dim() > 2:
                act = act.flatten(start_dim=1)
            self._activations[name].append(act.cpu())
        return hook_fn

    @torch.no_grad()
    def collect(
        self, model: nn.Module, dataloader: DataLoader,
        device: Union[str, torch.device], max_samples: int = 500,
    ) -> Dict[str, torch.Tensor]:
        """Run forward pass, return {block_name: Tensor(N, D)} of flattened activations."""
        model.eval()
        collected = 0
        for batch in dataloader:
            if collected >= max_samples:
                break
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            x = x[:max_samples - collected].to(device)
            model(x)
            collected += x.shape[0]

        result: Dict[str, torch.Tensor] = {}
        for name, acts in self._activations.items():
            if acts:
                result[name] = torch.cat(acts, dim=0)
        for name in self._activations:
            self._activations[name] = []
        return result

    def remove_hooks(self) -> None:
        """Remove all hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _stage_from_block_name(block_name: str) -> int:
    """Extract stage index from block name like 'layer2.0'. Returns -1 if unrecognized."""
    if block_name.startswith("layer"):
        try:
            return int(block_name.split(".")[0].replace("layer", "")) - 1
        except (ValueError, IndexError):
            pass
    return -1


# ─────────────────────────────────────────────────────────────────────
# ManifoldAnalyzer — orchestrates probe + metrics + CSV output
# ─────────────────────────────────────────────────────────────────────

class ManifoldAnalyzer:
    """Orchestrates manifold geometry analysis across tiers.

    Probes activations, computes dimensionality metrics, and measures
    cross-tier similarity via linear CKA.
    """

    def __init__(
        self, block_names: List[str], probe_loader: DataLoader,
        device: Union[str, torch.device], max_samples: int = 500,
        sv_top_k: int = 20,
    ) -> None:
        self.block_names = block_names
        self.probe_loader = probe_loader
        self.device = device
        self.max_samples = max_samples
        self.sv_top_k = sv_top_k

    def analyze_tier(self, model: nn.Module, tier_name: str) -> List[ManifoldMetrics]:
        """Compute manifold metrics for all blocks in a single tier model."""
        probe = ManifoldProbe()
        probe.register_hooks(model, self.block_names)
        try:
            activations = probe.collect(
                model, self.probe_loader, self.device, self.max_samples
            )
        finally:
            probe.remove_hooks()

        results: List[ManifoldMetrics] = []
        for name in self.block_names:
            if name not in activations:
                continue
            act = activations[name]
            if act.shape[0] < 2:
                continue

            # Single SVD per block, reuse for all metrics
            sv = _compute_svdvals(act)
            if sv is None:
                continue

            pr = participation_ratio_from_sv(sv)
            er = effective_rank_from_sv(sv)
            spectrum = singular_value_spectrum_from_sv(sv, self.sv_top_k)

            # Skip blocks where metrics are NaN (degenerate/dead layers)
            if math.isnan(pr) or math.isnan(er):
                continue

            results.append(ManifoldMetrics(
                block_name=name, tier_name=tier_name,
                intrinsic_dim=pr,
                eff_rank=er,
                sv_spectrum=spectrum,
            ))
        return results

    def compute_cross_tier_cka(
        self, models_by_tier: Dict[str, nn.Module],
    ) -> Dict[str, Dict[Tuple[str, str], float]]:
        """For each block, compute CKA between all tier pairs.

        Returns {block_name: {(tier1, tier2): cka_score}}.
        Only computes for blocks that exist in both tiers.
        """
        tier_activations: Dict[str, Dict[str, torch.Tensor]] = {}
        for tier_name, model in models_by_tier.items():
            probe = ManifoldProbe()
            probe.register_hooks(model, self.block_names)
            try:
                tier_activations[tier_name] = probe.collect(
                    model, self.probe_loader, self.device, self.max_samples
                )
            finally:
                probe.remove_hooks()

        tier_names = sorted(models_by_tier.keys())
        cka_results: Dict[str, Dict[Tuple[str, str], float]] = {}
        for block_name in self.block_names:
            block_cka: Dict[Tuple[str, str], float] = {}
            for i in range(len(tier_names)):
                for j in range(i + 1, len(tier_names)):
                    t1, t2 = tier_names[i], tier_names[j]
                    a1 = tier_activations.get(t1, {}).get(block_name)
                    a2 = tier_activations.get(t2, {}).get(block_name)
                    if a1 is None or a2 is None:
                        continue
                    n = min(a1.shape[0], a2.shape[0])
                    if n < 2:
                        continue
                    block_cka[(t1, t2)] = linear_cka(a1[:n], a2[:n])
            if block_cka:
                cka_results[block_name] = block_cka
        return cka_results

    def write_metrics_csv(
        self, csv_path: Union[str, Path], round_idx: int,
        all_metrics: Dict[str, List[ManifoldMetrics]],
    ) -> None:
        """Append per-tier metrics to CSV.

        Columns: round, tier, block_name, stage, intrinsic_dim,
        effective_rank, sv_top1_ratio, sv_top5_ratio
        """
        csv_path = Path(csv_path)
        with open(csv_path, "a", newline="") as f:
            write_header = f.tell() == 0
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "round", "tier", "block_name", "stage",
                    "intrinsic_dim", "effective_rank",
                    "sv_top1_ratio", "sv_top5_ratio",
                ])
            for tier_name in sorted(all_metrics.keys()):
                for m in all_metrics[tier_name]:
                    stage = _stage_from_block_name(m.block_name)
                    sv1 = m.sv_spectrum[0] if m.sv_spectrum else 0.0
                    sv5 = (
                        sum(m.sv_spectrum[:5]) / min(5, len(m.sv_spectrum))
                        if m.sv_spectrum else 0.0
                    )
                    writer.writerow([
                        round_idx, m.tier_name, m.block_name, stage,
                        f"{m.intrinsic_dim:.4f}", f"{m.eff_rank:.4f}",
                        f"{sv1:.6f}", f"{sv5:.6f}",
                    ])

    def write_cka_csv(
        self, csv_path: Union[str, Path], round_idx: int,
        cka_results: Dict[str, Dict[Tuple[str, str], float]],
    ) -> None:
        """Append CKA results to CSV.

        Columns: round, block_name, stage, tier1, tier2, cka_score
        """
        csv_path = Path(csv_path)
        with open(csv_path, "a", newline="") as f:
            write_header = f.tell() == 0
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "round", "block_name", "stage",
                    "tier1", "tier2", "cka_score",
                ])
            for block_name in sorted(cka_results.keys()):
                stage = _stage_from_block_name(block_name)
                for (t1, t2), score in sorted(cka_results[block_name].items()):
                    writer.writerow([
                        round_idx, block_name, stage, t1, t2,
                        f"{score:.6f}",
                    ])
