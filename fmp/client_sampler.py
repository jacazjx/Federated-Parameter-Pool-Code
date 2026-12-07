from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class ClientSamplerState:
    num_clients: int
    client_last_loss: List[float] = field(default_factory=list)
    client_recent_count: List[int] = field(default_factory=list)
    client_update_norms: List[float] = field(default_factory=list)
    global_update_norm_ema: float = 0.0
    tier_exposure: Dict[str, int] = field(default_factory=dict)
    round_history: List[List[int]] = field(default_factory=list)

    @classmethod
    def create(cls, num_clients: int) -> ClientSamplerState:
        return cls(
            num_clients=num_clients,
            client_last_loss=[1.0] * num_clients,
            client_recent_count=[0] * num_clients,
            client_update_norms=[0.0] * num_clients,
            global_update_norm_ema=0.0,
            tier_exposure={},
            round_history=[],
        )


def compute_client_scores(
    state: ClientSamplerState,
    client_variants: List[str],
    weights: Dict[str, float],
) -> List[float]:
    """Compute per-client utility scores for sampling."""
    n = state.num_clients
    w_r = weights.get("rarity", 0.35)
    w_n = weights.get("novelty", 0.25)
    w_u = weights.get("uncertainty", 0.25)
    w_rec = weights.get("recent", 0.15)

    raw_rarity = [1.0 / (state.tier_exposure.get(client_variants[i], 0) + 1) for i in range(n)]
    raw_novelty = [
        abs(state.client_update_norms[i] - state.global_update_norm_ema)
        / (state.global_update_norm_ema + 1e-8)
        for i in range(n)
    ]
    raw_uncertainty = [state.client_last_loss[i] for i in range(n)]
    raw_recent = [float(state.client_recent_count[i]) for i in range(n)]

    def _norm(vals: List[float]) -> List[float]:
        mx = max(vals) if vals else 1.0
        mx = max(mx, 1e-8)
        return [v / mx for v in vals]

    nr = _norm(raw_rarity)
    nn_ = _norm(raw_novelty)
    nu = _norm(raw_uncertainty)
    nrec = _norm(raw_recent)

    return [
        w_r * nr[i] + w_n * nn_[i] + w_u * nu[i] - w_rec * nrec[i]
        for i in range(n)
    ]


def sample_clients(
    state: ClientSamplerState,
    client_variants: List[str],
    m: int,
    weights: Dict[str, float],
    tau: float = 0.7,
    epsilon: float = 0.1,
    generator: Optional[torch.Generator] = None,
) -> List[int]:
    """Select m clients using uncertainty-aware scoring + epsilon-random exploration."""
    n = state.num_clients
    if m >= n:
        return list(range(n))

    scores = compute_client_scores(state, client_variants, weights)

    n_random = max(1, int(m * epsilon))
    n_scored = m - n_random

    selected: List[int] = []

    if n_scored > 0:
        t = torch.tensor(scores, dtype=torch.float32)
        probs = torch.softmax(t / max(tau, 1e-6), dim=0)
        chosen = torch.multinomial(probs, min(n_scored, n), replacement=False, generator=generator)
        selected.extend(chosen.tolist())

    remaining = [i for i in range(n) if i not in selected]
    if remaining and n_random > 0:
        perm = torch.randperm(len(remaining), generator=generator)
        for j in range(min(n_random, len(remaining))):
            selected.append(remaining[perm[j].item()])

    return sorted(set(selected))[:m]


def update_sampler_state(
    state: ClientSamplerState,
    selected: List[int],
    client_variants: List[str],
    client_losses: Dict[int, float],
    client_update_norms: Dict[int, float],
    ema_alpha: float = 0.3,
    recency_window: int = 20,
) -> None:
    """Update sampler state after a training round."""
    for cid, loss in client_losses.items():
        if 0 <= cid < state.num_clients:
            state.client_last_loss[cid] = loss

    round_norms = []
    for cid, norm in client_update_norms.items():
        if 0 <= cid < state.num_clients:
            old = state.client_update_norms[cid]
            state.client_update_norms[cid] = ema_alpha * norm + (1 - ema_alpha) * old
            round_norms.append(norm)

    if round_norms:
        mean_norm = sum(round_norms) / len(round_norms)
        state.global_update_norm_ema = (
            ema_alpha * mean_norm + (1 - ema_alpha) * state.global_update_norm_ema
        )

    for cid in selected:
        v = client_variants[cid]
        state.tier_exposure[v] = state.tier_exposure.get(v, 0) + 1

    state.round_history.append(list(selected))
    if len(state.round_history) > recency_window:
        state.round_history = state.round_history[-recency_window:]

    state.client_recent_count = [0] * state.num_clients
    for rnd_sel in state.round_history:
        for cid in rnd_sel:
            if 0 <= cid < state.num_clients:
                state.client_recent_count[cid] += 1


def sampler_state_dict(state: ClientSamplerState) -> Dict[str, Any]:
    return {
        "num_clients": state.num_clients,
        "client_last_loss": list(state.client_last_loss),
        "client_recent_count": list(state.client_recent_count),
        "client_update_norms": list(state.client_update_norms),
        "global_update_norm_ema": state.global_update_norm_ema,
        "tier_exposure": dict(state.tier_exposure),
        "round_history": [list(r) for r in state.round_history],
    }


def load_sampler_state(sd: Dict[str, Any]) -> ClientSamplerState:
    return ClientSamplerState(
        num_clients=sd["num_clients"],
        client_last_loss=sd.get("client_last_loss", [1.0] * sd["num_clients"]),
        client_recent_count=sd.get("client_recent_count", [0] * sd["num_clients"]),
        client_update_norms=sd.get("client_update_norms", [0.0] * sd["num_clients"]),
        global_update_norm_ema=sd.get("global_update_norm_ema", 0.0),
        tier_exposure=sd.get("tier_exposure", {}),
        round_history=sd.get("round_history", []),
    )
