"""MOGA-style row-normalized optimizer for width-aware FL.

Reference: Xu, Li & Lu (2026), "On the Width Scaling of Neural Optimizers
Under Matrix Operator Norms", arXiv:2603.09952.

Row normalization ensures each output-channel gradient update has unit norm,
making the effective step size independent of the input width.  This eliminates
width-dependent optimization geometry that causes update magnitude imbalance
when heterogeneous-width models share the same parameter blocks.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch.optim import Optimizer


class MOGAOptimizer(Optimizer):
    """Row-normalized SGD with optional momentum and weight decay.

    For each parameter tensor (reshaped so dim-0 = output channels):
      1. Compute gradient
      2. Row-normalize: d_r = sign(G_r) * |G_r|^(p-1) / ||G_r||_p^(p-1)
      3. Apply momentum (optional)
      4. Update parameters

    For 1D parameters (BN weight/bias), standard gradient descent is used
    (no row normalization).

    Parameters
    ----------
    params : iterable
        Model parameters.
    lr : float
        Learning rate.
    p : float
        Norm order for row normalization.
        p=2.0: L2 row normalization (d_r = G_r / ||G_r||_2).
        p=inf: Sign normalization (d_r = sign(G_r), like SignSGD).
    momentum : float
        Momentum factor (0 = no momentum).
    weight_decay : float
        Weight decay (L2 regularization).
    eps : float
        Numerical stability for norm computation.
    """

    def __init__(
        self,
        params,
        lr: float = 0.1,
        p: float = 2.0,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (p >= 1.0 or p == float("inf")):
            raise ValueError(f"Invalid p-norm order: {p}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr, p=p, momentum=momentum, weight_decay=weight_decay, eps=eps
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            p = group["p"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad
                if weight_decay != 0:
                    grad = grad.add(param, alpha=weight_decay)

                # Row-normalize: treat dim-0 as "output" (rows)
                # Conv2d [C_out, C_in, k, k]: rows = C_out
                # Linear [out, in]: rows = out
                # 1D params (BN bias/weight): skip normalization
                if grad.dim() >= 2:
                    orig_shape = grad.shape
                    flat = grad.reshape(orig_shape[0], -1)  # [rows, cols]

                    if p == 2.0:
                        # L2 row normalization: d_r = G_r / ||G_r||_2
                        row_norms = flat.norm(dim=1, keepdim=True).clamp(min=eps)
                        flat_normed = flat / row_norms
                    elif math.isinf(p):
                        # Linf row normalization: d_r = sign(G_r)
                        flat_normed = flat.sign()
                    else:
                        # General p-norm row normalization
                        row_norms = flat.norm(p=p, dim=1, keepdim=True).clamp(
                            min=eps
                        )
                        flat_normed = (
                            flat.sign()
                            * flat.abs().pow(p - 1)
                            / row_norms.pow(p - 1)
                        )

                    d = flat_normed.reshape(orig_shape)
                else:
                    # 1D parameters (BN, bias): standard gradient
                    d = grad

                # Momentum
                if momentum != 0:
                    state = self.state[param]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(d)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(d)
                    d = buf

                param.add_(d, alpha=-lr)

        return loss
