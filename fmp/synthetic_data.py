"""Synthetic math dataset for decoder-only transformer experiments.

Task: modular arithmetic — given (a, op, b), predict (a op b) mod P.

Vocabulary (size = P + 3):
  0 .. P-1  : integer operands
  P+0       : operator '+' (addition)
  P+1       : operator '*' (multiplication)
  P+2       : operator '-' (subtraction)

Sequence format: [a_tok, op_tok, b_tok]   (length = 3)
Label: (a op b) mod P                      (integer in [0, P-1])

Default: P = 97 (prime) → vocab_size = 100, num_classes = 97, seq_len = 3.

Usage:
    dataset = SyntheticMathDataset(n_samples=10000, prime=97, seed=42)
    loader  = DataLoader(dataset, batch_size=32, shuffle=True)
    x, y = next(iter(loader))   # x: (B, 3) int64, y: (B,) int64
"""
from __future__ import annotations

import random
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset


PRIME_DEFAULT = 97   # prime modulus (also num_classes)
OPS = ["+", "*", "-"]


class SyntheticMathDataset(Dataset):
    """Modular arithmetic dataset for sequence classification.

    Each sample is a 3-token input (a, op_id, b) and an integer label
    representing the result of the arithmetic operation modulo ``prime``.

    Parameters
    ----------
    n_samples : int
        Total number of (a, op, b) samples to generate (with replacement).
    prime : int
        Prime modulus P.  Operands a, b ∈ [0, P-1]; result ∈ [0, P-1].
        Vocabulary size = P + len(OPS) = P + 3.
    seed : int, optional
        Random seed for reproducibility.
    """

    OP_ADD = 0
    OP_MUL = 1
    OP_SUB = 2

    def __init__(
        self,
        n_samples: int = 10000,
        prime: int = PRIME_DEFAULT,
        seed: Optional[int] = 42,
    ) -> None:
        self.prime    = prime
        self.vocab_size   = prime + 3        # numbers + 3 op tokens
        self.num_classes  = prime
        self.seq_len      = 3               # [a, op_tok, b]

        rng = random.Random(seed)
        a_vals  = [rng.randint(0, prime - 1) for _ in range(n_samples)]
        b_vals  = [rng.randint(0, prime - 1) for _ in range(n_samples)]
        op_ids  = [rng.randint(0, 2)          for _ in range(n_samples)]

        xs, ys = [], []
        for a, b, op in zip(a_vals, b_vals, op_ids):
            op_tok = prime + op   # token IDs: prime, prime+1, prime+2

            if op == self.OP_ADD:
                label = (a + b) % prime
            elif op == self.OP_MUL:
                label = (a * b) % prime
            else:  # OP_SUB
                label = (a - b) % prime

            xs.append([a, op_tok, b])
            ys.append(label)

        self.x = torch.tensor(xs, dtype=torch.long)   # (N, 3)
        self.y = torch.tensor(ys, dtype=torch.long)   # (N,)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def make_math_dataloaders(
    n_train: int = 50000,
    n_val: int = 5000,
    prime: int = PRIME_DEFAULT,
    batch_size: int = 64,
    seed: int = 42,
) -> Tuple:
    """Convenience factory: returns (train_loader, val_loader, meta).

    meta = {"vocab_size": int, "num_classes": int, "seq_len": int}
    """
    from torch.utils.data import DataLoader

    train_ds = SyntheticMathDataset(n_train, prime=prime, seed=seed)
    val_ds   = SyntheticMathDataset(n_val,   prime=prime, seed=seed + 1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0)

    meta = {
        "vocab_size":  train_ds.vocab_size,
        "num_classes": train_ds.num_classes,
        "seq_len":     train_ds.seq_len,
        "prime":       prime,
    }
    return train_loader, val_loader, meta
