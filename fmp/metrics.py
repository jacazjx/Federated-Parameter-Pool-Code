from __future__ import annotations

import math
from typing import Iterable, List

import numpy as np


def class_histogram(targets: np.ndarray, indices: List[int], num_classes: int) -> np.ndarray:
    y = targets[np.array(indices, dtype=int)]
    hist = np.bincount(y, minlength=num_classes)
    return hist.astype(int)


def entropy_from_counts(counts: np.ndarray, *, eps: float = 1e-12) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts.astype(float) / total
    p = np.clip(p, eps, 1.0)
    return float(-(p * np.log(p)).sum())
