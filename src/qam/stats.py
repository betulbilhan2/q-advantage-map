"""Istatistik yardimcilari (4. gun: pilot; 7-8. gun: TOST, esli bootstrap).

Karar kaydi Bolum 4.7.
"""

from __future__ import annotations

import math

import numpy as np

Z_95 = 1.6448536269514722   # tek yonlu alfa = 0.05
Z_80 = 1.2815515655446004   # z_{0.90}: TOST'ta %80 guc icin (iki tek yonlu test)


def f1_macro_counts(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Vektorize ikili F1-Macro (son eksen ornekler). y, pred: 0/1 dizileri."""
    tp = ((pred == 1) & (y == 1)).sum(-1)
    fp = ((pred == 1) & (y == 0)).sum(-1)
    fn = ((pred == 0) & (y == 1)).sum(-1)
    tn = ((pred == 0) & (y == 0)).sum(-1)
    f1_1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_0 = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return (f1_0 + f1_1) / 2


def bootstrap_se(y: np.ndarray, pred: np.ndarray, iters: int, seed: int) -> float:
    """Tek bir modelin F1-Macro'sunun ornek yeniden ornekleme standart hatasi."""
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(iters, len(y)))
    return float(f1_macro_counts(y[idx], pred[idx]).std(ddof=1))


def seeds_needed_tost(sd: float, eps: float) -> int | None:
    """TOST icin tohum sayisi: gercek fark 0, alfa = 0.05, guc %80.
    n = (z_.95 + z_.90)^2 * sd^2 / eps^2 (normal yaklasim)."""
    if not (isinstance(sd, (int, float)) and math.isfinite(sd)) or sd <= 0:
        return None
    return int(math.ceil((Z_95 + Z_80) ** 2 * sd ** 2 / eps ** 2))
