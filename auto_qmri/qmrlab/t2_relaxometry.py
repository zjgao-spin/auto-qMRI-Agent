"""Multi-echo spin-echo T2 (log-linear fit)."""

from __future__ import annotations

import numpy as np


def fit_t2_mese(
    echoes: np.ndarray,
    te: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """``echoes`` shape (ny, nx, nTE)."""
    ny, nx, _ = echoes.shape
    t2 = np.zeros((ny, nx), dtype=np.float32)
    if mask is None:
        mask = np.ones((ny, nx), dtype=bool)
    te_v = te.astype(np.float64)
    for y in range(ny):
        for x in range(nx):
            if not mask[y, x]:
                continue
            s = echoes[y, x].astype(np.float64)
            if np.any(s <= 0):
                continue
            ls = np.log(s)
            slope, _ = np.polyfit(te_v, ls, 1)
            if slope >= 0:
                continue
            t2[y, x] = -1.0 / slope
    return t2