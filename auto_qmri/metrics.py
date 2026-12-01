"""Error metrics vs phantom ground truth."""

from __future__ import annotations

import numpy as np


def masked_stats(est: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> dict:
    v = mask > 0
    e = est[v].astype(np.float64)
    r = ref[v].astype(np.float64)
    valid = np.isfinite(e) & np.isfinite(r) & (r != 0)
    e, r = e[valid], r[valid]
    if e.size == 0:
        return {"nmae": np.nan, "bias": np.nan, "r2": np.nan}
    bias = float(np.mean(e - r))
    denom = float(np.mean(np.abs(r)))
    nmae = float(np.mean(np.abs(e - r)) / denom) if denom > 1e-12 else float(np.mean(np.abs(e - r)))
    ss_res = float(np.sum((e - r) ** 2))
    ss_tot = float(np.sum((r - np.mean(r)) ** 2))
    if ss_tot <= 1e-20:
        r2 = 1.0 if ss_res <= 1e-20 else np.nan
    else:
        r2 = 1 - ss_res / ss_tot
    return {"nmae": nmae, "bias": bias, "r2": r2}