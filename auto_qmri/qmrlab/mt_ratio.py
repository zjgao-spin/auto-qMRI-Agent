"""qMRLab ``mt_ratio`` — MTR map."""

from __future__ import annotations

import numpy as np


def fit_mtr(mton: np.ndarray, mtoff: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    mtr = 100.0 * (mtoff - mton) / np.maximum(mtoff, 1e-12)
    mtr = np.nan_to_num(mtr, nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        mtr = mtr * mask
    return mtr.astype(np.float32)