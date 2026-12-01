"""qMRLab ``mtv`` hook — simplified Macromolecular Tissue Volume.

Full ``mtv`` uses k-means segmentation and spline B1- correction (Duval et al.).
This demo applies the core relation ``MTV = 1 - PD_cal`` after CSF calibration,
matching the final step in ``mtv.m``.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def fit_mtv_simple(
    t1: np.ndarray,
    m0: np.ndarray,
    mask: np.ndarray,
    csf_t1_threshold: float = 1.0 / 0.35,
) -> dict:
    """Reduced mtv pipeline suitable for the first demo increment."""
    brain = mask > 0
    eroded = brain.copy()
    for _ in range(3):
        eroded = ndimage.binary_erosion(eroded)
    csf = eroded & (t1 >= csf_t1_threshold)
    if not np.any(csf):
        csf = eroded & (t1 > np.percentile(t1[eroded], 85))

    pd = m0.astype(np.float64).copy()
    cal = float(np.median(pd[csf])) if np.any(csf) else 1.0
    pd_cal = pd / max(cal, 1e-12)
    mtv = 1.0 - pd_cal
    mtv[~brain] = 0
    # seg: 3 WM-like (T1<1.1), 1 GM, 4 CSF
    seg = np.zeros_like(mtv, dtype=np.int8)
    seg[brain & (t1 >= csf_t1_threshold)] = 4
    seg[brain & (t1 < 1.1) & (t1 < csf_t1_threshold)] = 3
    seg[brain & (seg == 0)] = 1
    return {"MTV": mtv.astype(np.float32), "PD_cal": pd_cal.astype(np.float32), "CSF": csf, "seg": seg}