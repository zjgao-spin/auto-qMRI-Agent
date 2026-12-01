"""qMRLab ``mtv`` — Macromolecular Tissue Volume (Mezer et al., Nat Med 2013).

Includes k-means segmentation and iterative WM-based receive-profile correction
(qMRLab ``mtv_mrQ_Seg_kmeans_simple``, ``mtv_correct_receive_profile_v2``).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter


def _segment_kmeans_simple(r1: np.ndarray, mask: np.ndarray, csf_r1: float) -> tuple[np.ndarray, np.ndarray]:
    """2-D adaptation of ``mtv_mrQ_Seg_kmeans_simple``."""
    valid = mask & np.isfinite(r1) & (r1 > csf_r1)
    seg = np.zeros_like(r1, dtype=np.int8)
    if np.sum(valid) < 10:
        return mask & (r1 <= csf_r1), seg
    vals = r1[valid].reshape(-1, 1)
    try:
        from scipy.cluster.vq import kmeans2

        _, labels = kmeans2(vals, 3, minit="points")
    except Exception:
        q = np.quantile(vals, [0.25, 0.5, 0.75])
        labels = np.digitize(vals.ravel(), q)
        labels = np.clip(labels, 0, 2)
    centroids = [np.mean(vals[labels == k]) if np.any(labels == k) else 0 for k in range(3)]
    order = np.argsort(centroids)
    seg_vals = np.zeros_like(labels)
    seg_vals[labels == order[0]] = 4
    seg_vals[labels == order[1]] = 1
    seg_vals[labels == order[2]] = 3
    seg[valid] = seg_vals
    csf = mask & ((r1 <= csf_r1) | (seg == 4))
    seg[csf] = 4
    return csf, seg


def _receive_profile_smooth(m0: np.ndarray, t1: np.ndarray, wm: np.ndarray, smooth: float) -> np.ndarray:
    """Iterative smooth gain (2-D analogue of ``mtv_correct_receive_profile_v2``)."""
    r1 = np.divide(1.0, t1, where=t1 > 0, out=np.zeros_like(t1, dtype=np.float64))
    a, b = 0.916, 0.436
    gain = np.ones_like(m0, dtype=np.float64)
    for _ in range(3):
        pd_wm = 1.0 / (a + b * np.maximum(r1, 1e-3))
        rp = np.zeros_like(m0, dtype=np.float64)
        ok = wm & (m0 > 0) & (pd_wm > 0)
        rp[ok] = m0[ok] / (pd_wm[ok] * gain[ok])
        if not np.any(ok):
            return np.ones_like(m0, dtype=np.float32)
        fill = float(np.median(rp[ok]))
        rp[~ok] = fill
        gain = gaussian_filter(rp, sigma=max(smooth / 50.0, 0.8))
        gain = np.maximum(gain, 1e-3)
        if np.any(ok):
            basis = np.column_stack([np.ones(np.sum(ok)), r1[ok]])
            pd_i = m0[ok] / gain[ok]
            coef = np.linalg.lstsq(basis, 1.0 / np.maximum(pd_i, 1e-6), rcond=None)[0]
            a, b = float(coef[0]), float(coef[1])
    return gain.astype(np.float32)


def fit_mtv(
    t1: np.ndarray,
    m0: np.ndarray,
    mask: np.ndarray,
    voxel_size_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    spline_smoothness: float = 30.0,
    csf_t1_threshold: float = 1.0 / 0.35,
) -> dict:
    """Full demo ``mtv`` path with erosion, k-means seg, coil gain, CSF PD=1, MTV."""
    brain = mask > 0
    eroded = brain.copy()
    for _ in range(5):
        eroded = ndimage.binary_erosion(eroded)
    r1 = np.divide(1.0, t1, where=t1 > 0, out=np.zeros_like(t1, dtype=np.float64))
    csf_r1 = 1.0 / csf_t1_threshold
    csf, seg = _segment_kmeans_simple(r1, eroded, csf_r1)
    wm = seg == 3

    coil_gain = _receive_profile_smooth(m0, t1, wm, spline_smoothness)
    pd_rel = m0.astype(np.float64) / coil_gain

    wm_mean = float(np.mean(pd_rel[wm & (pd_rel > 0)])) if np.any(wm) else 1.0
    csf1 = csf & (pd_rel > wm_mean) & (pd_rel < 2 * wm_mean)
    if np.any(csf1):
        hist, edges = np.histogram(pd_rel[csf1], bins=50)
        peak = edges[int(np.argmax(hist))]
        cal = float(peak)
    else:
        cal = float(np.median(pd_rel[csf])) if np.any(csf) else 1.0
    pd_cal = pd_rel / max(cal, 1e-12)
    mtv = 1.0 - pd_cal
    mtv[~brain] = 0
    return {
        "MTV": mtv.astype(np.float32),
        "PD_cal": pd_cal.astype(np.float32),
        "CoilGain": coil_gain,
        "CSF": csf.astype(np.uint8),
        "seg": seg,
    }


def fit_mtv_simple(
    t1: np.ndarray,
    m0: np.ndarray,
    mask: np.ndarray,
    csf_t1_threshold: float = 1.0 / 0.35,
) -> dict:
    """Backward-compatible fast path (routes to ``fit_mtv``)."""
    return fit_mtv(t1, m0, mask, csf_t1_threshold=csf_t1_threshold)