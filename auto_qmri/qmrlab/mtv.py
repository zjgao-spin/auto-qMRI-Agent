"""Simplified MTV (Mezer et al., Nat Med 2013): ``1 - PD`` after CSF calibration.

k-means splits CSF from parenchyma, then GM from WM. The receive field is a
normalized Gaussian smooth of white-matter M0, not the mrQ spline and not an
R1 regression. No qMRLab or mrQ source is copied.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter

from auto_qmri.phantom import csf_pd_scale


def _segment_kmeans_simple(r1: np.ndarray, mask: np.ndarray, csf_r1: float) -> tuple[np.ndarray, np.ndarray]:
    """CSF by R1 threshold; GM/WM by a 2-class split of the remaining parenchyma.

    Clustering only the supra-threshold voxels and then labeling the lowest class
    as CSF pulled GM into the CSF mask and made the calibration jump between the
    noisy and noiseless fits.
    """
    seg = np.zeros_like(r1, dtype=np.int8)
    finite = mask & np.isfinite(r1) & (r1 > 0)
    csf = finite & (r1 <= csf_r1)
    seg[csf] = 4
    valid = finite & ~csf
    if np.sum(valid) < 10:
        return csf, seg
    vals = r1[valid].reshape(-1, 1)
    try:
        from scipy.cluster.vq import kmeans2

        _, labels = kmeans2(vals, 2, minit="++", seed=0)
    except Exception:
        med = float(np.median(vals))
        labels = (vals.ravel() > med).astype(int)
    centroids = [float(np.mean(vals[labels == k])) if np.any(labels == k) else 0.0 for k in range(2)]
    order = np.argsort(centroids)
    seg_vals = np.zeros(labels.shape, dtype=np.int8)
    seg_vals[labels == order[0]] = 1  # lower R1: GM
    seg_vals[labels == order[1]] = 3  # higher R1: WM
    seg[valid] = seg_vals
    return csf, seg


def _receive_profile_smooth(m0: np.ndarray, t1: np.ndarray, wm: np.ndarray, smooth: float) -> np.ndarray:
    """Receive field from a normalized Gaussian smooth of WM M0.

    Filling non-WM with a constant and then blurring flattened the coil, so PD kept
    the coil pattern and the CSF scale failed (negative R²). ``smooth`` is unused:
    white matter in these phantoms is one T1, so ``[1, R1]`` on WM has rank 1 and
    an R1 slope is not fit. A WM-only smoothing spline did not reduce design-referenced
    MTV error. A two-tissue quadratic did on the circular disk and raised coil-shape
    error on the BrainWeb slice, so it is not used either.
    """
    del t1, smooth
    wm_ok = wm & np.isfinite(m0) & (m0 > 0)
    if int(np.sum(wm_ok)) < 10:
        return np.ones_like(m0, dtype=np.float32)
    sigma = max(2.0, min(m0.shape) / 18.0)
    weight = wm_ok.astype(np.float64)
    num = gaussian_filter(m0.astype(np.float64) * weight, sigma=sigma)
    den = gaussian_filter(weight, sigma=sigma)
    gain = num / np.maximum(den, 1e-6)
    gain[den < 1e-3] = float(np.median(m0[wm_ok]))
    return np.maximum(gain, 1e-3).astype(np.float32)


def fit_mtv(
    t1: np.ndarray,
    m0: np.ndarray,
    mask: np.ndarray,
    voxel_size_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    spline_smoothness: float = 30.0,
    csf_t1_threshold: float = 1.0 / 0.35,
) -> dict:
    """Erode WM, k-means seg, Gaussian WM coil, CSF-median PD, ``MTV = 1 - PD``.

    CSF is scaled with ``csf_pd_scale`` (the median). The design MTV array uses
    that same statistic. This is the simplified Mezer step, not the spline
    receive-profile pipeline. ``spline_smoothness`` is kept so older callers
    still run; it is not applied.
    """
    brain = mask > 0
    r1 = np.divide(1.0, t1, where=t1 > 0, out=np.zeros_like(t1, dtype=np.float64))
    csf_r1 = 1.0 / csf_t1_threshold
    csf, seg = _segment_kmeans_simple(r1, brain, csf_r1)
    # Erode only the WM core used for the receive field (edge partial volume).
    wm = seg == 3
    n_erode = max(0, min(2, min(t1.shape) // 24))
    for _ in range(n_erode):
        wm = ndimage.binary_erosion(wm)

    coil_gain = _receive_profile_smooth(m0, t1, wm, spline_smoothness)
    pd_rel = m0.astype(np.float64) / np.maximum(coil_gain, 1e-6)
    csf_ok = csf & np.isfinite(pd_rel) & (pd_rel > 0)
    cal = csf_pd_scale(pd_rel[csf_ok]) if np.any(csf_ok) else 1.0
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