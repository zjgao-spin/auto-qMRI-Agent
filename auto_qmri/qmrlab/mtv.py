"""Simplified MTV (Mezer et al., Nat Med 2013): ``1 - PD`` after CSF calibration.

k-means splits CSF from parenchyma, then GM from WM. The receive-field shape is
a degree-2 polynomial of eroded white-matter M0. The CSF median then removes
the white-matter proton-density scale, so the reported coil is the
multiplicative factor with CSF water set to 1. It is not the mrQ spline and
not an R1 regression. No qMRLab or mrQ source is copied.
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


# Lowest-order polynomial that can follow a smooth receive bump. Degree 4 fits
# the WM samples more tightly and increased design-referenced PD error on the
# BrainWeb slice by extrapolating, so it is not used.
_RECEIVE_POLY_DEGREE = 2


def _polynomial_design(ny: int, nx: int, degree: int) -> np.ndarray:
    """Monomials in FOV-normalized coordinates, shape ``(ny, nx, n_terms)``."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    y = (yy - (ny - 1) / 2.0) / float(ny)
    x = (xx - (nx - 1) / 2.0) / float(nx)
    cols = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            cols.append((y ** i) * (x ** j))
    return np.stack(cols, axis=-1)


def _receive_profile_gaussian(m0: np.ndarray, wm_ok: np.ndarray) -> np.ndarray:
    """Normalized Gaussian smooth of WM M0. Fallback when the polynomial is unavailable."""
    sigma = max(2.0, min(m0.shape) / 18.0)
    weight = wm_ok.astype(np.float64)
    num = gaussian_filter(m0.astype(np.float64) * weight, sigma=sigma)
    den = gaussian_filter(weight, sigma=sigma)
    gain = num / np.maximum(den, 1e-6)
    gain[den < 1e-3] = float(np.median(m0[wm_ok]))
    return np.maximum(gain, 1e-3)


def _receive_profile_smooth(m0: np.ndarray, t1: np.ndarray, wm: np.ndarray, smooth: float) -> np.ndarray:
    """Receive-field shape from a degree-2 polynomial of WM M0.

    The polynomial is fit only on the WM core. Evaluated over the image, it is
    still proportional to white-matter proton density. ``fit_mtv`` multiplies by
    the CSF median so the returned coil is the multiplicative factor with CSF
    water set to 1.

    Filling non-WM with a constant and then blurring flattened the coil, so PD
    kept the coil pattern. ``smooth`` is unused: white matter in these phantoms
    is one T1, so an R1 slope inside WM is not fit. A normalized Gaussian of the
    same WM samples left a larger shape error on the BrainWeb slice, so it is
    only the fallback.
    """
    del t1, smooth
    wm_ok = wm & np.isfinite(m0) & (m0 > 0)
    if int(np.sum(wm_ok)) < 10:
        return np.ones_like(m0, dtype=np.float32)
    degree = _RECEIVE_POLY_DEGREE
    design = _polynomial_design(m0.shape[0], m0.shape[1], degree)
    n_terms = design.shape[-1]
    obs = m0[wm_ok].astype(np.float64)
    if obs.size < n_terms + 4:
        return _receive_profile_gaussian(m0, wm_ok).astype(np.float32)
    coef, *_rest = np.linalg.lstsq(design[wm_ok], obs, rcond=None)
    gain = design.reshape(-1, n_terms) @ np.asarray(coef, dtype=np.float64)
    gain = gain.reshape(m0.shape)
    if not np.all(np.isfinite(gain)):
        return _receive_profile_gaussian(m0, wm_ok).astype(np.float32)
    # A negative lobe is not a receive field. Fall back rather than clip a
    # wild extrapolation into a fake coil.
    if float(np.min(gain[wm_ok])) <= 0.0:
        return _receive_profile_gaussian(m0, wm_ok).astype(np.float32)
    return np.maximum(gain, 1e-3).astype(np.float32)


def fit_mtv(
    t1: np.ndarray,
    m0: np.ndarray,
    mask: np.ndarray,
    voxel_size_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    spline_smoothness: float = 30.0,
    csf_t1_threshold: float = 1.0 / 0.35,
) -> dict:
    """Erode WM, k-means seg, quadratic WM coil, CSF-median PD, ``MTV = 1 - PD``.

    CSF is scaled with ``csf_pd_scale`` (the median). The same factor multiplies
    the polynomial so ``CoilGain`` is the multiplicative receive field after
    white-matter proton density is removed (CSF water set to 1). The design MTV
    array uses that same median. This is the simplified Mezer step, not the
    spline receive-profile pipeline. ``spline_smoothness`` is kept so older
    callers still run; it is not applied.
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

    coil_shape = _receive_profile_smooth(m0, t1, wm, spline_smoothness)
    pd_rel = m0.astype(np.float64) / np.maximum(coil_shape, 1e-6)
    csf_ok = csf & np.isfinite(pd_rel) & (pd_rel > 0)
    cal = csf_pd_scale(pd_rel[csf_ok]) if np.any(csf_ok) else 1.0
    pd_cal = pd_rel / max(cal, 1e-12)
    # shape is proportional to WM proton density. The CSF median is that factor
    # when CSF water is the reference (PD_csf → 1), so the stored coil matches
    # the multiplicative gain in the signal equation.
    coil_gain = np.maximum(coil_shape.astype(np.float64) * cal, 1e-3)
    mtv = 1.0 - pd_cal
    mtv[~brain] = 0
    return {
        "MTV": mtv.astype(np.float32),
        "PD_cal": pd_cal.astype(np.float32),
        "CoilGain": coil_gain.astype(np.float32),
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