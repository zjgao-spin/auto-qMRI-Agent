"""Error metrics vs phantom ground truth."""

from __future__ import annotations

import numpy as np

_CANCELLING_NOISE = frozenset({
    "correlated_multiplicative",
    "shared_scale",
    "cancelling",
})
_SELF_COPY_REFERENCE = frozenset({
    "same_pipeline_noiseless",
    "self_copy",
    "noiseless_self",
})
_NONEMPTY_NOISE = frozenset({"independent", "partially_correlated"})
_DESIGN_REFERENCE = frozenset({"design", "design_twopool", "other_model"})
_DESIGN_MTV = frozenset({"phantom_design", "phantom_mtv"})


def ratio_recovery_is_nontrivial(
    *,
    noise_model: str,
    reference: str,
    nmae: float,
    r2: float,
    nmae_max: float,
    r2_min: float,
) -> bool:
    """MTR/MTsat acceptance that rejects a cancelling-noise self-copy.

    A shared per-voxel scale cancels in the ratios, so nmae≈0 and R²≈1 against a
    noiseless copy of the same pipeline is not evidence the fit recovered anything.
    """
    if noise_model in _CANCELLING_NOISE and reference in _SELF_COPY_REFERENCE:
        return False
    if noise_model not in _NONEMPTY_NOISE or reference not in _DESIGN_REFERENCE:
        return False
    if not np.isfinite(nmae) or not np.isfinite(r2):
        return False
    return float(nmae) <= nmae_max and float(r2) >= r2_min


def mtv_recovery_is_nontrivial(
    *,
    reference: str,
    noise_model: str,
    nmae: float,
    r2: float,
    bias: float,
    nmae_max: float,
    bias_abs_max: float,
) -> bool:
    """MTV acceptance that rejects a noiseless self-copy of the same fit.

    Comparing the fit to a noiseless rerun of itself gives nmae≈0 and R²≈1 even
    when both maps miss the phantom. The reference has to be the phantom design
    MTV (``1 - PD`` after CSF calibration), and the VFA noise has to be an
    independent draw rather than a noiseless copy of the same volumes.
    """
    if reference in _SELF_COPY_REFERENCE or noise_model in _CANCELLING_NOISE:
        return False
    if reference not in _DESIGN_MTV or noise_model not in _NONEMPTY_NOISE:
        return False
    if not np.isfinite(nmae) or not np.isfinite(r2) or not np.isfinite(bias):
        return False
    return float(nmae) <= nmae_max and abs(float(bias)) <= bias_abs_max


def masked_stats_mixed_boundary(
    est: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Absolute residual summary on mixed voxels (not an official recovery nmae)."""
    v = mask > 0
    e = est[v].astype(np.float64)
    r = ref[v].astype(np.float64)
    valid = np.isfinite(e) & np.isfinite(r)
    e, r = e[valid], r[valid]
    if e.size == 0:
        return {"n_voxels": 0, "median_abs_residual": np.nan, "p95_abs_residual": np.nan}
    resid = np.abs(e - r)
    return {
        "n_voxels": int(e.size),
        "median_abs_residual": float(np.median(resid)),
        "p95_abs_residual": float(np.percentile(resid, 95)),
    }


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