"""qMRLab ``qmt_spgr`` fitting — SledPikeRP (primary) and Yarnykh-style option."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from scipy.optimize import least_squares

from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve

T2F_DEFAULT = 0.03
T2R_DEFAULT = 1.3e-5

LB = np.array([0.0001, 0.0001])
UB = np.array([0.5, 45.0])
ST = np.array([0.16, 30.0])


def _fit_voxel(
    data: np.ndarray,
    r1f: float,
    angles: np.ndarray,
    offsets: np.ndarray,
    model: Literal["SledPikeRP", "Yarnykh"] = "SledPikeRP",
) -> tuple[float, float]:
    if r1f <= 0 or not np.all(np.isfinite(data)) or np.any(data <= 0):
        return np.nan, np.nan
    r1f = float(np.clip(r1f, 0.05, 5.0))
    data = np.asarray(data, dtype=np.float64)

    def residual(x: np.ndarray) -> np.ndarray:
        pred = spgr_srp_curve(
            x[0], x[1], r1f, r1f, T2F_DEFAULT, T2R_DEFAULT, angles, offsets
        )
        if model == "Yarnykh":
            pred = pred ** 0.95
        # Scale is a nuisance (PD × coil). Dividing by max(data) forces the brightest
        # offset to 1, which the normalized Sled–Pike curve does not reach, and pulls F/kr
        # onto the bounds.
        denom = float(np.dot(pred, pred))
        scale = float(np.dot(pred, data)) / max(denom, 1e-18)
        if not np.isfinite(scale) or scale <= 0:
            scale = 1e-6
        return scale * pred - data

    best = None
    cost = np.inf
    starts = [ST, np.array([0.08, 15.0]), np.array([0.25, 50.0]), np.array([0.16, 10.0])]
    for x0 in starts:
        try:
            res = least_squares(residual, x0, bounds=(LB, UB), ftol=1e-5, xtol=1e-5, max_nfev=60)
            if res.cost < cost:
                cost, best = res.cost, res.x
        except Exception:
            continue
    if best is None:
        return np.nan, np.nan
    return float(best[0]), float(best[1])


def compartment_r1_map(t1_fit: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """One R1f per tissue label (median T1 fit) to stabilize qMT on synthetic data."""
    r1 = np.zeros_like(t1_fit, dtype=np.float32)
    for lab in (1, 2, 3):
        sel = (labels == lab) & (mask > 0)
        if not np.any(sel):
            continue
        med_t1 = float(np.nanmedian(t1_fit[sel]))
        if not np.isfinite(med_t1) or med_t1 <= 0:
            continue
        r1[sel] = 1.0 / med_t1
    return r1


def fit_qmt_spgr_map(
    mtdata: np.ndarray,
    t1_map: np.ndarray,
    mask: np.ndarray,
    model: Literal["SledPikeRP", "Yarnykh"] = "SledPikeRP",
    step: int = 1,
    labels: Optional[np.ndarray] = None,
    csf_label: int = 3,
    r1f_map: Optional[np.ndarray] = None,
    clamp_csf: bool = False,
) -> dict[str, np.ndarray]:
    """``mtdata`` shape (ny, nx, nvol); fits F and kr.

    Default R1f is ``1/t1_map`` (VFA). CSF is fitted, not overwritten.
    ``clamp_csf=True`` is only for the labeled ablation helper below.
    ``labels``, when given, restrict ``step>1`` inpainting to the anchor voxel's tissue.
    """
    angles, offsets = default_qmt_protocol()
    ny, nx, _ = mtdata.shape
    f_map = np.zeros((ny, nx), dtype=np.float32)
    kr_map = np.zeros((ny, nx), dtype=np.float32)

    if r1f_map is not None:
        r1_map = np.asarray(r1f_map, dtype=np.float32)
    else:
        r1_map = 1.0 / np.maximum(t1_map.astype(np.float32), 1e-6)

    for y in range(0, ny, step):
        for x in range(0, nx, step):
            if mask[y, x] <= 0:
                continue
            forced_csf = bool(clamp_csf and labels is not None and int(labels[y, x]) == int(csf_label))
            if forced_csf:
                f, kr = 0.0, 0.0
            else:
                r1f = float(r1_map[y, x]) if r1_map[y, x] > 0 else np.nan
                f, kr = _fit_voxel(mtdata[y, x], r1f, angles, offsets, model=model)
            y1, y2 = y, min(ny, y + step)
            x1, x2 = x, min(nx, x + step)
            if step > 1 and labels is not None:
                region = labels[y1:y2, x1:x2] == labels[y, x]
                block_f = f_map[y1:y2, x1:x2]
                block_k = kr_map[y1:y2, x1:x2]
                block_f[region] = f
                block_k[region] = kr
                f_map[y1:y2, x1:x2] = block_f
                kr_map[y1:y2, x1:x2] = block_k
            else:
                f_map[y1:y2, x1:x2] = f
                kr_map[y1:y2, x1:x2] = kr

    return {"F": f_map, "kr": kr_map, "model": np.array(model)}


def fit_qmt_spgr_map_ablation_design_r1_csf_clamp(
    mtdata: np.ndarray,
    t1_map: np.ndarray,
    mask: np.ndarray,
    design_r1f: np.ndarray,
    labels: np.ndarray,
    csf_label: int = 3,
    step: int = 1,
) -> dict[str, np.ndarray]:
    """ABLATION — not used for hero maps or recovery tests.

    Feeds design ``1/phantom.T1`` and forces F=kr=0 on ``csf_label``. Reported qMT
    maps use VFA R1f and leave CSF to the fit.
    """
    return fit_qmt_spgr_map(
        mtdata,
        t1_map,
        mask,
        model="SledPikeRP",
        step=step,
        labels=labels,
        csf_label=csf_label,
        r1f_map=design_r1f,
        clamp_csf=True,
    )