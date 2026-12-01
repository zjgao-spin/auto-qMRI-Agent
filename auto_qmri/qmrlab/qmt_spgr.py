"""qMRLab ``qmt_spgr`` fitting — SledPikeRP (primary) and Yarnykh-style option.

Fits ``F`` and ``kr`` with ``R1f`` constrained from the VFA ``T1`` map,
``R1r = R1f``, and ``T2f`` / ``T2r`` fixed to qMRLab default starting values.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve

T2F_DEFAULT = 0.03
T2R_DEFAULT = 1.3e-5

# qMRLab qmt_spgr bounds for F and kr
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
    data_n = data / max(float(np.max(data)), 1e-12)

    def residual(x: np.ndarray) -> np.ndarray:
        pred = spgr_srp_curve(
            x[0], x[1], r1f, r1f, T2F_DEFAULT, T2R_DEFAULT, angles, offsets
        )
        if model == "Yarnykh":
            pred = pred ** 0.95
        return pred - data_n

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


def fit_qmt_spgr_map(
    mtdata: np.ndarray,
    t1_map: np.ndarray,
    mask: np.ndarray,
    model: Literal["SledPikeRP", "Yarnykh"] = "SledPikeRP",
    step: int = 1,
) -> dict[str, np.ndarray]:
    """``mtdata`` shape (ny, nx, nvol); fits F and kr maps."""
    angles, offsets = default_qmt_protocol()
    ny, nx, _ = mtdata.shape
    f_map = np.zeros((ny, nx), dtype=np.float32)
    kr_map = np.zeros((ny, nx), dtype=np.float32)

    for y in range(0, ny, step):
        for x in range(0, nx, step):
            if mask[y, x] <= 0:
                continue
            r1f = 1.0 / t1_map[y, x] if t1_map[y, x] > 0 else np.nan
            f, kr = _fit_voxel(mtdata[y, x], r1f, angles, offsets, model=model)
            f_map[y, x], kr_map[y, x] = f, kr
            if step > 1:
                y1, y2 = y, min(ny, y + step)
                x1, x2 = x, min(nx, x + step)
                f_map[y1:y2, x1:x2] = f
                kr_map[y1:y2, x1:x2] = kr
    return {"F": f_map, "kr": kr_map, "model": np.array(model)}