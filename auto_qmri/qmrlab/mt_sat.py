"""qMRLab ``mt_sat`` / ``MTSAT_exec.m`` — Helms MPM-style MTsat."""

from __future__ import annotations

import numpy as np


def fit_mtsat(
    mtw: np.ndarray,
    t1w: np.ndarray,
    pdw: np.ndarray,
    mt_params: tuple[float, float],  # FA deg, TR s
    t1_params: tuple[float, float],
    pd_params: tuple[float, float],
    b1_correction_factor: float = 0.4,
    b1map: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    alpha_mt, tr_mt = mt_params
    alpha_t1, tr_t1 = t1_params
    alpha_pd, tr_pd = pd_params

    a_mt = np.deg2rad(alpha_mt)
    a_t1 = np.deg2rad(alpha_t1)
    a_pd = np.deg2rad(alpha_pd)

    mtsat = np.zeros_like(mtw, dtype=np.float32)
    r1 = np.zeros_like(mtw, dtype=np.float32)
    valid = (pdw > 0) & (t1w > 0) & (mtw > 0)
    if mask is not None:
        valid &= mask > 0

    idx = np.where(valid)
    pdv = pdw[idx]
    t1v = t1w[idx]
    mtv = mtw[idx]

    if b1map is not None:
        b1 = b1map[idx]
        r1v = (0.5 * b1**2) * (
            (a_t1 / tr_t1) * t1v - (a_pd / tr_pd) * pdv
        ) / (pdv / a_pd - t1v / a_t1)
        a = (1.0 / b1) * (tr_pd * a_t1 / a_pd - tr_t1 * a_pd / a_t1) * (
            (pdv * t1v) / (tr_pd * a_t1 * t1v - tr_t1 * a_pd * pdv)
        )
        mtv_sat = 100 * (tr_mt * (a_mt * (a / mtv) - 1.0) * r1v - (a_mt**2) / 2)
        mtv_sat *= (1 - b1_correction_factor) / (1 - b1_correction_factor * b1)
    else:
        r1v = 0.5 * (
            (a_t1 / tr_t1) * t1v - (a_pd / tr_pd) * pdv
        ) / (pdv / a_pd - t1v / a_t1)
        a = (tr_pd * a_t1 / a_pd - tr_t1 * a_pd / a_t1) * (
            (pdv * t1v) / (tr_pd * a_t1 * t1v - tr_t1 * a_pd * pdv)
        )
        mtv_sat = 100 * (tr_mt * (a_mt * (a / mtv) - 1.0) * r1v - (a_mt**2) / 2)

    mtsat[idx] = mtv_sat
    r1[idx] = r1v
    mtsat = np.nan_to_num(mtsat)
    r1 = np.nan_to_num(r1)
    return mtsat, r1