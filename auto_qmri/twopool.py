"""Two-pool pulsed-MT spoiled GRE forward model for MPM-style flashes.

MPM PDw/T1w/MTw synthesis uses the Sled & Pike RP steady-state solver in
``auto_qmri.qmrlab.spgr_sledpike`` (same lineage as qMT-SPGR fitting).
Single-pool compartments (F=0) fall back to analytic spoiled GRE.
"""

from __future__ import annotations

import numpy as np

from auto_qmri.phantom import TwoPoolParams
from auto_qmri.qmrlab.spgr_sledpike import calc_mxy, compute_sf_free, compute_wb, expm2x2

# qMRLab mt_sat-style rectangular MT prep (simplified; fixed offset/duration)
# Stronger rectangular prep so semi-quantitative MTR/MTsat stay above noise (Sled–Pike RP MPM approx.).
_MT_ANGLE_DEG = 600.0
_MT_OFFSET_HZ = 2000.0
_T2R_BOUNDS = 1.3e-5
_MT_TAU_S = 10.2e-3


def spgr_steady_mz(t1: float, tr: float, flip_rad: float) -> float:
    e = np.exp(-tr / t1)
    return (1 - e) / (1 - e * np.cos(flip_rad))


def spgr_steady_mz_map(t1: np.ndarray, tr: float, flip_rad: float) -> np.ndarray:
    t1 = np.maximum(np.asarray(t1, dtype=np.float64), 1e-6)
    e = np.exp(-tr / t1)
    return ((1 - e) / (1 - e * np.cos(flip_rad))).astype(np.float32)


def _e_a0_between(mt: TwoPoolParams, tr: float) -> np.ndarray:
    kf = mt.kr * mt.F
    a0 = np.array([[mt.R1f + kf, -mt.kr], [-kf, mt.R1r + mt.kr]], dtype=np.float64)
    gap = max(tr - _MT_TAU_S, 1e-6)
    return expm2x2(-gap * a0)


def sledpike_gre_flash(
    mt: TwoPoolParams,
    pd: float,
    flip_deg: float,
    tr: float,
    mt_prep_on: bool,
) -> float:
    """Readout magnitude after spoilt GRE TR (Helms-style MPM flash approximation)."""
    if mt.F <= 0:
        fa = np.deg2rad(flip_deg)
        return float(pd * np.sin(fa) * spgr_steady_mz(1.0 / max(mt.R1f, 1e-6), tr, fa))

    f, kr = mt.F, mt.kr
    kf = kr * f
    alpha = np.deg2rad(flip_deg)
    e_a0 = _e_a0_between(mt, tr)
    wb = 0.0
    sf = 1.0
    if mt_prep_on:
        w1rp = np.deg2rad(_MT_ANGLE_DEG) / _MT_TAU_S
        wb = float(compute_wb(np.array([w1rp]), np.array([_MT_OFFSET_HZ]), _T2R_BOUNDS)[0])
        sf = compute_sf_free(_MT_ANGLE_DEG, _MT_OFFSET_HZ, mt.T2f, _MT_TAU_S)
    mxy = calc_mxy(f, kf, kr, mt.R1f, mt.R1r, sf, wb, tr, _MT_TAU_S, alpha, e_a0)
    return float(pd * mxy)


def mpm_signals(
    t1: float,
    pd: float,
    mt: TwoPoolParams,
    flip_pd_deg: float,
    tr_pd: float,
    flip_t1_deg: float,
    tr_t1: float,
    flip_mt_deg: float,
    tr_mt: float,
    mt_on: bool,
) -> tuple[float, float, float]:
    """Return (PDw, T1w, MTw) flash magnitudes for one compartment."""
    if mt.F > 0 and abs(mt.R1f * t1 - 1.0) > 0.05:
        mt = TwoPoolParams(F=mt.F, kr=mt.kr, R1f=1.0 / max(t1, 1e-6), R1r=mt.R1r, T2f=mt.T2f)
    pdw = sledpike_gre_flash(mt, pd, flip_pd_deg, tr_pd, mt_prep_on=False)
    t1w = sledpike_gre_flash(mt, pd, flip_t1_deg, tr_t1, mt_prep_on=False)
    mtw = sledpike_gre_flash(mt, pd, flip_mt_deg, tr_mt, mt_prep_on=mt_on)
    return pdw, t1w, mtw