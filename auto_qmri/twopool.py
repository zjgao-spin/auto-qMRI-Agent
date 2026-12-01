"""Two-pool forward model for MT-weighted spoiled GRE (qMRLab / Sled & Pike lineage).

Reimplemented from published pulsed-MT steady-state concepts used in qMRLab
``qmt_spgr``; no GPL source is copied into this repository.
"""

from __future__ import annotations

import numpy as np

from auto_qmri.phantom import TwoPoolParams


def spgr_steady_mz(t1: float, tr: float, flip_rad: float) -> float:
    e = np.exp(-tr / t1)
    return (1 - e) / (1 - e * np.cos(flip_rad))


def apparent_signal_reduction(mt: TwoPoolParams) -> float:
    """Free-pool signal scale under MT prep (phenomenological; F=0 -> 1)."""
    if mt.F <= 0:
        return 1.0
    pool_ratio = mt.F / (1.0 + mt.F)
    sat = 1.0 - np.clip(0.85 * pool_ratio, 0.0, 0.45)
    return float(sat)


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

    def flash(fa_deg: float, tr: float, scale: float = 1.0) -> float:
        fa = np.deg2rad(fa_deg)
        m0 = pd * scale * spgr_steady_mz(t1, tr, fa)
        return float(m0 * np.sin(fa))

    pdw = flash(flip_pd_deg, tr_pd)
    t1w = flash(flip_t1_deg, tr_t1)
    scale = apparent_signal_reduction(mt) if mt_on else 1.0
    mtw = flash(flip_mt_deg, tr_mt, scale=scale)
    return pdw, t1w, mtw