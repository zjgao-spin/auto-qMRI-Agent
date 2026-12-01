"""Sled & Pike qMT-SPGR forward models (qMRLab ``qmt_spgr`` / ``SPGR_Srp_fun``).

Python reimplementation following Sled & Pike, MRM 46:923-931 (2001) and the
equations in qMRLab (MIT; cite Karakuzu et al., JOSS 2020).
"""

from __future__ import annotations

import numpy as np
def expm2x2(m: np.ndarray) -> np.ndarray:
    """Closed-form 2x2 matrix exponential (qMRLab ``expm2x2.m``)."""
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    s = 0.5 * (a + d)
    disc = s * s - (a * d - b * c)
    if disc > 1e-14:
        q = np.sqrt(disc)
        c0, c1 = np.cosh(q), np.sinh(q) / q
    elif disc < -1e-14:
        q = np.sqrt(-disc)
        c0, c1 = np.cos(q), np.sin(q) / q
    else:
        c0, c1 = 1.0, 1.0
    es = np.exp(s)
    return np.array(
        [[es * (c0 + c1 * (a - s)), es * (c1 * b)], [es * (c1 * c), es * (c0 + c1 * (d - s))]]
    )


def compute_g_gaussian(offset_hz: np.ndarray, t2r: float) -> np.ndarray:
    """Gaussian bound-pool absorption lineshape, in seconds.

    Henkelman / Graham convention: ``g(Δ) = T2r/√(2π) exp(-½ (2π Δ T2r)²)``
    with ``Δ`` in Hz. This replaces a previous lineshape whose values were ~1e-9 s
    and produced only ~1% MTR. Not a copy of qMRLab source.
    """
    offset_hz = np.asarray(offset_hz, dtype=np.float64)
    t2r = max(float(t2r), 1e-8)
    x = 2.0 * np.pi * offset_hz * t2r
    return (t2r / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * x * x)


def compute_wb(w1: np.ndarray, offsets: np.ndarray, t2r: float) -> np.ndarray:
    """Bound-pool saturation rate ``π ω₁² g(Δ)`` (rad/s, Hz)."""
    g = compute_g_gaussian(offsets, t2r)
    return g * np.pi * np.asarray(w1, dtype=np.float64) ** 2


def compute_sf_free(angle_deg: float, offset_hz: float, t2f: float, trf: float = 0.0102) -> float:
    """Free-pool saturation factor ``Sf`` (rectangular MT pulse approximation)."""
    w1 = np.deg2rad(angle_deg) / trf
    return float(1.0 - 0.5 * (w1 * trf) ** 2 * t2f / (1.0 + (offset_hz * t2f) ** 2))


def calc_mxy(
    f: float,
    kf: float,
    kr: float,
    r1f: float,
    r1r: float,
    sf: float,
    wb: float,
    tr: float,
    tau: float,
    alpha: float,
    e_a0: np.ndarray,
) -> float:
    m0f, m0r = 1.0, f
    sr = 1.0
    a12 = np.array([[r1f + kf, -kr], [-kf, r1r + kr + wb]], dtype=np.float64)
    e_a12 = expm2x2(-0.5 * tau * a12)

    if f == 0:
        mzf_inf, mzr_inf = m0f, 0.0
    else:
        mssn1 = m0f * (r1r * kf + r1r * r1f + r1f * kr + wb * r1f)
        mssn2 = m0r * (r1r * kf + r1r * r1f + r1f * kr)
        mssd = r1r * kf + r1r * r1f + r1f * kr + wb * r1f + wb * kf
        mzf_inf, mzr_inf = mssn1 / mssd, mssn2 / mssd

    mss = np.array([mzf_inf, mzr_inf])
    m0_inf = np.array([m0f, m0r])
    i2 = np.eye(2)
    s_vec = np.array([sf, sr])
    diag_term = np.diag(s_vec * np.cos(alpha))

    lhs = i2 - e_a12 @ e_a0 @ e_a12 @ diag_term
    rhs = (i2 + e_a12 @ (-i2 + e_a0 @ (i2 - e_a12))) @ mss + e_a12 @ (i2 - e_a0) @ m0_inf
    mz = np.linalg.solve(lhs, rhs)
    return float(mz[0] * np.sin(alpha) * sf)


def spgr_srp_curve(
    f: float,
    kr: float,
    r1f: float,
    r1r: float,
    t2f: float,
    t2r: float,
    angles_deg: np.ndarray,
    offsets_hz: np.ndarray,
    tr: float = 0.025,
    tau: float = 0.0102,
    read_alpha_deg: float = 7.0,
) -> np.ndarray:
    """Normalized SPGR MT curve (SledPikeRP)."""
    kf = kr * f
    alpha = np.deg2rad(read_alpha_deg)
    a0 = np.array([[r1f + kf, -kr], [-kf, r1r + kr]], dtype=np.float64)
    e_a0 = expm2x2(-(tr - tau) * a0)

    n = len(angles_deg)
    w1rp = np.deg2rad(angles_deg) / tau
    wb = compute_wb(w1rp, offsets_hz, t2r)
    curves = np.zeros(n, dtype=np.float64)
    sfs = np.array([compute_sf_free(a, o, t2f, tau) for a, o in zip(angles_deg, offsets_hz)])

    for i in range(n):
        curves[i] = calc_mxy(f, kf, kr, r1f, r1r, sfs[i], wb[i], tr, tau, alpha, e_a0)

    m0 = calc_mxy(f, kf, kr, r1f, r1r, 1.0, 0.0, tr, tau, alpha, e_a0)
    return curves / max(m0, 1e-12)


def default_qmt_protocol() -> tuple[np.ndarray, np.ndarray]:
    """Subset of qMRLab ``qmt_spgr`` default protocol (6 MT preparations)."""
    pairs = np.array(
        [
            [142, 443],
            [426, 443],
            [142, 2732],
            [426, 2732],
            [142, 6862],
            [426, 6862],
        ],
        dtype=np.float64,
    )
    return pairs[:, 0], pairs[:, 1]