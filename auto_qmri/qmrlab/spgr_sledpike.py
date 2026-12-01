"""Sled & Pike qMT-SPGR forward models (qMRLab ``qmt_spgr`` / ``SPGR_Srp_fun``).

Python reimplementation following Sled & Pike, MRM 46:923-931 (2001) and the
equations in qMRLab (MIT; cite Karakuzu et al., JOSS 2020).
"""

from __future__ import annotations

import numpy as np
def expm2x2(m: np.ndarray) -> np.ndarray:
    """Closed-form 2x2 matrix exponential (qMRLab ``expm2x2.m``)."""
    return expm2x2_many(m[0, 0], m[0, 1], m[1, 0], m[1, 1])


def expm2x2_many(a, b, c, d) -> np.ndarray:
    """Batched ``expm2x2``. ``a,b,c,d`` broadcast; result shape is ``(..., 2, 2)``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    s = 0.5 * (a + d)
    disc = s * s - (a * d - b * c)
    q = np.sqrt(np.abs(disc))
    # sinh(q)/q and sin(q)/q -> 1 as q -> 0. Guard the division.
    safe = q > 0
    c1_h = np.ones_like(q)
    c1_t = np.ones_like(q)
    np.divide(np.sinh(q), q, out=c1_h, where=safe)
    np.divide(np.sin(q), q, out=c1_t, where=safe)
    pos = disc > 1e-14
    neg = disc < -1e-14
    c0 = np.where(pos, np.cosh(q), np.where(neg, np.cos(q), 1.0))
    c1 = np.where(pos, c1_h, np.where(neg, c1_t, 1.0))
    es = np.exp(s)
    out = np.empty(np.broadcast(a, b, c, d).shape + (2, 2), dtype=np.float64)
    out[..., 0, 0] = es * (c0 + c1 * (a - s))
    out[..., 0, 1] = es * (c1 * b)
    out[..., 1, 0] = es * (c1 * c)
    out[..., 1, 1] = es * (c0 + c1 * (d - s))
    return out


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
    sf = compute_sf_free_many(angle_deg, offset_hz, t2f, trf)
    return float(np.reshape(sf, (-1,))[0])


def compute_sf_free_many(angle_deg, offset_hz, t2f: float, trf: float = 0.0102) -> np.ndarray:
    """``Sf`` for one pulse or a batch of pulses. Same formula as ``compute_sf_free``."""
    angle_deg = np.asarray(angle_deg, dtype=np.float64)
    offset_hz = np.asarray(offset_hz, dtype=np.float64)
    w1_trf = np.deg2rad(angle_deg)
    return 1.0 - 0.5 * (w1_trf ** 2) * t2f / (1.0 + (offset_hz * t2f) ** 2)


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
    mxy = calc_mxy_many(
        f, kf, kr, r1f, r1r,
        np.asarray(sf, dtype=np.float64),
        np.asarray(wb, dtype=np.float64),
        tr, tau, alpha, e_a0,
    )
    return float(np.reshape(mxy, (-1,))[0])


def calc_mxy_many(
    f: float,
    kf: float,
    kr: float,
    r1f: float,
    r1r: float,
    sf: np.ndarray,
    wb: np.ndarray,
    tr: float,
    tau: float,
    alpha: float,
    e_a0: np.ndarray,
) -> np.ndarray:
    """``calc_mxy`` for many pulses that share ``F, kr, R1`` and the inter-pulse ``e_a0``."""
    sf = np.asarray(sf, dtype=np.float64)
    wb = np.asarray(wb, dtype=np.float64)
    half = -0.5 * tau
    e = expm2x2_many(half * (r1f + kf), half * (-kr), half * (-kf), half * (r1r + kr + wb))

    m0f = 1.0
    m0r = float(f)
    if f == 0:
        mzf = np.full(sf.shape, m0f, dtype=np.float64)
        mzr = np.zeros(sf.shape, dtype=np.float64)
    else:
        base = r1r * kf + r1r * r1f + r1f * kr
        denom = base + wb * r1f + wb * kf
        mzf = m0f * (base + wb * r1f) / denom
        mzr = (m0r * base) / denom

    ca = float(np.cos(alpha))
    diag = np.zeros(sf.shape + (2, 2), dtype=np.float64)
    diag[..., 0, 0] = sf * ca
    diag[..., 1, 1] = ca

    eye = np.eye(2)
    ea0_e = np.einsum("ij,...jk->...ik", e_a0, e)
    mid = np.einsum("...ij,...jk->...ik", e, ea0_e)
    chain = np.einsum("...ij,...jk->...ik", mid, diag)
    lhs = eye - chain

    inner = -eye + np.einsum("ij,...jk->...ik", e_a0, eye - e)
    left_op = eye + np.einsum("...ij,...jk->...ik", e, inner)
    mss = np.stack([mzf, mzr], axis=-1)
    term1 = np.einsum("...ij,...j->...i", left_op, mss)
    e_gap = np.einsum("...ij,jk->...ik", e, eye - e_a0)
    term2 = np.einsum("...ij,j->...i", e_gap, np.array([m0f, m0r], dtype=np.float64))
    rhs = term1 + term2
    # NumPy 2.5 linalg.solve wants a column (..., M, K), not a bare vector.
    mz = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    return mz[..., 0] * float(np.sin(alpha)) * sf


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

    angles_deg = np.asarray(angles_deg, dtype=np.float64)
    offsets_hz = np.asarray(offsets_hz, dtype=np.float64)
    w1rp = np.deg2rad(angles_deg) / tau
    wb = compute_wb(w1rp, offsets_hz, t2r)
    sfs = compute_sf_free_many(angles_deg, offsets_hz, t2f, tau)
    curves = calc_mxy_many(f, kf, kr, r1f, r1r, sfs, wb, tr, tau, alpha, e_a0)
    m0 = float(calc_mxy_many(
        f, kf, kr, r1f, r1r,
        np.asarray(1.0), np.asarray(0.0), tr, tau, alpha, e_a0,
    ))
    return np.asarray(curves, dtype=np.float64) / max(m0, 1e-12)


def default_qmt_protocol() -> tuple[np.ndarray, np.ndarray]:
    """SPGR MT preparations used to synthesize and fit ``qmt_spgr``.

    Five offsets and the 142°/426° pair are the qMRLab ``qmt_spgr`` default
    list. A 6-point subset of that list (three offsets, two powers) leaves
    ``F`` and ``kr`` nearly collinear: at the demo SNR the Cramér–Rao std of
    ``kr`` is tens of s^-1 and many voxels sit on the kr bound. The third flip
    angle, 1000°, is the increment that separates them (Cramér–Rao std of
    ``kr`` about 2 s^-1 on white matter). Pulse width, TR and readout stay
    10.2 ms, 25 ms and 7° in ``spgr_srp_curve``.

    Order is the qMRLab 10 preparations, then 1000° at the same offsets.
    """
    offsets = (443.0, 1088.0, 2732.0, 6862.0, 17235.0)
    pairs = [(angle, offset) for offset in offsets for angle in (142.0, 426.0)]
    pairs.extend((1000.0, offset) for offset in offsets)
    arr = np.asarray(pairs, dtype=np.float64)
    return arr[:, 0], arr[:, 1]