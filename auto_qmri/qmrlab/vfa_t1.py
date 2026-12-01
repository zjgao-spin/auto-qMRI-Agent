"""qMRLab ``vfa_t1`` — variable flip angle T1 and M0 (Fram et al., 1987).

Reference implementation: qMRLab ``src/Models/T1_relaxometry/vfa_t1.m``
"""

from __future__ import annotations

import numpy as np


def _spgr(flip_deg: np.ndarray, tr: float, t1: float, m0: float) -> np.ndarray:
    fa = np.deg2rad(flip_deg)
    e = np.exp(-tr / t1)
    return m0 * np.sin(fa) * (1 - e) / (1 - e * np.cos(fa))


def fit_vfa_t1(
    signals: np.ndarray,
    flip_angles_deg: np.ndarray,
    tr: float,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Voxel-wise T1 and M0 via DESPOT1-style linearization (qMRLab ``Compute_M0_T1_OnSPGR`` spirit)."""
    ny, nx, nfa = signals.shape
    t1 = np.zeros((ny, nx), dtype=np.float32)
    m0 = np.zeros((ny, nx), dtype=np.float32)
    if mask is None:
        mask = np.ones((ny, nx), dtype=bool)

    fa = np.deg2rad(flip_angles_deg.astype(np.float64))
    s = np.sin(fa)
    t = np.tan(fa)

    for y in range(ny):
        for x in range(nx):
            if not mask[y, x] or np.any(signals[y, x] <= 0):
                continue
            sig = signals[y, x].astype(np.float64)
            ydat = sig / np.maximum(s, 1e-12)
            xdat = sig / np.maximum(t, 1e-12)
            # linear fit y = intercept + slope * x
            A = np.column_stack([xdat, np.ones_like(xdat)])
            slope, intercept = np.linalg.lstsq(A, ydat, rcond=None)[0]
            if slope <= 0 or slope >= 1 or intercept <= 0:
                continue
            t1v = -tr / np.log(slope)
            m0v = intercept / (1 - slope)
            t1[y, x] = t1v
            m0[y, x] = m0v
    return t1, m0


def fit_vfa_t1_vector(signal_matrix: np.ndarray, flip_deg: np.ndarray, tr: float) -> tuple[float, float]:
    """Single-voxel helper."""
    t1, m0 = fit_vfa_t1(signal_matrix[np.newaxis, np.newaxis, :], flip_deg, tr, mask=np.ones((1, 1)))
    return float(t1[0, 0]), float(m0[0, 0])