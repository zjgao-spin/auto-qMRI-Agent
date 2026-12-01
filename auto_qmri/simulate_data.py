"""Synthesize demo datasets from the shared phantom (MRzero + two-pool MT)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from auto_qmri.mrzero_sim import se_echo_signal, simulate_spgr_scalar
from auto_qmri.phantom import BrainPhantom, compartment_for_label
from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve
from auto_qmri.twopool import mpm_signals, spgr_steady_mz


def _add_noise(arr: np.ndarray, snr: float, mask: np.ndarray) -> np.ndarray:
    if snr >= 1e6:
        return arr
    rms = np.sqrt(np.mean(arr[mask > 0] ** 2))
    sigma = rms / snr if rms > 0 else 0.0
    out = arr + sigma * np.random.randn(*arr.shape)
    return np.maximum(out, 1e-9)


def _coil_gain_field(ny: int, nx: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth synthetic B1- receive profile for ``mtv`` demo."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    g = 1.0 + 0.12 * np.exp(-(((yy - cy) / (ny * 0.45)) ** 2 + ((xx - cx) / (nx * 0.45)) ** 2))
    g += 0.03 * rng.standard_normal((ny, nx))
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(g, sigma=2.0).astype(np.float32)


def synthesize(
    phantom: BrainPhantom,
    seq_dir: Path,
    snr: float = 80.0,
    use_mrzero: bool = True,
    rng: np.random.Generator | None = None,
) -> Dict[str, np.ndarray]:
    """Build contrast maps by tissue compartment, then paste into 2-D grids."""
    ny, nx = phantom.ny, phantom.nx
    mask = phantom.mask
    if rng is None:
        rng = np.random.default_rng()
    coil = _coil_gain_field(ny, nx, rng)
    angles_qmt, offsets_qmt = default_qmt_protocol()
    qmt = np.zeros((ny, nx, len(angles_qmt)), dtype=np.float32)
    flip_vfa = np.array([5.0, 20.0, 35.0])
    tr_vfa = 15e-3
    te_vfa = 4e-3
    vfa = np.zeros((ny, nx, len(flip_vfa)), dtype=np.float32)

    te_mese = np.array([0.010, 0.020, 0.040, 0.080])
    mese = np.zeros((ny, nx, len(te_mese)), dtype=np.float32)

    pdw = np.zeros((ny, nx), dtype=np.float32)
    t1w = np.zeros((ny, nx), dtype=np.float32)
    mton = np.zeros((ny, nx), dtype=np.float32)
    mtoff = np.zeros((ny, nx), dtype=np.float32)

    pd_par = (6.0, 28e-3)
    t1_par = (20.0, 18e-3)
    mt_par = (6.0, 28e-3)

    for lab in (1, 2, 3):
        comp = compartment_for_label(phantom.labels, lab)
        sel = phantom.labels == lab
        if use_mrzero:
            for i, fa in enumerate(flip_vfa):
                path = seq_dir / f"gre_vfa_fa{int(fa)}_tr15ms.seq"
                val = simulate_spgr_scalar(
                    fa, tr_vfa, te_vfa, comp.PD, comp.T1, comp.T2,
                    seq_path=path if path.is_file() else None,
                )
                # scale to match steady-state spoiled GRE (MRzero ADC is lower than analytic)
                ana = comp.PD * np.sin(np.deg2rad(fa)) * spgr_steady_mz(comp.T1, tr_vfa, np.deg2rad(fa))
                scale = ana / max(val, 1e-9)
                vfa[sel, i] = val * scale
            for j, te in enumerate(te_mese):
                mese[sel, j] = se_echo_signal(comp.PD, comp.T2, te)

        p, t, m_on = mpm_signals(
            comp.T1, comp.PD, comp.mt,
            pd_par[0], pd_par[1], t1_par[0], t1_par[1], mt_par[0], mt_par[1], mt_on=True,
        )
        _, _, m_off = mpm_signals(
            comp.T1, comp.PD, comp.mt,
            pd_par[0], pd_par[1], t1_par[0], t1_par[1], mt_par[0], mt_par[1], mt_on=False,
        )
        pdw[sel] = p
        t1w[sel] = t
        mton[sel] = m_on
        mtoff[sel] = m_off

        mt_p = comp.mt
        if mt_p.F > 0:
            curve = spgr_srp_curve(
                mt_p.F, mt_p.kr, mt_p.R1f, mt_p.R1r, mt_p.T2f, 1.3e-5,
                angles_qmt, offsets_qmt,
            )
        else:
            curve = np.ones(len(angles_qmt), dtype=np.float64)
        qmt[sel, :] = comp.PD * curve[np.newaxis, :]

        if not use_mrzero:
            for i, fa in enumerate(flip_vfa):
                fa_r = np.deg2rad(fa)
                vfa[sel, i] = comp.PD * np.sin(fa_r) * spgr_steady_mz(comp.T1, tr_vfa, fa_r)
            for j, te in enumerate(te_mese):
                mese[sel, j] = se_echo_signal(comp.PD, comp.T2, te)

    coil3 = coil[..., np.newaxis]
    vfa *= coil3
    pdw *= coil
    t1w *= coil
    mton *= coil
    mtoff *= coil
    for i in range(qmt.shape[2]):
        qmt[..., i] *= coil

    vfa = _add_noise(vfa, snr, mask)
    mese = _add_noise(mese, snr, mask)
    pdw = _add_noise(pdw, snr, mask)
    t1w = _add_noise(t1w, snr, mask)
    mton = _add_noise(mton, snr, mask)
    mtoff = _add_noise(mtoff, snr, mask)
    qmt = _add_noise(qmt, snr, mask)

    return {
        "VFA": vfa,
        "VFA_FA": flip_vfa,
        "VFA_TR": np.float32(tr_vfa),
        "MESE": mese,
        "MESE_TE": te_mese,
        "PDw": pdw,
        "T1w": t1w,
        "MTon": mton,
        "MToff": mtoff,
        "qMTdata": qmt,
        "CoilGain_true": coil,
    }