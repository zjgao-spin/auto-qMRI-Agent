"""Synthesize demo datasets from the shared phantom (MRzero + two-pool MT)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from auto_qmri.brainweb_phantom import mixed_compartment_mask, single_compartment_mask, two_pool_at_voxel
from auto_qmri.phantom import TwoPoolParams
from auto_qmri.mrzero_sim import simulate_spin_echo_scalar, simulate_spgr_scalar
from auto_qmri.phantom import BrainPhantom, compartment_for_label
from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve
from auto_qmri.twopool import mpm_signals, spgr_steady_mz, spgr_steady_mz_map


def _add_noise(
    arr: np.ndarray,
    snr: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if snr >= 1e6:
        return arr
    active = mask > 0
    if arr.ndim == 2:
        vals = arr[active]
    else:
        vals = arr[active, ...].reshape(-1)
    rms = np.sqrt(np.mean(vals ** 2)) if vals.size else 0.0
    sigma = rms / snr if rms > 0 else 0.0
    out = arr + sigma * rng.standard_normal(arr.shape)
    return np.maximum(out, 1e-9)


def _add_partially_correlated_noise(
    maps: Dict[str, np.ndarray],
    keys: tuple[str, ...],
    snr: float,
    mask: np.ndarray,
    rng: np.random.Generator,
    shared_weight: float = 0.35,
) -> None:
    """Multiplicative noise with a shared part and an independent part per channel.

    A single shared scale cancels in MTR = 1 - MTon/MToff and in MTsat ratios, so a
    comparison to a noiseless copy of the same signals is not a recovery test.
    ``shared_weight`` is the fraction of the noise std that is common; the rest is
    drawn independently per contrast.
    """
    if snr >= 1e6:
        return
    ny, nx = mask.shape
    active = mask > 0
    # Relative noise of order 1/snr. An absolute addend of rms/snr on a factor
    # that starts at 1 would make the effective SNR thousands, not ``snr``.
    sigma = 1.0 / snr
    shared = rng.standard_normal((ny, nx)) * (shared_weight * sigma)
    indep_std = max(1.0 - shared_weight, 0.0) * sigma
    for k in keys:
        fac = np.ones((ny, nx), dtype=np.float64)
        indep = rng.standard_normal((ny, nx)) * indep_std
        fac[active] += shared[active] + indep[active]
        fac = np.maximum(fac, 0.05)
        maps[k] = np.maximum(maps[k] * fac.astype(np.float32), 1e-9)


def _coil_gain_field(ny: int, nx: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    g = 1.0 + 0.12 * np.exp(-(((yy - cy) / (ny * 0.45)) ** 2 + ((xx - cx) / (nx * 0.45)) ** 2))
    g += 0.03 * rng.standard_normal((ny, nx))
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(g, sigma=2.0).astype(np.float32)


def _analytic_vfa_mese(
    phantom: BrainPhantom,
    mask: np.ndarray,
    flip_vfa: np.ndarray,
    tr_vfa: float,
    te_mese: np.ndarray,
    vfa: np.ndarray,
    mese: np.ndarray,
) -> None:
    """Fill VFA/MESE with spoiled-GRE and mono-exponential SE models (no MRzero)."""
    compartments = getattr(phantom, "brainweb_compartments", None)
    if compartments is not None:
        _partial_volume_vfa_mese(phantom, compartments, mask, flip_vfa, tr_vfa, te_mese, vfa, mese)
        return
    for i, fa in enumerate(flip_vfa):
        fa_r = np.deg2rad(fa)
        vfa[:, :, i] = np.where(
            mask, phantom.PD * np.sin(fa_r) * spgr_steady_mz_map(phantom.T1, tr_vfa, fa_r), 0
        )
    for j, te in enumerate(te_mese):
        mese[:, :, j] = np.where(mask, phantom.PD * np.exp(-te / np.maximum(phantom.T2, 1e-6)), 0)


def _two_pool_from_relax(relax: dict) -> TwoPoolParams:
    return TwoPoolParams(
        F=float(relax["F"]),
        kr=float(relax["kr"]),
        R1f=float(relax["R1f"]),
        R1r=float(relax["R1r"]),
        T2f=float(relax["T2f"]),
    )


def _partial_volume_vfa_mese(
    phantom: BrainPhantom,
    compartments: list[dict],
    mask: np.ndarray,
    flip_vfa: np.ndarray,
    tr_vfa: float,
    te_mese: np.ndarray,
    vfa: np.ndarray,
    mese: np.ndarray,
) -> None:
    """Legacy mapwise analytic fill, then overwrite mixed voxels with the compartment sum."""
    mixed = mixed_compartment_mask(compartments)
    for i, fa in enumerate(flip_vfa):
        fa_r = np.deg2rad(fa)
        vfa[:, :, i] = np.where(
            mask, phantom.PD * np.sin(fa_r) * spgr_steady_mz_map(phantom.T1, tr_vfa, fa_r), 0
        )
    for j, te in enumerate(te_mese):
        mese[:, :, j] = np.where(mask, phantom.PD * np.exp(-te / np.maximum(phantom.T2, 1e-6)), 0)
    if not np.any(mixed):
        return
    for i, fa in enumerate(flip_vfa):
        fa_r = np.deg2rad(fa)
        layer = np.zeros_like(vfa[:, :, 0], dtype=np.float64)
        for item in compartments:
            pd = np.asarray(item["pd"], dtype=np.float64)
            sel = pd > 0
            if not np.any(sel):
                continue
            t1 = float(item["t1"])
            mz = float(spgr_steady_mz(t1, tr_vfa, fa_r))
            layer[sel & mixed] += pd[sel & mixed] * np.sin(fa_r) * mz
        vfa[mixed, i] = layer[mixed].astype(np.float32)
    for j, te in enumerate(te_mese):
        layer = np.zeros_like(mese[:, :, 0], dtype=np.float64)
        for item in compartments:
            pd = np.asarray(item["pd"], dtype=np.float64)
            sel = pd > 0
            if not np.any(sel):
                continue
            t2 = max(float(item["t2"]), 1e-6)
            layer[sel & mixed] += pd[sel & mixed] * np.exp(-te / t2)
        mese[mixed, j] = layer[mixed].astype(np.float32)


def _overwrite_mixed_mpm(
    compartments: list[dict],
    pdw: np.ndarray,
    t1w: np.ndarray,
    mton: np.ndarray,
    mtoff: np.ndarray,
    mixed: np.ndarray,
) -> None:
    """Replace MPM flashes on mixed voxels with the non-exchange compartment sum."""
    sums_p = np.zeros_like(pdw, dtype=np.float64)
    sums_t = np.zeros_like(t1w, dtype=np.float64)
    sums_on = np.zeros_like(mton, dtype=np.float64)
    sums_off = np.zeros_like(mtoff, dtype=np.float64)
    for item in compartments:
        pd = np.asarray(item["pd"], dtype=np.float64)
        active = (pd > 0) & mixed
        if not np.any(active):
            continue
        mt = _two_pool_from_relax(item["relax"])
        t1v = float(item["t1"])
        p, t, m_on = mpm_signals(
            t1v, 1.0, mt, MPM_PD[0], MPM_PD[1], MPM_T1[0], MPM_T1[1], MPM_MT[0], MPM_MT[1], True
        )
        _, _, m_off = mpm_signals(
            t1v, 1.0, mt, MPM_PD[0], MPM_PD[1], MPM_T1[0], MPM_T1[1], MPM_MT[0], MPM_MT[1], False
        )
        sums_p[active] += pd[active] * p
        sums_t[active] += pd[active] * t
        sums_on[active] += pd[active] * m_on
        sums_off[active] += pd[active] * m_off
    pdw[mixed] = sums_p[mixed].astype(np.float32)
    t1w[mixed] = sums_t[mixed].astype(np.float32)
    mton[mixed] = sums_on[mixed].astype(np.float32)
    mtoff[mixed] = sums_off[mixed].astype(np.float32)


def _partial_volume_mpm_qmt(
    phantom: BrainPhantom,
    compartments: list[dict],
    mask: np.ndarray,
    angles_qmt: np.ndarray,
    offsets_qmt: np.ndarray,
    pdw: np.ndarray,
    t1w: np.ndarray,
    mton: np.ndarray,
    mtoff: np.ndarray,
    qmt: np.ndarray,
) -> None:
    """Legacy label-based fill, then overwrite mixed voxels with the compartment sum."""
    mixed = mixed_compartment_mask(compartments)
    pd_par, t1_par, mt_par = MPM_PD, MPM_T1, MPM_MT
    for lab in (1, 2, 3):
        sel = phantom.labels == lab
        if not np.any(sel):
            continue
        y0, x0 = (int(v) for v in np.unravel_index(np.argmax(sel), sel.shape))
        mt_p = two_pool_at_voxel(phantom, y0, x0)
        t1v, pdv = float(np.median(phantom.T1[sel])), 1.0
        p, t, m_on = mpm_signals(
            t1v, pdv, mt_p, pd_par[0], pd_par[1], t1_par[0], t1_par[1], mt_par[0], mt_par[1], True
        )
        _, _, m_off = mpm_signals(
            t1v, pdv, mt_p, pd_par[0], pd_par[1], t1_par[0], t1_par[1], mt_par[0], mt_par[1], False
        )
        pdw[sel] = phantom.PD[sel] * (p / pdv)
        t1w[sel] = phantom.PD[sel] * (t / pdv)
        mton[sel] = phantom.PD[sel] * (m_on / pdv)
        mtoff[sel] = phantom.PD[sel] * (m_off / pdv)
        curve = spgr_srp_curve(
            mt_p.F, mt_p.kr, mt_p.R1f, mt_p.R1r, mt_p.T2f, 1.3e-5, angles_qmt, offsets_qmt
        )
        qmt[sel, :] = phantom.PD[sel, None] * curve
    if not np.any(mixed):
        return
    _overwrite_mixed_mpm(compartments, pdw, t1w, mton, mtoff, mixed)
    qmt_mixed = np.zeros_like(qmt)
    for item in compartments:
        pd = np.asarray(item["pd"], dtype=np.float64)
        active = (pd > 0) & mixed
        if not np.any(active):
            continue
        mt = _two_pool_from_relax(item["relax"])
        curve = spgr_srp_curve(
            mt.F, mt.kr, mt.R1f, mt.R1r, mt.T2f, 1.3e-5, angles_qmt, offsets_qmt
        )
        qmt_mixed[active, :] += pd[active, None] * curve[np.newaxis, :]
    qmt[mixed, :] = qmt_mixed[mixed, :]


def _synthesize_mapwise(
    phantom: BrainPhantom,
    seq_dir: Path,
    snr: float,
    use_mrzero: bool,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    ny, nx = phantom.ny, phantom.nx
    mask = phantom.mask
    coil = _coil_gain_field(ny, nx, rng)
    angles_qmt, offsets_qmt = default_qmt_protocol()
    flip_vfa = np.array([5.0, 20.0, 35.0])
    tr_vfa, te_vfa = 15e-3, 4e-3
    te_mese = np.array([0.010, 0.020, 0.040, 0.080])
    vfa = np.zeros((ny, nx, len(flip_vfa)), dtype=np.float32)
    mese = np.zeros((ny, nx, len(te_mese)), dtype=np.float32)
    pdw = np.zeros((ny, nx), dtype=np.float32)
    t1w = np.zeros((ny, nx), dtype=np.float32)
    mton = np.zeros((ny, nx), dtype=np.float32)
    mtoff = np.zeros((ny, nx), dtype=np.float32)
    qmt = np.zeros((ny, nx, len(angles_qmt)), dtype=np.float32)
    pd_par, t1_par, mt_par = MPM_PD, MPM_T1, MPM_MT

    mrzero_vfa_mese = use_mrzero and ny * nx <= 4096
    if mrzero_vfa_mese:
        for lab in (1, 2, 3):
            comp = compartment_for_label(phantom.labels, lab)
            sel = phantom.labels == lab
            if not np.any(sel):
                continue
            for i, fa in enumerate(flip_vfa):
                vfa[sel, i] = simulate_spgr_scalar(
                    fa,
                    tr_vfa,
                    te_vfa,
                    comp.PD,
                    comp.T1,
                    comp.T2,
                )
            for j, te in enumerate(te_mese):
                te_ms = int(round(te * 1000))
                se_path = seq_dir / f"se_mese_te{te_ms}ms.seq"
                mese[sel, j] = simulate_spin_echo_scalar(
                    te,
                    comp.PD,
                    comp.T1,
                    comp.T2,
                    seq_path=se_path if se_path.is_file() else None,
                )
    else:
        _analytic_vfa_mese(phantom, mask, flip_vfa, tr_vfa, te_mese, vfa, mese)

    brainweb_compartments = getattr(phantom, "brainweb_compartments", None)
    if brainweb_compartments is not None:
        _partial_volume_mpm_qmt(
            phantom,
            brainweb_compartments,
            mask,
            angles_qmt,
            offsets_qmt,
            pdw,
            t1w,
            mton,
            mtoff,
            qmt,
        )
    else:
        for lab in (1, 2, 3):
            sel = phantom.labels == lab
            if not np.any(sel):
                continue
            y0, x0 = (int(v) for v in np.unravel_index(np.argmax(sel), sel.shape))
            mt_p = two_pool_at_voxel(phantom, y0, x0)
            t1v, pdv = float(np.median(phantom.T1[sel])), 1.0
            p, t, m_on = mpm_signals(
                t1v, pdv, mt_p, pd_par[0], pd_par[1], t1_par[0], t1_par[1], mt_par[0], mt_par[1], True
            )
            _, _, m_off = mpm_signals(
                t1v, pdv, mt_p, pd_par[0], pd_par[1], t1_par[0], t1_par[1], mt_par[0], mt_par[1], False
            )
            pdw[sel] = phantom.PD[sel] * (p / pdv)
            t1w[sel] = phantom.PD[sel] * (t / pdv)
            mton[sel] = phantom.PD[sel] * (m_on / pdv)
            mtoff[sel] = phantom.PD[sel] * (m_off / pdv)
            # F=0 (CSF) still goes through the Sled–Pike curve. A flat PD fill does not
            # match that forward model, and the fit then sits on the F upper bound.
            curve = spgr_srp_curve(
                mt_p.F, mt_p.kr, mt_p.R1f, mt_p.R1r, mt_p.T2f, 1.3e-5, angles_qmt, offsets_qmt
            )
            qmt[sel, :] = phantom.PD[sel, None] * curve

    coil3 = coil[..., np.newaxis]
    vfa *= coil3
    pdw *= coil
    t1w *= coil
    mton *= coil
    mtoff *= coil
    for i in range(qmt.shape[2]):
        qmt[..., i] *= coil

    vfa = _add_noise(vfa, snr, mask, rng)
    mese = _add_noise(mese, snr, mask, rng)
    mpm_noise = {"PDw": pdw, "T1w": t1w, "MTon": mton, "MToff": mtoff}
    _add_partially_correlated_noise(
        mpm_noise, ("PDw", "T1w", "MTon", "MToff"), snr, mask, rng
    )
    pdw, t1w, mton, mtoff = mpm_noise["PDw"], mpm_noise["T1w"], mpm_noise["MTon"], mpm_noise["MToff"]
    qmt = _add_noise(qmt, snr, mask, rng)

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
        "synthesis_meta": {
            "vfa_t2_backend": "mrzero_isochromat" if mrzero_vfa_mese else "analytic_spgr_and_se",
            "brainweb_signal_model": (
                "non_exchange_compartment_sum" if brainweb_compartments is not None else None
            ),
            "mtr_mtsat_backend": "sledpike_rp_gre_flash",
            "qmt_backend": "spgr_srp_curve",
            "qmt_n_preparations": int(angles_qmt.size),
            "qmt_angles_deg": [float(a) for a in np.unique(angles_qmt)],
            "qmt_offsets_hz": [float(o) for o in np.unique(offsets_qmt)],
            "mpm_noise": "partially_correlated",
        },
    }


def synthesize(
    phantom: BrainPhantom,
    seq_dir: Path,
    snr: float = 80.0,
    use_mrzero: bool = True,
    rng: np.random.Generator | None = None,
) -> Dict[str, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng()
    if phantom.ny * phantom.nx > 4096:
        use_mrzero = False
    return _synthesize_mapwise(phantom, seq_dir, snr, use_mrzero, rng)


# MPM flashes used by synthesis and by the design MTR/MTsat reference.
MPM_PD = (6.0, 28e-3)
MPM_T1 = (20.0, 18e-3)
MPM_MT = (6.0, 28e-3)


def design_mtr_mtsat(phantom: BrainPhantom) -> tuple[np.ndarray, np.ndarray]:
    """MTR and MTsat predicted from compartment two-pool parameters.

    This is not a second ``synthesize`` + fit of a noiseless copy of the volumes.
    Coil and noise are absent; ratios below are the design values of the forward model.
    """
    from auto_qmri.qmrlab.mt_ratio import fit_mtr
    from auto_qmri.qmrlab.mt_sat import fit_mtsat

    ny, nx = phantom.ny, phantom.nx
    pdw = np.zeros((ny, nx), dtype=np.float32)
    t1w = np.zeros((ny, nx), dtype=np.float32)
    mton = np.zeros((ny, nx), dtype=np.float32)
    mtoff = np.zeros((ny, nx), dtype=np.float32)
    brainweb_compartments = getattr(phantom, "brainweb_compartments", None)
    if brainweb_compartments is not None:
        for lab in (1, 2, 3):
            sel = phantom.labels == lab
            if not np.any(sel):
                continue
            y0, x0 = (int(v) for v in np.unravel_index(np.argmax(sel), sel.shape))
            mt = two_pool_at_voxel(phantom, y0, x0)
            t1v = float(np.median(phantom.T1[sel]))
            p, t, m_on = mpm_signals(
                t1v, 1.0, mt, MPM_PD[0], MPM_PD[1], MPM_T1[0], MPM_T1[1], MPM_MT[0], MPM_MT[1], True
            )
            _, _, m_off = mpm_signals(
                t1v, 1.0, mt, MPM_PD[0], MPM_PD[1], MPM_T1[0], MPM_T1[1], MPM_MT[0], MPM_MT[1], False
            )
            pdw[sel] = p
            t1w[sel] = t
            mton[sel] = m_on
            mtoff[sel] = m_off
        mixed = mixed_compartment_mask(brainweb_compartments)
        _overwrite_mixed_mpm(brainweb_compartments, pdw, t1w, mton, mtoff, mixed)
    else:
        for lab in (1, 2, 3):
            sel = phantom.labels == lab
            if not np.any(sel):
                continue
            y0, x0 = (int(v) for v in np.unravel_index(np.argmax(sel), sel.shape))
            mt = two_pool_at_voxel(phantom, y0, x0)
            t1v = float(np.median(phantom.T1[sel]))
            p, t, m_on = mpm_signals(
                t1v, 1.0, mt, MPM_PD[0], MPM_PD[1], MPM_T1[0], MPM_T1[1], MPM_MT[0], MPM_MT[1], True
            )
            _, _, m_off = mpm_signals(
                t1v, 1.0, mt, MPM_PD[0], MPM_PD[1], MPM_T1[0], MPM_T1[1], MPM_MT[0], MPM_MT[1], False
            )
            pdw[sel] = p
            t1w[sel] = t
            mton[sel] = m_on
            mtoff[sel] = m_off
    mask = phantom.mask
    mtr = fit_mtr(mton, mtoff, mask)
    mtsat, _ = fit_mtsat(mton, t1w, pdw, MPM_MT, MPM_T1, MPM_PD, mask=mask)
    return mtr, mtsat