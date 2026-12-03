#!/usr/bin/env python3
"""End-to-end quantitative MRI demo (classic maps + qmt_spgr + mtv)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_qmri.brainweb_phantom import (
    build_digital_brain_phantom,
    literature_maps_on_single_compartment,
    mixed_compartment_mask,
    single_compartment_mask,
)
from auto_qmri.demo_figures import plot_demo_overview, plot_method_schematic, plot_sequence_waveform
from auto_qmri.metrics import (
    masked_stats,
    masked_stats_mixed_boundary,
    mtv_recovery_is_nontrivial,
    ratio_recovery_is_nontrivial,
)
from auto_qmri.mrzero_sim import GRE_SAMPLE_TIME_S
from auto_qmri.phantom import build_brain_phantom, csf_pd_scale
from auto_qmri.qmrlab.mt_ratio import fit_mtr
from auto_qmri.qmrlab.mt_sat import fit_mtsat
from auto_qmri.qmrlab.mtv import fit_mtv
from auto_qmri.qmrlab.qmt_spgr import LB, UB, fit_qmt_spgr_map
from auto_qmri.qmrlab.t2_relaxometry import fit_t2_mese
from auto_qmri.qmrlab.vfa_t1 import fit_vfa_t1
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences
from auto_qmri.simulate_data import MPM_MT, MPM_PD, MPM_T1, design_mtr_mtsat, synthesize
from auto_qmri.viz import (
    MAPS_FIGURE_CAPTION,
    QMT_FIGURE_CAPTION,
    save_compartment_geometry,
    save_map_comparison,
    save_wta_boundary_diagnostic,
)

OFFICIAL_HERO_WAVEFORM = ROOT / "docs" / "demo_outputs" / "sequence_waveform.png"
OFFICIAL_HERO_SCHEMATIC = ROOT / "docs" / "demo_outputs" / "method_schematic.png"


def _brainweb_metrics_note(synthesis_meta: dict | None) -> str:
    common_tail = (
        "qMT R1f is 1/T1 from the VFA fit; CSF F and kr are fitted, not forced to 0. "
        "MTR and MTsat are compared to design values of the two-pool model "
        "(not a noiseless copy of the simulated volumes). Channel noise is only "
        "partially correlated, so a shared scale does not cancel in the ratios. "
        "At the demo SNR those ratio R² values can still sit near 1 because the "
        "MT contrast is large; that is high-SNR agreement with the design model, "
        "and a cancelling-noise self-copy is rejected even when its R² is also ~1. "
        "MTV uses the phantom design array (1 - PD after the CSF median is set to 1), "
        "not a noiseless self-reference of the same mtv fit. The design array and "
        "fit_mtv both call csf_pd_scale, which is that median. Mezer et al. (2013) "
        "set CSF water to 1 on ventricular CSF after partial volume is removed. "
        "The BrainWeb mask does not do that: a voxel is labeled CSF when its CSF "
        "fraction exceeds 0.01 and it is not already white or gray matter, so a "
        "low tail stays in the sample and pulls the mean below the pure-CSF mode. "
        "The median stays on the mode. That is a robustness choice for this mask, "
        "not a claim that the 2013 paper names the median. The fit finds CSF from "
        "its T1 threshold and does not read the design labels; both samples are "
        "summarized by the median. The circular disk assigns one proton density "
        "to every CSF voxel, so the median and the mean match and the choice does "
        "not move that phantom. "
        "VFA noise on the T1 and M0 that enter mtv is independent across voxels, "
        "so copying the fit onto itself is not this comparison. "
        "PD uses the same CSF-median calibration of M0, compared with phantom PD "
        "divided by the same median. Any PD or MTV bias that remains is not a "
        "mean-versus-median mismatch. The receive-field shape is a degree-2 "
        "polynomial of eroded white-matter M0. That polynomial still carries "
        "white-matter proton density; multiplying by the same CSF median removes "
        "the scale so the reported coil is the multiplicative factor with CSF "
        "water set to 1. It does not read the simulated coil. MTV is still the "
        "simplified 1 - PD step, not the Mezer spline. "
        "On the MRzero path that M0 is divided by the GRE T2 weight at the ADC "
        f"({GRE_SAMPLE_TIME_S * 1e3:.3f} ms). A negative PD R² is a CSF-calibration "
        "scale failure and is reported in the metrics, including the overview box. "
        "qMT is fifteen SPGR preparations: offsets 443, 1088, 2732, 6862 and "
        "17235 Hz at 142°, 426° and 1000°. Two powers do not separate F from kr "
        "at this SNR. R1r is fixed at 1 s^-1. It is not estimated, and it is not "
        "set equal to the free-pool R1. BrainWeb white matter and gray matter "
        "use that same restricted-pool rate; CSF has no restricted pool (F = 0), "
        "so the constant does not identify F or kr there. "
        "The fit is voxelwise when qmt_step is 1. WM F and kr R² stay undefined "
        "when the reference is constant inside WM and the fit is not exact. "
        "kr is still a little noisier than F. CSF can still sit on a fit bound. "
        "Those fractions are in qmt_bound_hits and are not an official score. "
        "WM and GM do not hit a bound, and the CSF median stays near 0."
    )
    if synthesis_meta and synthesis_meta.get("brainweb_signal_model"):
        return (
            "Internal consistency on a digital phantom, not a diagnostic tool and not "
            "validation against an independent physical measurement. "
            "Official nmae in stats uses single-compartment voxels only for T1, T2, "
            "MTR, MTsat, MTV, and qMT F/kr on single-channel WM, each against the "
            "original literature parameters (MTR/MTsat use the two-pool design). "
            "PD is compared to the linear PD design on the full brain mask. "
            "Mixed-voxel residuals versus winner-take-all paint are in "
            "brainweb_recovery.mixed_voxel_boundary and are boundary diagnostics, "
            "not official nmae and not a fit failure. Map truth and error panels "
            "fill mixed voxels in gray (not scored) so cortical boundaries are not "
            "read against WTA paint. "
            + common_tail
        )
    return (
        "Internal consistency on a digital phantom, not a diagnostic tool and not "
        "validation against an independent physical measurement. "
        "T1, T2, PD, MTV, and qMT F/kr are compared to phantom design maps. "
        + common_tail
    )


def _undo_gre_t2_weight(m0: np.ndarray, t2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weight = np.exp(-GRE_SAMPLE_TIME_S / np.maximum(t2, 1e-4))
    out = np.where(mask > 0, m0 / np.maximum(weight, 1e-6), 0.0)
    return out.astype(np.float32)


def _pd_reference(phantom) -> np.ndarray:
    """Phantom PD divided by the same CSF median the design MTV array uses."""
    csf = phantom.labels == 3
    if np.any(csf):
        return phantom.PD / csf_pd_scale(phantom.PD[csf])
    return phantom.PD / csf_pd_scale(phantom.PD[phantom.mask > 0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument(
        "--phantom",
        choices=("brain", "circular"),
        default="circular",
        help="circular 32x32 uses MRzero for VFA/T2 when enabled; brain slice is analytic VFA/T2 only",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mrzero", action="store_true", help="Analytic VFA + mono-exponential SE T2")
    parser.add_argument(
        "--qmt-step",
        type=int,
        default=1,
        help="Voxel stride for qmt_spgr. 1 fits every masked voxel. "
        "A stride above 1 fits one voxel per tissue in each block.",
    )
    parser.add_argument(
        "--publish-docs",
        action="store_true",
        help="After a brain run, copy figures and metrics.json into docs/demo_outputs/. "
        "Ignored for circular phantom and for scratch --out paths unless this flag is set.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = args.out
    seq_dir = out / "sequences"
    build_demo_sequences(seq_dir)

    if args.phantom == "brain":
        phantom = build_digital_brain_phantom()
        use_mrzero = False
    else:
        phantom = build_brain_phantom(32, 32)
        use_mrzero = not args.no_mrzero

    print(f"Phantom: {args.phantom} shape=({phantom.ny},{phantom.nx}) mrzero_vfa_t2={use_mrzero}")
    t0 = time.perf_counter()
    data = synthesize(phantom, seq_dir, snr=250.0, use_mrzero=use_mrzero, rng=rng)
    print(f"Synthesis: {time.perf_counter() - t0:.1f}s backend={data.get('synthesis_meta')}")

    mask = phantom.mask
    t1, m0 = fit_vfa_t1(data["VFA"], data["VFA_FA"], float(data["VFA_TR"]), mask=mask)
    t2 = fit_t2_mese(data["MESE"], data["MESE_TE"], mask=mask)
    if use_mrzero:
        # Fitted M0 includes exp(-t/T2) at the GRE ADC. Remove it before PD/MTV.
        m0 = _undo_gre_t2_weight(m0, t2, mask)
    mtr = fit_mtr(data["MTon"], data["MToff"], mask=mask)
    mtsat, _ = fit_mtsat(
        data["MTon"], data["T1w"], data["PDw"],
        MPM_MT, MPM_T1, MPM_PD, mask=mask,
    )
    mtv_out = fit_mtv(t1, m0, mask)

    t_qmt = time.perf_counter()
    # Reported qMT uses the VFA T1 map. Design R1f + CSF F=kr=0 is an ablation only.
    r1f_vfa = (1.0 / np.maximum(t1, 1e-6)).astype(np.float32)
    qmt_fit = fit_qmt_spgr_map(
        data["qMTdata"],
        t1,
        mask,
        model="SledPikeRP",
        step=args.qmt_step,
        labels=phantom.labels,
        csf_label=3,
        r1f_map=r1f_vfa,
        clamp_csf=False,
    )
    print(f"qmt_spgr fit: {time.perf_counter() - t_qmt:.1f}s (step={args.qmt_step}, r1f=vfa, csf_clamp=False)")

    pd_map = mtv_out["PD_cal"]
    pd_ref = _pd_reference(phantom)

    mtr_ref, mtsat_ref = design_mtr_mtsat(phantom)
    # Phantom design MTV is 1 - PD after csf_pd_scale (the CSF median). It is
    # not a second fit_mtv on a noiseless copy of these volumes.
    mtv_ref = phantom.MTV

    brainweb_compartments = getattr(phantom, "brainweb_compartments", None)
    if brainweb_compartments is not None:
        sc_mask = (single_compartment_mask(brainweb_compartments) & (mask > 0)).astype(np.float32)
        lit = literature_maps_on_single_compartment(brainweb_compartments)
        wm_only = (
            (np.asarray(brainweb_compartments[0]["pd"]) > 0)
            & single_compartment_mask(brainweb_compartments)
        ).astype(np.float32)
        mixed_mask = (mixed_compartment_mask(brainweb_compartments) & (mask > 0)).astype(np.float32)
        stats = {
            "T1": masked_stats(t1, lit["T1"], sc_mask),
            "T2": masked_stats(t2, lit["T2"], sc_mask),
            "PD": masked_stats(pd_map, pd_ref, mask),
            "MTR": masked_stats(mtr, mtr_ref, sc_mask),
            "MTsat": masked_stats(mtsat, mtsat_ref, sc_mask),
            "MTV": masked_stats(mtv_out["MTV"], mtv_ref, sc_mask),
            "qMT_F_WM": masked_stats(qmt_fit["F"], lit["F"], wm_only),
            "qMT_kr_WM": masked_stats(qmt_fit["kr"], lit["kr"], wm_only),
        }
        mixed_boundary = {
            "n_voxels": int(np.count_nonzero(mixed_mask > 0)),
            "T1_vs_wta_paint": masked_stats_mixed_boundary(t1, phantom.T1, mixed_mask),
            "T2_vs_wta_paint": masked_stats_mixed_boundary(t2, phantom.T2, mixed_mask),
            "note": (
                "Mixed voxels hold a multi-compartment signal but are fitted with a "
                "single-compartment model. These residuals are against the "
                "winner-take-all paint still used for display and for locked recon "
                "paths; they are boundary diagnostics, not official recovery nmae."
            ),
        }
    else:
        mixed_boundary = None
        tissue_wm = phantom.labels == 2
        stats = {
            "T1": masked_stats(t1, phantom.T1, mask),
            "T2": masked_stats(t2, phantom.T2, mask),
            "PD": masked_stats(pd_map, pd_ref, mask),
            "MTR": masked_stats(mtr, mtr_ref, mask),
            "MTsat": masked_stats(mtsat, mtsat_ref, mask),
            "MTV": masked_stats(mtv_out["MTV"], mtv_ref, mask),
            "qMT_F_WM": masked_stats(qmt_fit["F"], phantom.F, tissue_wm),
            "qMT_kr_WM": masked_stats(qmt_fit["kr"], phantom.kr, tissue_wm),
        }

    metrics_path = out / "metrics.json"
    comparisons = {
        "T1": {"reference": "literature_single_compartment" if brainweb_compartments else "phantom_design"},
        "T2": {"reference": "literature_single_compartment" if brainweb_compartments else "phantom_design"},
        "PD": {"reference": "phantom_pd_csf_cal", "csf_statistic": "median"},
        "MTR": {"reference": "design_twopool", "noise": data["synthesis_meta"]["mpm_noise"]},
        "MTsat": {"reference": "design_twopool", "noise": data["synthesis_meta"]["mpm_noise"]},
        "MTV": {"reference": "phantom_design", "noise": "independent", "csf_statistic": "median"},
        "qMT": {
            "r1f": "vfa",
            "r1r": "fixed_1_per_s",
            "csf_clamp": False,
            "step": args.qmt_step,
        },
    }
    note = {
        "phantom": args.phantom,
        "use_mrzero_vfa_t2": use_mrzero,
        "synthesis": data.get("synthesis_meta"),
        "comparisons": comparisons,
        "metrics_note": _brainweb_metrics_note(data.get("synthesis_meta")),
        "stats": stats,
        "brainweb_recovery": (
            {
                "single_compartment_mask": "exactly one BrainWeb channel above 0.01",
                "single_compartment_voxels": int(np.count_nonzero(sc_mask > 0)),
                "mixed_voxel_boundary": mixed_boundary,
                "official_signal": "non_exchange_analytic_compartment_sum",
            }
            if brainweb_compartments is not None
            else None
        ),
        "qmrlab_models": [
            "vfa_t1", "MESE T2", "mt_ratio", "mt_sat", "mtv", "qmt_spgr SledPikeRP",
        ],
    }
    if args.phantom == "brain" and getattr(phantom, "brainweb_meta", None) is not None:
        meta = phantom.brainweb_meta
        note["brainweb_slice"] = {
            "slice_idx": meta.slice_idx,
            "axis": meta.axis,
            "plane": meta.plane,
            "subsample_inplane": meta.subsample,
            "source": meta.source,
        }
    # Record whether the MTR/MTsat numbers would survive the non-trivial gate.
    note["mtr_mtsat_nontrivial"] = {
        key: ratio_recovery_is_nontrivial(
            noise_model=comparisons[key]["noise"],
            reference=comparisons[key]["reference"],
            nmae=stats[key]["nmae"],
            r2=stats[key]["r2"],
            nmae_max=0.05,
            r2_min=0.9,
        )
        for key in ("MTR", "MTsat")
    }
    note["mtv_nontrivial"] = mtv_recovery_is_nontrivial(
        reference=comparisons["MTV"]["reference"],
        noise_model=comparisons["MTV"]["noise"],
        nmae=stats["MTV"]["nmae"],
        r2=stats["MTV"]["r2"],
        bias=stats["MTV"]["bias"],
        nmae_max=0.20,
        bias_abs_max=0.02,
    )
    coil_true = data.get("CoilGain_true")
    if coil_true is not None:
        coil_err = (
            np.asarray(mtv_out["CoilGain"], dtype=np.float64)
            - np.asarray(coil_true, dtype=np.float64)
        )[mask > 0]
        coil_row = masked_stats(mtv_out["CoilGain"], np.asarray(coil_true), mask)
        note["coil_gain"] = {
            "reference": "simulated_multiplicative_coil",
            "estimator": "degree2_polynomial_of_eroded_wm_m0_times_csf_median",
            "official_recovery_gate": False,
            "nmae": coil_row["nmae"],
            "bias": coil_row["bias"],
            "r2": coil_row["r2"],
            "error_p05": float(np.percentile(coil_err, 5)),
            "error_p95": float(np.percentile(coil_err, 95)),
            "note": (
                "Not an official recovery gate and not in the overview table. "
                "Full brain mask versus the simulated multiplicative coil. "
                "The estimator does not read that coil. Multiplying the "
                "white-matter polynomial by the CSF median removes the "
                "white-matter proton-density scale."
            ),
        }
    if brainweb_compartments is not None:
        sc_b = single_compartment_mask(brainweb_compartments) & (mask > 0)
        wm_b = (np.asarray(brainweb_compartments[0]["pd"]) > 0) & sc_b
        gm_b = (np.asarray(brainweb_compartments[1]["pd"]) > 0) & sc_b
        csf_b = (np.asarray(brainweb_compartments[2]["pd"]) > 0) & sc_b
        lit_b = literature_maps_on_single_compartment(brainweb_compartments)
    else:
        wm_b = (phantom.labels == 2) & (mask > 0)
        gm_b = (phantom.labels == 1) & (mask > 0)
        csf_b = (phantom.labels == 3) & (mask > 0)
        lit_b = {"F": phantom.F, "kr": phantom.kr}
    f_map = np.asarray(qmt_fit["F"], dtype=np.float64)
    kr_map = np.asarray(qmt_fit["kr"], dtype=np.float64)
    at_bound = (
        (f_map <= float(LB[0]) * 1.05)
        | (f_map >= float(UB[0]) * 0.99)
        | (kr_map <= float(LB[1]) * 1.05)
        | (kr_map >= float(UB[1]) * 0.99)
    )

    def _bound_frac(sel: np.ndarray) -> dict:
        n = int(np.count_nonzero(sel))
        if n == 0:
            return {"n_voxels": 0}
        ff = f_map[sel]
        kk = kr_map[sel]
        return {
            "n_voxels": n,
            "fraction_at_any_bound": float(np.count_nonzero(at_bound[sel]) / n),
            "fraction_F_at_lower_bound": float(np.mean(ff <= float(LB[0]) * 1.05)),
            "fraction_kr_at_upper_bound": float(np.mean(kk >= float(UB[1]) * 0.99)),
        }

    note["qmt_bound_hits"] = {
        "rule": (
            "F at or below 1.05 times the lower bound, or kr at or above "
            "0.99 times the upper bound, counted separately and together"
        ),
        "bounds_F": [float(LB[0]), float(UB[0])],
        "bounds_kr": [float(LB[1]), float(UB[1])],
        "official_recovery_gate": False,
        "WM": _bound_frac(wm_b),
        "GM": _bound_frac(gm_b),
        "CSF": _bound_frac(csf_b),
    }

    def _zero_ref_summary(est: np.ndarray, sel: np.ndarray) -> dict:
        """CSF design F and kr are 0, which masked_stats drops (it skips ref == 0)."""
        e = np.asarray(est, dtype=np.float64)[sel]
        e = e[np.isfinite(e)]
        if e.size == 0:
            return {"n_voxels": 0, "median": None, "mean": None, "mae": None}
        return {
            "n_voxels": int(e.size),
            "median": float(np.median(e)),
            "mean": float(np.mean(e)),
            "mae": float(np.mean(np.abs(e))),
        }

    # GM is in the figure. Official nmae stays WM-only (stats.qMT_*_WM).
    # GM R² is undefined because the reference is constant inside the mask.
    note["qmt_not_official"] = {
        "note": (
            "Single-compartment GM uses the same nmae as the official WM rows "
            "and is not an official gate. CSF design F and kr are 0, so those "
            "rows are median, mean, and mean absolute error, not nmae."
        ),
        "GM_F": masked_stats(qmt_fit["F"], lit_b["F"], gm_b.astype(np.float32)),
        "GM_kr": masked_stats(qmt_fit["kr"], lit_b["kr"], gm_b.astype(np.float32)),
        "CSF_F": _zero_ref_summary(qmt_fit["F"], csf_b),
        "CSF_kr": _zero_ref_summary(qmt_fit["kr"], csf_b),
    }
    metrics_path.write_text(json.dumps(note, indent=2) + "\n")

    contrast_keys = (
        "VFA",
        "VFA_FA",
        "VFA_TR",
        "MESE",
        "MESE_TE",
        "PDw",
        "T1w",
        "MTon",
        "MToff",
        "qMTdata",
    )
    np.savez_compressed(
        out / "contrasts.npz",
        **{k: np.asarray(data[k]) for k in contrast_keys if k in data},
    )

    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    wave = fig_dir / "sequence_waveform.png"
    schematic = fig_dir / "method_schematic.png"
    overview = fig_dir / "demo_overview.png"
    if args.phantom == "brain":
        shutil.copy2(OFFICIAL_HERO_WAVEFORM, wave)
        shutil.copy2(OFFICIAL_HERO_SCHEMATIC, schematic)
    if brainweb_compartments is not None:
        lit = literature_maps_on_single_compartment(brainweb_compartments)
        sc_mask_bool = single_compartment_mask(brainweb_compartments)
        mixed_mask_bool = mixed_compartment_mask(brainweb_compartments)
        wm_only = (np.asarray(brainweb_compartments[0]["pd"]) > 0) & sc_mask_bool
        full_brain = np.ones_like(sc_mask_bool, dtype=bool)
        save_map_comparison(
            fig_dir / "maps.png",
            [
                (t1, lit["T1"], "T1 [s]"),
                (t2, lit["T2"], "T2 [s]"),
                (pd_map, pd_ref, "PD (CSF=1)"),
                (mtr, mtr_ref, "MTR [%]"),
                (mtsat, mtsat_ref, "MTsat [%]"),
                (mtv_out["MTV"], mtv_ref, "MTV (PD-cal design)"),
            ],
            mask,
            compare_masks=[
                sc_mask_bool,
                sc_mask_bool,
                full_brain,
                sc_mask_bool,
                sc_mask_bool,
                full_brain,
            ],
            figure_caption=MAPS_FIGURE_CAPTION,
        )
        f_err_sc = np.abs(
            (qmt_fit["F"] - lit["F"])[sc_mask_bool & np.isfinite(lit["F"])]
        )
        f_error_clim = (
            float(np.percentile(f_err_sc, 99)) if f_err_sc.size else 0.04
        )
        f_error_clim = float(np.clip(f_error_clim, 0.025, 0.06))
        qmt_caption = QMT_FIGURE_CAPTION
        save_map_comparison(
            fig_dir / "qmt_maps.png",
            [
                (qmt_fit["F"], lit["F"], "qMT F"),
                (qmt_fit["kr"], lit["kr"], "qMT kr [1/s]"),
                (mtv_out["CoilGain"], data.get("CoilGain_true", mtv_out["CoilGain"]), "Coil gain"),
            ],
            mask,
            compare_masks=[sc_mask_bool, sc_mask_bool, full_brain],
            error_clims=[f_error_clim, 10.0, None],
            figure_caption=qmt_caption,
        )
        save_wta_boundary_diagnostic(
            fig_dir / "maps_wta_boundary_diagnostic.png",
            [
                (t1, phantom.T1, "T1 [s]"),
                (t2, phantom.T2, "T2 [s]"),
            ],
            mixed_mask_bool,
            mask,
        )
        save_compartment_geometry(
            fig_dir / "compartment_geometry.png",
            sc_mask_bool,
            mixed_mask_bool,
            mask,
        )
    else:
        backend = data["synthesis_meta"]["vfa_t2_backend"]
        if args.phantom != "brain":
            plot_sequence_waveform(wave)
            plot_method_schematic(schematic, vfa_t2_backend=backend)
        save_map_comparison(
            fig_dir / "maps.png",
            [
                (t1, phantom.T1, "T1 [s]"),
                (t2, phantom.T2, "T2 [s]"),
                (pd_map, pd_ref, "PD (CSF=1)"),
                (mtr, mtr_ref, "MTR [%]"),
                (mtsat, mtsat_ref, "MTsat [%]"),
                (mtv_out["MTV"], mtv_ref, "MTV"),
            ],
            mask,
        )
        save_map_comparison(
            fig_dir / "qmt_maps.png",
            [
                (qmt_fit["F"], phantom.F, "qMT F"),
                (qmt_fit["kr"], phantom.kr, "qMT kr [1/s]"),
                (mtv_out["CoilGain"], data.get("CoilGain_true", mtv_out["CoilGain"]), "Coil gain"),
            ],
            mask,
        )

    if args.phantom == "brain":
        meta = phantom.brainweb_meta
        plot_demo_overview(
            overview,
            wave,
            schematic,
            metrics_path,
            {"T1": t1, "MTR": mtr, "MTV": mtv_out["MTV"], "qMT_F": qmt_fit["F"]},
            mask,
            slice_label=(
                f"BrainWeb subj04 axial z={meta.slice_idx}, "
                f"in-plane subsample {meta.subsample}"
            ),
        )

    docs = ROOT / "docs" / "demo_outputs"
    if args.phantom == "circular" and not args.no_mrzero:
        docs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metrics_path, docs / "circular_metrics.json")
        for src, dest in (
            ("maps.png", "circular_maps.png"),
            ("qmt_maps.png", "circular_qmt_maps.png"),
        ):
            p = fig_dir / src
            if p.is_file():
                shutil.copy2(p, docs / dest)
    if args.phantom == "brain" and args.publish_docs:
        docs.mkdir(parents=True, exist_ok=True)
        for name in (
            "sequence_waveform.png",
            "method_schematic.png",
            "demo_overview.png",
            "maps.png",
            "qmt_maps.png",
        ):
            p = fig_dir / name
            if p.is_file():
                shutil.copy2(p, docs / name)
        shutil.copy2(metrics_path, docs / "metrics.json")

    np.savez_compressed(
        out / "fitted_maps.npz",
        T1=t1, T2=t2, PD=pd_map, MTR=mtr, MTsat=mtsat, MTV=mtv_out["MTV"],
        qMT_F=qmt_fit["F"], qMT_kr=qmt_fit["kr"], mask=mask,
    )
    print(f"Wrote {metrics_path}")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())