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

from auto_qmri.brainweb_phantom import build_digital_brain_phantom
from auto_qmri.demo_figures import plot_demo_overview, plot_method_schematic, plot_sequence_waveform
from auto_qmri.metrics import masked_stats
from auto_qmri.phantom import build_brain_phantom
from auto_qmri.qmrlab.mt_ratio import fit_mtr
from auto_qmri.qmrlab.mt_sat import fit_mtsat
from auto_qmri.qmrlab.mtv import fit_mtv
from auto_qmri.qmrlab.qmt_spgr import fit_qmt_spgr_map
from auto_qmri.qmrlab.t2_relaxometry import fit_t2_mese
from auto_qmri.qmrlab.vfa_t1 import fit_vfa_t1
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences
from auto_qmri.simulate_data import synthesize
from auto_qmri.viz import save_map_comparison


def _pd_reference(phantom) -> np.ndarray:
    csf = phantom.labels == 3
    if np.any(csf):
        return phantom.PD / float(np.mean(phantom.PD[csf]))
    return phantom.PD / float(np.mean(phantom.PD[phantom.mask > 0]))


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
    parser.add_argument("--qmt-step", type=int, default=None, help="Voxel stride for qmt_spgr fit")
    args = parser.parse_args()
    if args.qmt_step is None:
        args.qmt_step = 6 if args.phantom == "brain" else 1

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
    mtr = fit_mtr(data["MTon"], data["MToff"], mask=mask)
    mtsat, _ = fit_mtsat(
        data["MTon"], data["T1w"], data["PDw"],
        (6.0, 28e-3), (20.0, 18e-3), (6.0, 28e-3), mask=mask,
    )
    mtv_out = fit_mtv(t1, m0, mask)

    t_qmt = time.perf_counter()
    r1f_design = (1.0 / np.maximum(phantom.T1, 1e-6)).astype(np.float32)
    qmt_fit = fit_qmt_spgr_map(
        data["qMTdata"],
        t1,
        mask,
        model="SledPikeRP",
        step=args.qmt_step,
        labels=phantom.labels,
        csf_label=3,
        r1f_map=r1f_design,
    )
    print(f"qmt_spgr fit: {time.perf_counter() - t_qmt:.1f}s (step={args.qmt_step})")

    pd_map = mtv_out["PD_cal"]
    pd_ref = _pd_reference(phantom)

    data_nf = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=use_mrzero, rng=rng)
    mtsat_ref, _ = fit_mtsat(
        data_nf["MTon"], data_nf["T1w"], data_nf["PDw"],
        (6.0, 28e-3), (20.0, 18e-3), (6.0, 28e-3), mask=mask,
    )
    mtr_ref = fit_mtr(data_nf["MTon"], data_nf["MToff"], mask=mask)
    t1_nf, m0_nf = fit_vfa_t1(data_nf["VFA"], data_nf["VFA_FA"], float(data_nf["VFA_TR"]), mask=mask)
    mtv_ref = fit_mtv(t1_nf, m0_nf, mask)["MTV"]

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
    note = {
        "phantom": args.phantom,
        "use_mrzero_vfa_t2": use_mrzero,
        "synthesis": data.get("synthesis_meta"),
        "metrics_note": (
            "T1/T2/PD/qMT_F/kr compare to phantom design maps; MTR/MTsat compare to noise-free "
            "MPM references from the same forward model. Internal consistency only, not "
            "independent physical validation."
        ),
        "stats": stats,
        "qmrlab_models": [
            "vfa_t1", "MESE T2", "mt_ratio", "mt_sat", "mtv", "qmt_spgr SledPikeRP",
        ],
    }
    metrics_path.write_text(json.dumps(note, indent=2))

    fig_dir = out / "figures"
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
        wave = fig_dir / "sequence_waveform.png"
        schematic = fig_dir / "method_schematic.png"
        overview = fig_dir / "demo_overview.png"
        plot_sequence_waveform(wave)
        plot_method_schematic(schematic)
        plot_demo_overview(
            overview,
            wave,
            schematic,
            metrics_path,
            {"T1": t1, "MTR": mtr, "MTV": mtv_out["MTV"], "qMT_F": qmt_fit["F"]},
            mask,
        )

    docs = ROOT / "docs" / "demo_outputs"
    if args.phantom == "circular" and not args.no_mrzero:
        docs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metrics_path, docs / "circular_metrics.json")
    if args.phantom == "brain":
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