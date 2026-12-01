#!/usr/bin/env python3
"""End-to-end quantitative MRI demo (classic models, shared brain phantom)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_qmri.metrics import masked_stats
from auto_qmri.phantom import build_brain_phantom
from auto_qmri.qmrlab.mt_ratio import fit_mtr
from auto_qmri.qmrlab.mt_sat import fit_mtsat
from auto_qmri.qmrlab.mtv import fit_mtv_simple
from auto_qmri.qmrlab.t2_relaxometry import fit_t2_mese
from auto_qmri.qmrlab.vfa_t1 import fit_vfa_t1
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences
from auto_qmri.simulate_data import synthesize
from auto_qmri.viz import save_map_comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mrzero", action="store_true", help="Skip MRzero (faster smoke test)")
    args = parser.parse_args()
    np.random.seed(args.seed)

    out = args.out
    seq_dir = out / "sequences"
    build_demo_sequences(seq_dir)
    phantom = build_brain_phantom(32, 32)
    data = synthesize(phantom, seq_dir, snr=100.0, use_mrzero=not args.no_mrzero)

    mask = phantom.mask
    t1, m0 = fit_vfa_t1(data["VFA"], data["VFA_FA"], float(data["VFA_TR"]), mask=mask)
    t2 = fit_t2_mese(data["MESE"], data["MESE_TE"], mask=mask)
    mtr = fit_mtr(data["MTon"], data["MToff"], mask=mask)
    mtsat, r1 = fit_mtsat(
        data["MTon"],
        data["T1w"],
        data["PDw"],
        (6.0, 28e-3),
        (20.0, 18e-3),
        (6.0, 28e-3),
        mask=mask,
    )
    mtv_out = fit_mtv_simple(t1, m0, mask)

    # PD map: CSF-calibrated M0 from mtv step
    pd_map = mtv_out["PD_cal"]

    data_nf = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=not args.no_mrzero)
    mtsat_ref, _ = fit_mtsat(
        data_nf["MTon"], data_nf["T1w"], data_nf["PDw"],
        (6.0, 28e-3), (20.0, 18e-3), (6.0, 28e-3), mask=mask,
    )
    mtr_ref = fit_mtr(data_nf["MTon"], data_nf["MToff"], mask=mask)

    pd_ref = phantom.PD / np.mean(phantom.PD[phantom.labels == 3])

    stats = {
        "T1": masked_stats(t1, phantom.T1, mask),
        "T2": masked_stats(t2, phantom.T2, mask),
        "PD": masked_stats(pd_map, pd_ref, mask),
        "MTR": masked_stats(mtr, mtr_ref, mask),
        "MTsat": masked_stats(mtsat, mtsat_ref, mask),
        "MTV": masked_stats(mtv_out["MTV"], phantom.MTV, mask),
    }

    metrics_path = out / "metrics.json"
    note = {
        "stats": stats,
        "note": "MTsat has no absolute ground truth in this phantom; MTR ref is noise-free ratio.",
        "qmrlab_models": ["vfa_t1", "mt_ratio", "mt_sat", "mtv (simplified)", "MESE T2"],
        "next_increments": ["full qmt_spgr", "mtv k-means + spline coil", "ihMT"],
    }
    metrics_path.write_text(json.dumps(note, indent=2))

    save_map_comparison(
        out / "figures" / "maps.png",
        [
            (t1, phantom.T1, "T1 [s]"),
            (t2, phantom.T2, "T2 [s]"),
            (pd_map, pd_ref, "PD (CSF=1)"),
            (mtr, mtr_ref, "MTR [%]"),
            (mtsat, mtsat_ref, "MTsat [%]"),
            (mtv_out["MTV"], phantom.MTV, "MTV"),
        ],
        mask,
    )

    np.savez_compressed(
        out / "fitted_maps.npz",
        T1=t1, T2=t2, PD=pd_map, MTR=mtr, MTsat=mtsat, MTV=mtv_out["MTV"], mask=mask,
    )
    print(f"Wrote {metrics_path}")
    print(f"Wrote {out / 'figures' / 'maps.png'}")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())