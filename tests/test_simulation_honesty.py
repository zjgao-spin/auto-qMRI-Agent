"""MRzero path must recover maps and reject checkerboard / mis-localized fits."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from auto_qmri.phantom import build_brain_phantom
from auto_qmri.qmrlab.mt_ratio import fit_mtr
from auto_qmri.qmrlab.qmt_spgr import fit_qmt_spgr_map
from auto_qmri.qmrlab.vfa_t1 import fit_vfa_t1
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences
from auto_qmri.simulate_data import synthesize

RECOVERY_THRESHOLDS = {
    "T1": {"nmae_max": 0.22, "r2_min": 0.65},
    "T2": {"nmae_max": 0.08, "r2_min": 0.95},
    "MTR": {"nmae_max": 0.05, "r2_min": 0.9},
    "MTsat": {"nmae_max": 0.05, "r2_min": 0.9},
    "MTV": {"nmae_max": 0.85, "bias_abs_max": 0.2},
    "qMT_F_WM": {"nmae_max": 0.55},
}


def test_mrzero_vfa_mese_differs_from_analytic():
    phantom = build_brain_phantom(32, 32)
    seq_dir = Path("/tmp/auto_qmri_honesty_seq")
    build_demo_sequences(seq_dir)
    rng = np.random.default_rng(0)
    mr = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=True, rng=rng)
    ana = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=False, rng=rng)
    assert mr["synthesis_meta"]["vfa_t2_backend"] == "mrzero_isochromat"
    assert ana["synthesis_meta"]["vfa_t2_backend"] == "analytic_spgr_and_se"
    assert not np.allclose(mr["VFA"], ana["VFA"])
    assert not np.allclose(mr["MESE"], ana["MESE"])


def _mtr_compartment_contrast(mtr: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    wm = np.median(mtr[(labels == 2) & (mask > 0)])
    csf = np.median(mtr[(labels == 3) & (mask > 0)])
    return float(abs(wm - csf))


def test_mrzero_default_run_phantom_recovery():
    root = Path(__file__).resolve().parents[1]
    out = root / "output_honesty_test"
    cmd = [
        sys.executable,
        str(root / "scripts" / "run_demo.py"),
        "--out",
        str(out),
        "--phantom",
        "circular",
        "--seed",
        "42",
    ]
    subprocess.run(cmd, check=True, cwd=root, timeout=300)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["use_mrzero_vfa_t2"] is True
    stats = metrics["stats"]
    for key, bounds in RECOVERY_THRESHOLDS.items():
        row = stats[key]
        assert row["nmae"] <= bounds["nmae_max"], f"{key} nmae={row['nmae']}"
        if "r2_min" in bounds:
            assert row["r2"] >= bounds["r2_min"], f"{key} r2={row['r2']}"
        if "bias_abs_max" in bounds:
            assert abs(row["bias"]) <= bounds["bias_abs_max"], f"{key} bias={row['bias']}"

    maps = np.load(out / "fitted_maps.npz")
    phantom = build_brain_phantom(32, 32)
    mtr = maps["MTR"]
    labels = phantom.labels
    mask = maps["mask"]

    wm_std = float(np.std(mtr[(labels == 2) & (mask > 0)]))
    assert wm_std < 0.15, f"MTR WM spatial std too high (checkerboard): {wm_std}"
    assert _mtr_compartment_contrast(mtr, labels, mask) > 0.05

    qf = maps["qMT_F"]
    wm_f = float(np.median(qf[(labels == 2) & (mask > 0)]))
    csf_f = float(np.median(qf[(labels == 3) & (mask > 0)]))
    assert csf_f < 0.02, f"qMT F should be ~0 in CSF, got {csf_f}"
    assert wm_f > 0.08, f"qMT F should be elevated in WM, got {wm_f}"
    vent = (labels == 3) & (mask > 0)
    core = (labels == 2) & (mask > 0)
    assert float(np.median(qf[vent])) < float(np.percentile(qf[core], 25)), "qMT F mis-localized to CSF"

    out_ana = root / "output_honesty_analytic"
    subprocess.run(cmd + ["--no-mrzero", "--out", str(out_ana)], check=True, cwd=root, timeout=120)
    metrics_ana = json.loads((out_ana / "metrics.json").read_text())
    assert metrics_ana["stats"]["T1"]["nmae"] < 0.05
    assert stats["T1"]["nmae"] > metrics_ana["stats"]["T1"]["nmae"]
    assert not np.allclose(maps["T1"], np.load(out_ana / "fitted_maps.npz")["T1"])


def test_checkerboard_mtr_would_fail_recovery():
    """Independent noise on MToff/MTon destroys compartment contrast — must not pass."""
    phantom = build_brain_phantom(32, 32)
    seq_dir = Path("/tmp/auto_qmri_bad_mtr")
    build_demo_sequences(seq_dir)
    d = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=True, rng=np.random.default_rng(1))
    rng = np.random.default_rng(99)
    mton = d["MTon"] * (1 + 0.15 * rng.standard_normal(d["MTon"].shape)).astype(np.float32)
    mtoff = d["MToff"] * (1 + 0.15 * rng.standard_normal(d["MToff"].shape)).astype(np.float32)
    mtr = fit_mtr(mton, mtoff, phantom.mask)
    wm_std = float(np.std(mtr[(phantom.labels == 2) & (phantom.mask > 0)]))
    assert wm_std > 0.3