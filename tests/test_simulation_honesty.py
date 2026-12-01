"""MRzero VFA/T2 must differ from analytic and recover phantom maps on circular demo."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from auto_qmri.phantom import build_brain_phantom
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences
from auto_qmri.simulate_data import synthesize

# Circular 32×32 phantom, seed 42 — internal consistency vs phantom maps (MRzero default path).
RECOVERY_THRESHOLDS = {
    "T1": {"nmae_max": 0.22, "r2_min": 0.65},
    "T2": {"nmae_max": 0.08, "r2_min": 0.95},
    "MTV": {"nmae_max": 0.45, "bias_abs_max": 0.15},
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

    out_ana = root / "output_honesty_analytic"
    subprocess.run(
        cmd + ["--no-mrzero", "--out", str(out_ana)],
        check=True,
        cwd=root,
        timeout=120,
    )
    metrics_ana = json.loads((out_ana / "metrics.json").read_text())
    assert metrics_ana["stats"]["T1"]["nmae"] < 0.05
    assert metrics["stats"]["T1"]["nmae"] > metrics_ana["stats"]["T1"]["nmae"]
    assert not np.allclose(
        np.load(out / "fitted_maps.npz")["T1"],
        np.load(out_ana / "fitted_maps.npz")["T1"],
    )