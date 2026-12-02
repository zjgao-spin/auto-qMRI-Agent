"""BrainWeb hero quantitative path: partial-volume synthesis and split metrics."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from auto_qmri.brainweb_phantom import (
    build_digital_brain_phantom,
    literature_maps_on_single_compartment,
    single_compartment_mask,
)
from auto_qmri.metrics import masked_stats
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences
from auto_qmri.simulate_data import synthesize

ROOT = Path(__file__).resolve().parents[1]


def test_single_compartment_vfa_unchanged_under_compartment_sum():
    """One channel above 0.01: compartment sum equals the old analytic map path."""
    phantom = build_digital_brain_phantom()
    compartments = phantom.brainweb_compartments  # type: ignore[attr-defined]
    sc = single_compartment_mask(compartments)
    seq_dir = Path("/tmp/auto_qmri_pv_seq")
    build_demo_sequences(seq_dir)
    rng = np.random.default_rng(42)
    pv = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=False, rng=rng)
    assert pv["synthesis_meta"]["brainweb_signal_model"] == "non_exchange_compartment_sum"
    paint = build_digital_brain_phantom()
    del paint.brainweb_compartments  # type: ignore[attr-defined]
    wta = synthesize(paint, seq_dir, snr=1e9, use_mrzero=False, rng=np.random.default_rng(42))
    not_mixed = sc
    for key in ("VFA", "MESE"):
        diff = np.abs(pv[key][not_mixed, ...] - wta[key][not_mixed, ...])
        assert float(np.max(diff)) < 1e-6, key
    for key in ("PDw", "MTon", "MToff"):
        diff = np.abs(pv[key][not_mixed] - wta[key][not_mixed])
        assert float(np.max(diff)) < 1e-6, key


def test_metrics_report_single_and_mixed_separately():
    out = Path("/tmp/aqmri_pv_metrics_test")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_demo.py"),
        "--phantom",
        "brain",
        "--seed",
        "42",
        "--out",
        str(out),
        "--qmt-step",
        "1",
    ]
    env = {**dict(__import__("os").environ), "PYTHONPATH": str(ROOT)}
    subprocess.run(cmd, check=True, cwd=ROOT, timeout=900, env=env)
    note = json.loads((out / "metrics.json").read_text())
    br = note["brainweb_recovery"]
    assert br["official_signal"] == "non_exchange_analytic_compartment_sum"
    assert br["single_compartment_voxels"] > 4000
    mixed = br["mixed_voxel_boundary"]
    assert mixed["n_voxels"] > 1000
    assert "not official recovery nmae" in mixed["note"]
    phantom = build_digital_brain_phantom()
    maps = np.load(out / "fitted_maps.npz")
    sc_mask = single_compartment_mask(phantom.brainweb_compartments).astype(np.float32)  # type: ignore[attr-defined]
    lit = literature_maps_on_single_compartment(phantom.brainweb_compartments)  # type: ignore[attr-defined]
    t1_sc = masked_stats(maps["T1"], lit["T1"], sc_mask)
    assert t1_sc["nmae"] == note["stats"]["T1"]["nmae"]