"""MRzero path must recover maps and reject checkerboard / mis-localized fits."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from auto_qmri.brainweb_phantom import build_digital_brain_phantom, load_brainweb_slice, two_pool_at_voxel
from auto_qmri.demo_figures import (
    format_r2,
    plot_method_schematic,
    plot_sequence_waveform,
    schematic_box_text,
)
from auto_qmri.metrics import masked_stats, mtv_recovery_is_nontrivial, ratio_recovery_is_nontrivial
from auto_qmri.phantom import build_brain_phantom, csf_pd_scale
from auto_qmri.qmrlab.mt_ratio import fit_mtr
from auto_qmri.qmrlab.mtv import fit_mtv
from auto_qmri.qmrlab.qmt_spgr import fit_qmt_spgr_map, fit_qmt_spgr_map_ablation_design_r1_csf_clamp
from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve
from auto_qmri.qmrlab.vfa_t1 import fit_vfa_t1
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences, spoiled_gre
from auto_qmri.simulate_data import synthesize

RECOVERY_THRESHOLDS = {
    # MRzero T1 must sit with the analytic fit (about 0.01–0.05), not the old ~0.20 residual.
    "T1": {"nmae_max": 0.05, "r2_min": 0.90, "bias_abs_max": 0.08},
    "T2": {"nmae_max": 0.08, "r2_min": 0.95},
    "MTR": {"nmae_max": 0.05, "r2_min": 0.9},
    "MTsat": {"nmae_max": 0.05, "r2_min": 0.9},
    # Design MTV (1 − PD after the shared CSF median), not the noiseless self-reference.
    # That self-copy is about 0.04 nmae and is rejected by mtv_recovery_is_nontrivial
    # even though it would pass a numeric cap. On this disk the design-referenced
    # nmae stays near 0.16 because MTV is a small 1 − PD. 0.20 is the regression
    # guard for that comparison. It was not loosened. Bias stays at 0.02.
    "MTV": {"nmae_max": 0.20, "bias_abs_max": 0.02},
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

    wm_vals = mtr[(labels == 2) & (mask > 0)]
    wm_std = float(np.std(wm_vals))
    # fit_mtr is in percent. At SNR 250, WM scatter is a fraction of a point
    # (~0.2 on a ~37 WM value). A checkerboard is many points (see the paired test).
    assert wm_std < 1.0, f"MTR WM spatial std too high (checkerboard): {wm_std}"
    assert _mtr_compartment_contrast(mtr, labels, mask) > 0.05

    assert metrics["comparisons"]["qMT"]["r1f"] == "vfa"
    assert metrics["comparisons"]["qMT"]["csf_clamp"] is False
    assert metrics["comparisons"]["MTR"]["reference"] == "design_twopool"
    assert metrics["comparisons"]["MTR"]["noise"] == "partially_correlated"
    assert metrics["comparisons"]["MTV"]["reference"] == "phantom_design"
    assert metrics["comparisons"]["MTV"]["noise"] == "independent"
    assert metrics["comparisons"]["MTV"]["csf_statistic"] == "median"
    assert metrics["comparisons"]["PD"]["csf_statistic"] == "median"
    assert "not a noiseless self-reference" in metrics["metrics_note"]
    assert "csf_pd_scale" in metrics["metrics_note"]
    assert metrics["mtv_nontrivial"] is True
    recomputed_mtv = masked_stats(maps["MTV"], phantom.MTV, mask)
    for key in ("nmae", "bias", "r2"):
        assert abs(float(recomputed_mtv[key]) - float(stats["MTV"][key])) < 1e-9, key
    mtv_bounds = RECOVERY_THRESHOLDS["MTV"]
    assert mtv_recovery_is_nontrivial(
        reference=metrics["comparisons"]["MTV"]["reference"],
        noise_model=metrics["comparisons"]["MTV"]["noise"],
        nmae=stats["MTV"]["nmae"],
        r2=stats["MTV"]["r2"],
        bias=stats["MTV"]["bias"],
        nmae_max=mtv_bounds["nmae_max"],
        bias_abs_max=mtv_bounds["bias_abs_max"],
    ), stats["MTV"]
    for key in ("MTR", "MTsat"):
        row = stats[key]
        assert ratio_recovery_is_nontrivial(
            noise_model=metrics["comparisons"][key]["noise"],
            reference=metrics["comparisons"][key]["reference"],
            nmae=row["nmae"],
            r2=row["r2"],
            nmae_max=RECOVERY_THRESHOLDS[key]["nmae_max"],
            r2_min=RECOVERY_THRESHOLDS[key]["r2_min"],
        ), f"{key} failed the non-trivial ratio gate: {row}"

    qf = maps["qMT_F"]
    wm_f = float(np.median(qf[(labels == 2) & (mask > 0)]))
    csf_f = float(np.median(qf[(labels == 3) & (mask > 0)]))
    # No CSF clamp: a high fitted F in CSF fails this test.
    assert csf_f < 0.02, f"qMT F should be ~0 in CSF without a clamp, got {csf_f}"
    assert wm_f > 0.08, f"qMT F should be elevated in WM, got {wm_f}"
    vent = (labels == 3) & (mask > 0)
    core = (labels == 2) & (mask > 0)
    assert float(np.median(qf[vent])) < float(np.percentile(qf[core], 25)), "qMT F mis-localized to CSF"

    out_ana = root / "output_honesty_analytic"
    subprocess.run(cmd + ["--no-mrzero", "--out", str(out_ana)], check=True, cwd=root, timeout=120)
    metrics_ana = json.loads((out_ana / "metrics.json").read_text())
    assert metrics_ana["stats"]["T1"]["nmae"] < 0.05
    # Both paths recover T1 to about 0.01 after the TR fix. They must still differ.
    assert not np.allclose(maps["T1"], np.load(out_ana / "fitted_maps.npz")["T1"])


def test_mtv_self_copy_fails_gate_and_design_reference_holds():
    """Copying the fit onto a noiseless rerun looks good and must not pass."""
    phantom = build_brain_phantom(32, 32)
    seq_dir = Path("/tmp/auto_qmri_mtv_gate")
    build_demo_sequences(seq_dir)
    noisy = synthesize(phantom, seq_dir, snr=250.0, use_mrzero=False, rng=np.random.default_rng(42))
    clean = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=False, rng=np.random.default_rng(42))
    t1, m0 = fit_vfa_t1(noisy["VFA"], noisy["VFA_FA"], float(noisy["VFA_TR"]), mask=phantom.mask)
    t1c, m0c = fit_vfa_t1(clean["VFA"], clean["VFA_FA"], float(clean["VFA_TR"]), mask=phantom.mask)
    mtv = fit_mtv(t1, m0, phantom.mask)["MTV"]
    mtv_clean = fit_mtv(t1c, m0c, phantom.mask)["MTV"]
    self_stats = masked_stats(mtv, mtv_clean, phantom.mask)
    design_stats = masked_stats(mtv, phantom.MTV, phantom.mask)
    # The old self-reference cap was 0.12. This copy still beats it, and is rejected.
    # The quadratic's coefficients move a little between the noisy and noiseless
    # M0, so this self-copy R² is about 0.89 rather than above 0.9. It is still
    # the easy comparison. The recovery gate below is unchanged.
    assert self_stats["nmae"] < 0.12
    assert self_stats["r2"] > 0.85
    assert design_stats["nmae"] > self_stats["nmae"]
    bounds = RECOVERY_THRESHOLDS["MTV"]
    assert mtv_recovery_is_nontrivial(
        reference="noiseless_self",
        noise_model="independent",
        nmae=self_stats["nmae"],
        r2=self_stats["r2"],
        bias=self_stats["bias"],
        nmae_max=bounds["nmae_max"],
        bias_abs_max=bounds["bias_abs_max"],
    ) is False
    assert mtv_recovery_is_nontrivial(
        reference="phantom_design",
        noise_model="noiseless",
        nmae=0.0,
        r2=1.0,
        bias=0.0,
        nmae_max=bounds["nmae_max"],
        bias_abs_max=bounds["bias_abs_max"],
    ) is False
    assert mtv_recovery_is_nontrivial(
        reference="phantom_design",
        noise_model="independent",
        nmae=design_stats["nmae"],
        r2=design_stats["r2"],
        bias=design_stats["bias"],
        nmae_max=bounds["nmae_max"],
        bias_abs_max=bounds["bias_abs_max"],
    ) is True
    bad = np.full_like(phantom.MTV, 0.5)
    bad_stats = masked_stats(bad, phantom.MTV, phantom.mask)
    assert bad_stats["nmae"] > bounds["nmae_max"]
    assert mtv_recovery_is_nontrivial(
        reference="phantom_design",
        noise_model="independent",
        nmae=bad_stats["nmae"],
        r2=bad_stats["r2"],
        bias=bad_stats["bias"],
        nmae_max=bounds["nmae_max"],
        bias_abs_max=bounds["bias_abs_max"],
    ) is False


def test_wm_r1_line_is_singular_on_these_phantoms():
    """WM is one T1, so the Mezer slope is not identified inside white matter."""
    for phantom in (build_brain_phantom(32, 32), build_digital_brain_phantom()):
        wm = phantom.labels == 2
        r1 = 1.0 / phantom.T1[wm]
        assert float(np.ptp(r1)) < 1e-4
        design = np.column_stack([np.ones(r1.size), r1])
        assert np.linalg.matrix_rank(design, tol=1e-5) == 1
        both = (phantom.labels == 1) | wm
        r1_both = 1.0 / phantom.T1[both]
        pooled = np.column_stack([np.ones(r1_both.size), r1_both])
        assert np.linalg.matrix_rank(pooled, tol=1e-5) == 2


def test_cancelling_shared_scale_fails_ratio_gate():
    """Noiseless self-copy under one shared scale looks perfect and must not pass."""
    phantom = build_brain_phantom(32, 32)
    seq_dir = Path("/tmp/auto_qmri_cancel_mtr")
    build_demo_sequences(seq_dir)
    d = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=False, rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    scale = np.maximum(1.0 + 0.2 * rng.standard_normal(d["MTon"].shape), 0.25).astype(np.float32)
    noisy = fit_mtr(d["MTon"] * scale, d["MToff"] * scale, phantom.mask)
    clean = fit_mtr(d["MTon"], d["MToff"], phantom.mask)
    stats = masked_stats(noisy, clean, phantom.mask)
    assert stats["r2"] > 0.99
    assert stats["nmae"] < 0.05
    assert ratio_recovery_is_nontrivial(
        noise_model="correlated_multiplicative",
        reference="same_pipeline_noiseless",
        nmae=stats["nmae"],
        r2=stats["r2"],
        nmae_max=0.05,
        r2_min=0.9,
    ) is False


def test_qmt_csf_is_fitted_not_clamped():
    phantom = build_brain_phantom(16, 16)
    y, x = (int(v) for v in np.argwhere(phantom.labels == 2)[0])
    mt = two_pool_at_voxel(phantom, y, x)
    angles, offsets = default_qmt_protocol()
    curve = spgr_srp_curve(mt.F, mt.kr, mt.R1f, mt.R1r, mt.T2f, 1.3e-5, angles, offsets)
    vol = np.zeros((4, 4, curve.size), dtype=np.float32)
    vol[1, 1] = curve
    labels = np.zeros((4, 4), dtype=np.int8)
    labels[1, 1] = 3  # call it CSF; the curve is still WM
    t1 = np.full((4, 4), 1.0, dtype=np.float32)
    mask = np.zeros((4, 4), dtype=np.float32)
    mask[1, 1] = 1
    fitted = fit_qmt_spgr_map(vol, t1, mask, labels=labels, clamp_csf=False, r1f_map=np.full_like(t1, mt.R1f))
    assert fitted["F"][1, 1] > 0.08, "default fit must not zero a CSF-labeled voxel"
    ablation = fit_qmt_spgr_map_ablation_design_r1_csf_clamp(
        vol, t1, mask, design_r1f=np.full_like(t1, mt.R1f), labels=labels, csf_label=3,
    )
    assert ablation["F"][1, 1] == 0.0

    y, x = (int(v) for v in np.argwhere(phantom.labels == 3)[0])
    csf = two_pool_at_voxel(phantom, y, x)
    csf_curve = spgr_srp_curve(csf.F, csf.kr, csf.R1f, csf.R1r, csf.T2f, 1.3e-5, angles, offsets)
    vol[1, 1] = csf_curve
    t1[1, 1] = 1.0 / csf.R1f
    fitted_csf = fit_qmt_spgr_map(
        vol, t1, mask, clamp_csf=False, r1f_map=np.full_like(t1, csf.R1f),
    )
    assert fitted_csf["F"][1, 1] < 0.02, fitted_csf["F"][1, 1]


def test_mrzero_gre_matches_ernst_times_t2_weight():
    """The single-isochromat GRE is the Ernst signal times exp(-t/T2) at the ADC."""
    from auto_qmri.mrzero_sim import GRE_SAMPLE_TIME_S, simulate_spgr_scalar
    from auto_qmri.twopool import spgr_steady_mz

    fa, tr, t1, t2, pd = 20.0, 15e-3, 1.0, 0.08, 1.0
    signal = simulate_spgr_scalar(fa, tr, 4e-3, pd, t1, t2)
    ernst = pd * np.sin(np.deg2rad(fa)) * spgr_steady_mz(t1, tr, np.deg2rad(fa))
    expected = ernst * np.exp(-GRE_SAMPLE_TIME_S / t2)
    assert abs(signal / expected - 1.0) < 0.01


def test_spoiled_gre_duration_matches_requested_tr():
    n_tr = 12
    tr = 15e-3
    seq = spoiled_gre(20.0, tr, 4e-3, n_tr=n_tr, steady_state=True)
    duration = float(seq.duration()[0])
    assert abs(duration / n_tr - tr) < 2e-4, duration / n_tr


def test_waveform_figure_contains_the_sequence():
    import matplotlib.pyplot as plt

    path = Path("/tmp/auto_qmri_waveform.png")
    plot_sequence_waveform(path)
    img = plt.imread(path)
    assert img.shape[0] >= 300, img.shape
    assert img.shape[1] >= 400, img.shape


def test_overview_r2_does_not_round_to_a_perfect_score():
    """0.999559 printed to three decimals is 1.000. The figure must not do that."""
    exact = 0.9995591041910831
    assert f"{exact:.3f}" == "1.000"
    printed = format_r2(exact)
    assert printed == "0.9996"
    assert printed != "1.000"
    assert format_r2(float("nan")) == "nan"
    assert format_r2(0.9980393027110321) == "0.9980"


def test_design_and_fit_share_the_csf_median():
    """Design MTV/PD and fit_mtv summarize CSF with one median, not the mean."""
    brain = build_digital_brain_phantom()
    csf = brain.PD[brain.labels == 3]
    scale = csf_pd_scale(csf)
    assert scale == float(np.median(csf))
    # Partial-volume tail: the mean sits below the pure-CSF mode.
    assert float(np.mean(csf)) < scale - 0.04
    assert float(np.mean(csf < 0.95)) > 0.1
    brain_mask = brain.mask > 0
    design_pd = np.zeros_like(brain.PD)
    design_pd[brain_mask] = brain.PD[brain_mask] / scale
    design_mtv = np.zeros_like(brain.PD)
    design_mtv[brain_mask] = 1.0 - design_pd[brain_mask]
    assert np.allclose(brain.MTV, design_mtv)
    # The old mean scale is a different reference. Do not silently keep it.
    mean_scale = float(np.mean(csf))
    mean_mtv = np.zeros_like(brain.PD)
    mean_mtv[brain_mask] = 1.0 - brain.PD[brain_mask] / mean_scale
    assert not np.allclose(brain.MTV, mean_mtv)

    disk = build_brain_phantom(32, 32)
    disk_csf = disk.PD[disk.labels == 3]
    assert abs(float(np.mean(disk_csf)) - float(np.median(disk_csf))) < 1e-12
    assert abs(csf_pd_scale(disk_csf) - 1.0) < 1e-12
    disk_mask = disk.mask > 0
    disk_mtv = np.zeros_like(disk.PD)
    disk_mtv[disk_mask] = 1.0 - disk.PD[disk_mask] / csf_pd_scale(disk_csf)
    assert np.allclose(disk.MTV, disk_mtv)

    # Fit calibration: a low tail must not move the CSF median off 1.
    # Two parenchyma T1s so the GM/WM split is identified.
    t1 = np.full((8, 8), 1.6, dtype=np.float32)
    m0 = np.full((8, 8), 0.80, dtype=np.float32)
    mask = np.ones((8, 8), dtype=np.float32)
    t1[:, 4:] = 1.0
    m0[:, 4:] = 0.70
    t1[:, 0] = 4.0
    m0[:, 0] = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.15], dtype=np.float32)
    fitted = fit_mtv(t1, m0, mask)
    csf_pd = fitted["PD_cal"][:, 0]
    assert abs(float(np.median(csf_pd)) - 1.0) < 1e-5
    assert float(np.mean(csf_pd)) < 0.9


def test_quadratic_receive_field_removes_constant_wm_pd():
    """A quadratic coil times constant WM PD must not be reported at the PD scale.

    The fitter sees only T1 and M0. It does not read the coil array.
    """
    ny = nx = 48
    yy, xx = np.mgrid[0:ny, 0:nx]
    y = (yy - (ny - 1) / 2.0) / ny
    x = (xx - (nx - 1) / 2.0) / nx
    coil = 1.05 + 0.08 * y + 0.04 * x - 0.15 * y**2 + 0.05 * x**2
    assert float(coil.min()) > 0.5
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    brain = (yy - cy) ** 2 / (ny * 0.42) ** 2 + (xx - cx) ** 2 / (nx * 0.38) ** 2 <= 1.0
    wm = (yy - cy) ** 2 / (ny * 0.22) ** 2 + (xx - cx) ** 2 / (nx * 0.20) ** 2 <= 1.0
    csf = ((yy - (cy + 1)) ** 2 / 9.0 + (xx - (cx - 8)) ** 2 / 16.0) <= 1.0
    csf |= ((yy - (cy + 1)) ** 2 / 9.0 + (xx - (cx + 8)) ** 2 / 16.0) <= 1.0
    csf &= brain & ~wm
    wm &= brain
    gm = brain & ~wm & ~csf
    t1 = np.zeros((ny, nx), dtype=np.float32)
    m0 = np.zeros((ny, nx), dtype=np.float32)
    pd = np.zeros((ny, nx), dtype=np.float32)
    t1[gm], m0[gm], pd[gm] = 1.6, (0.75 * coil[gm]).astype(np.float32), 0.75
    t1[wm], m0[wm], pd[wm] = 1.0, (0.60 * coil[wm]).astype(np.float32), 0.60
    t1[csf], m0[csf], pd[csf] = 4.0, coil[csf].astype(np.float32), 1.0
    mask = brain.astype(np.float32)
    fitted = fit_mtv(t1, m0, mask)
    csf_fit = fitted["CSF"].astype(bool)
    assert abs(float(np.median(fitted["PD_cal"][csf_fit])) - 1.0) < 1e-4
    coil_stats = masked_stats(fitted["CoilGain"], coil.astype(np.float32), mask)
    assert coil_stats["nmae"] < 0.02, coil_stats
    assert abs(coil_stats["bias"]) < 0.02, coil_stats
    pd_stats = masked_stats(fitted["PD_cal"], pd, mask)
    assert pd_stats["nmae"] < 0.02, pd_stats


def test_schematic_text_matches_backend():
    analytic = " ".join(schematic_box_text("analytic_spgr_and_se"))
    assert "Analytic spoiled GRE" in analytic
    assert "mono-exponential SE" in analytic
    assert "Sled–Pike RP" in analytic
    assert "MRzero isochromat" not in analytic
    mrzero = " ".join(schematic_box_text("mrzero_isochromat"))
    assert "MRzero isochromat GRE" in mrzero
    assert "Sled–Pike RP" in mrzero
    path = Path("/tmp/auto_qmri_schematic.png")
    plot_method_schematic(path, vfa_t2_backend="analytic_spgr_and_se")
    assert path.is_file() and path.stat().st_size > 5_000


def test_qmt_protocol_recovers_brainweb_wm_exchange():
    """Two-power qMT cannot separate kr. The 15-prep protocol has to, with R1r fixed at 1/s."""
    angles, offsets = default_qmt_protocol()
    assert angles.size == 15
    assert set(np.round(angles).astype(int).tolist()) == {142, 426, 1000}
    assert set(np.round(offsets).astype(int).tolist()) == {443, 1088, 2732, 6862, 17235}
    # Single-compartment forward model: T2f = 0.03, T2r = 1.3e-5, R1r = 1.
    # The fit uses that same fixed R1r, not R1r = R1f.
    curve = spgr_srp_curve(0.15, 25.0, 0.9, 1.0, 0.03, 1.3e-5, angles, offsets)
    vol = np.zeros((1, 1, curve.size), dtype=np.float32)
    vol[0, 0] = curve.astype(np.float32)
    t1 = np.array([[1.0 / 0.9]], dtype=np.float32)
    mask = np.ones((1, 1), dtype=np.float32)
    r1 = np.array([[0.9]], dtype=np.float32)
    fit = fit_qmt_spgr_map(vol, t1, mask, r1f_map=r1, clamp_csf=False)
    assert abs(float(fit["F"][0, 0]) - 0.15) < 0.005
    # R1r = R1f (0.9) left a noiseless kr bias of about +0.5 /s. Fixed R1r = 1 /s
    # must stay well under that floor.
    assert abs(float(fit["kr"][0, 0]) - 25.0) < 0.2

    gm_curve = spgr_srp_curve(0.07, 16.0, 0.6, 1.0, 0.03, 1.3e-5, angles, offsets)
    vol[0, 0] = gm_curve.astype(np.float32)
    t1_gm = np.array([[1.0 / 0.6]], dtype=np.float32)
    r1_gm = np.array([[0.6]], dtype=np.float32)
    gm_fit = fit_qmt_spgr_map(vol, t1_gm, mask, r1f_map=r1_gm, clamp_csf=False)
    assert abs(float(gm_fit["F"][0, 0]) - 0.07) < 0.005
    assert abs(float(gm_fit["kr"][0, 0]) - 16.0) < 0.2
    vol[0, 0] = curve.astype(np.float32)

    rng = np.random.default_rng(42)
    sigma = 0.0023
    fs = np.empty(24)
    ks = np.empty(24)
    for i in range(24):
        noisy = np.maximum(0.6 * curve + sigma * rng.standard_normal(curve.size), 1e-9)
        vol[0, 0] = noisy.astype(np.float32)
        one = fit_qmt_spgr_map(vol, t1, mask, r1f_map=r1, clamp_csf=False)
        fs[i] = one["F"][0, 0]
        ks[i] = one["kr"][0, 0]
    assert np.mean(np.abs(fs - 0.15)) / 0.15 < 0.1
    assert abs(float(np.mean(ks)) - 25.0) < 2.0
    assert np.mean(np.abs(ks - 25.0)) / 25.0 < 0.15
    assert np.mean(ks > 44.0) == 0.0


def test_qmt_stride_fits_tissue_whose_block_corner_is_empty():
    """Stride must not leave a tissue at 0 when the block corner is background."""
    angles, offsets = default_qmt_protocol()
    curve = spgr_srp_curve(0.15, 25.0, 0.9, 1.0, 0.03, 1.3e-5, angles, offsets)
    vol = np.zeros((8, 8, curve.size), dtype=np.float32)
    labels = np.zeros((8, 8), dtype=np.int8)
    mask = np.zeros((8, 8), dtype=np.float32)
    # Block (0:4, 0:4): corner (0, 0) is background. WM sits inside the block.
    labels[1:4, 1:4] = 2
    mask[1:4, 1:4] = 1
    vol[1:4, 1:4] = curve.astype(np.float32)
    t1 = np.full((8, 8), 1.0 / 0.9, dtype=np.float32)
    r1 = np.full((8, 8), 0.9, dtype=np.float32)
    fit = fit_qmt_spgr_map(vol, t1, mask, step=4, labels=labels, r1f_map=r1, clamp_csf=False)
    wm = labels == 2
    assert np.all(fit["F"][wm] > 0.1)
    assert np.all(np.abs(fit["kr"][wm] - 25.0) < 2.0)
    assert fit["F"][0, 0] == 0.0


def test_brainweb_hero_slice_is_axial_z182():
    _arrays, meta = load_brainweb_slice()
    assert meta.plane == "axial"
    assert meta.axis == "z"
    assert meta.slice_idx == 182
    assert meta.subsample == 2
    assert meta.original_size[2] > 300  # full Z, not a downsampled stack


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
    # Percent MTR. This must stay above the recovery cap (1 point), not a smooth map.
    assert wm_std > 2.0, wm_std