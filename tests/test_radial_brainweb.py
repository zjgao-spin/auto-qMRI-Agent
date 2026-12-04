"""Golden-angle radial sampling on the processed BrainWeb slice.

Recon magnitude NRMSE is not official qMRI nmae. The Cartesian records are
cited, not rewritten.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from auto_qmri.recon.brainweb_radial import (
    CARTESIAN_CG_SENSE_NRMSE,
    CARTESIAN_FULLY_SAMPLED_ROEMER_NRMSE,
    CARTESIAN_TIKHONOV_LAMBDA,
    CARTESIAN_TIKHONOV_NRMSE,
    CROSS_RUNNER_NOTE,
    DIAGNOSTIC_MAX_ITER,
    FREEZE_SHA256,
    RADIAL_CG_HISTORY_ABSOLUTE_TOL,
    RADIAL_CG_RECORDED_ABSOLUTE_TOL,
    STOPPING_RULE,
    brainweb_radial_document,
    run_brainweb_radial,
)
from auto_qmri.recon.cgsense import CG_MAX_ITER, CG_TOL, fft2c
from auto_qmri.recon.radial import (
    GOLDEN_ANGLE_RAD,
    NUFFT_EPS,
    RadialEncoder,
    analytical_radial_weights,
    golden_angle_trajectory,
    waveform_sample_error,
)
from auto_qmri.sequences.pypulseq_protocols import adc_kspace_cycles, radial_spoiled_gre

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "demo_outputs" / "recon_radial_brainweb.json"
FIGURE = ROOT / "docs" / "demo_outputs" / "recon_radial_brainweb.png"
CARTESIAN = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_metrics.json"
TIKHONOV = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_tikhonov.json"
README = ROOT / "README.md"
FREEZE = ROOT / "docs" / "partial-volume-freeze.md"

# Official qMRI hero files, plus the locked preview, waveform, schematic, and overview.
OFFICIAL_SHA256 = {
    "docs/demo_outputs/metrics.json": "c9b1b2bcf451520c514fc461a95e9df6a5aab4f5bb1519f3857720cbb4624ba9",
    "docs/demo_outputs/maps.png": "386da0374d0c96e2191a140327a0651ac72c7374aaa236adb97e818c3c391112",
    "docs/demo_outputs/qmt_maps.png": "5fb9345414ea0d0985e4b74ddfab33a80ec5891eea0b1886d847d86747e52558",
    "docs/demo_outputs/demo_preview.gif": "cc5187573679be300b42cf254d7b98492c66c18928673a5c68c1b611ca9c0274",
    "docs/demo_outputs/sequence_waveform.png": "9904b9d10e44d6b03acaae23617c82d39623fd288a3054f311369ce9aee82e6d",
    "docs/demo_outputs/method_schematic.png": "2fc31c4deff36b741fd93ba2b15bbb2c22b3420269785b289e1fccfe689bfa8f",
    "docs/demo_outputs/demo_overview.png": "bcc8952f82c56715b19491b0317921e39e1faf5710a899242063aa2b360d2da7",
}

# Cartesian teaching artifacts this increment must leave byte-identical.
CARTESIAN_SHA256 = {
    "docs/demo_outputs/recon_cgsense_metrics.json": "8a11057a501d93d40bd32fe7b600371c9ba00f1cbada388d6ac5d0b5fe6f9421",
    "docs/demo_outputs/recon_cgsense_overview.png": "a9c1b741652740de5e977a6a98dbff36ce4c07265475b657d2984bda4cb2895e",
    "docs/demo_outputs/recon_cgsense_brainweb_metrics.json": "fa3ec01ee2dec84b29f2f8d3f2bb52978b2f3028cbb8adfacec0649627bd507a",
    "docs/demo_outputs/recon_cgsense_brainweb_overview.png": "f1d21fad10e5b5ae1892eb8385ccf80aa6e289203758231542e0baba2bf45609",
    "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.json": "b89173e626dac95d39d0d1451d7c6e8437db4eeb296288b79772109e72c26bfb",
    "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.png": "55424aee6268d559c349654a722b027d7eeb30ff01b104b664ed63ac36bb2edc",
}

# Recorded radial run. These digits are not replaced by a fresh recompute.
RECORDED_RADIAL_GRIDDING_NRMSE = 0.11090885464724475
RECORDED_RADIAL_CG_NRMSE = 0.058545119097041215
# One GitHub-hosted recompute of this tree. Documented as a gap, not as the record.
GITHUB_RADIAL_CG_NRMSE = 0.058530569689064726
# The committed figure. It is not regenerated from a fresh NRMSE.
RADIAL_FIGURE_SHA256 = "c7083ef7647d192e26d79121721b50b97e4aa9501b84dc4a54b8a08879d47514"
# One-shot NUFFT quantities stayed within this on the reduction-order checks.
# The radial CG iterate did not: it has not hit the residual tolerance.
RADIAL_ONE_SHOT_TOL = 1e-8
RADIAL_RMS_RATIO_TOL = 1e-7


@pytest.fixture(scope="module")
def radial_run():
    return run_brainweb_radial()


def _close(fresh: float, committed: float, tol: float) -> None:
    assert abs(float(fresh) - float(committed)) <= tol


def test_trajectory_matches_the_cartesian_sample_count_and_the_ramp_formula():
    traj = golden_angle_trajectory(
        n_read=216, n_spokes=90, kmax_per_m=500.0, fov_x_m=0.18, fov_y_m=0.216
    )
    assert traj["n_spokes"] * traj["n_read"] == 108 * 180
    assert float(traj["theta_rad"][0]) == 0.0
    assert abs(float(traj["golden_angle_rad"]) - np.pi * (np.sqrt(5.0) - 1.0) / 2.0) < 1e-15
    assert float(traj["radius_per_m"][0]) == -500.0
    assert float(traj["radius_per_m"][108]) == 0.0
    assert abs(float(traj["radius_per_m"][-1]) - (215 - 108) * (1000.0 / 216.0)) < 1e-12
    weights = analytical_radial_weights(traj, fov_x_m=0.18, fov_y_m=0.216)
    dk = 1000.0 / 216.0
    dtheta = np.pi / 90.0
    cell = (1.0 / 0.18) * (1.0 / 0.216)
    assert abs(weights[0] - (500.0 * dk * dtheta / cell)) < 1e-12
    assert abs(weights[108] - (np.pi * (dk / 2.0) ** 2 / 90.0 / cell)) < 1e-12
    assert np.all(weights >= 0.0)


def test_nufft_matches_the_orthonormal_fft_and_its_adjoint():
    rng = np.random.default_rng(0)
    ny, nx = 18, 14
    image = rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))
    ky = np.fft.fftshift(np.fft.fftfreq(ny)) * ny
    kx = np.fft.fftshift(np.fft.fftfreq(nx)) * nx
    ky_grid, kx_grid = np.meshgrid(ky, kx, indexing="ij")
    encoder = RadialEncoder(kx_grid, ky_grid, ny, nx, 1, eps=NUFFT_EPS)
    sens = np.ones((1, ny, nx), dtype=np.complex128)
    got = encoder.encode(image, sens).reshape(ny, nx)
    assert np.max(np.abs(got - fft2c(image))) < 5e-8
    samples = rng.standard_normal((1, ny * nx)) + 1j * rng.standard_normal((1, ny * nx))
    lhs = np.vdot(encoder.encode(image, sens), samples)
    rhs = np.vdot(image, encoder.adjoint(samples, sens))
    assert abs(lhs - rhs) <= 1e-9 * abs(lhs)


def test_radial_waveform_stays_inside_a_thousandth_of_a_step():
    traj = golden_angle_trajectory(
        n_read=216, n_spokes=4, kmax_per_m=500.0, fov_x_m=0.18, fov_y_m=0.216
    )
    seq = radial_spoiled_gre(traj["theta_rad"], 216, 500.0, tr=15e-3, flip_deg=20.0)
    err = waveform_sample_error(adc_kspace_cycles(seq), traj)
    assert err["k_err_per_m"] < 1e-3 * float(traj["delta_k_per_m"])


def test_radial_record_matches_the_run_and_cites_the_cartesian_records(radial_run):
    fresh = brainweb_radial_document(radial_run)
    committed = json.loads(RECORD.read_text())
    cartesian = json.loads(CARTESIAN.read_text())
    tikhonov = json.loads(TIKHONOV.read_text())
    assert CG_MAX_ITER == 80 and CG_TOL == 1e-8
    assert fresh["protocol"]["seed"] == 42
    assert fresh["protocol"]["tikhonov"] == 0.0
    assert fresh["protocol"]["sensitivities"] == "known synthetic coil maps, not estimated"
    assert fresh["trajectory"]["n_spokes"] == 90
    assert fresh["trajectory"]["n_read"] == 216
    assert fresh["trajectory"]["samples_per_coil"] == 19440
    assert fresh["trajectory"]["samples_per_coil"] == fresh["trajectory"]["cartesian_r2_samples_per_coil"]
    assert fresh["trajectory"]["kmax_per_m"] == 500.0
    assert fresh["density_compensation"]["used_in_cg"] is False
    assert fresh["density_compensation"]["fit_to_phantom_nrmse"] is False
    assert fresh["density_compensation"]["maier_dcf"] is False
    assert fresh["cg"]["density_weights_in_normal_equation"] is False
    assert fresh["cg"]["recorded_iteration"] == 80
    assert fresh["cg"]["hit_tolerance"] is False
    assert fresh["cg"]["iterations_run"] == DIAGNOSTIC_MAX_ITER == 200
    assert fresh["cg"]["nrmse_argmin_iteration"] == committed["cg"]["nrmse_argmin_iteration"] == 62
    assert fresh["cg"]["nrmse_argmin_iteration"] < fresh["cg"]["recorded_iteration"]
    assert fresh["cg"]["nrmse_argmin_uses_phantom_ground_truth"] is True
    assert fresh["nufft"]["library"] == "finufft"
    assert fresh["nufft"]["eps"] == 1e-9
    assert fresh["processing"]["recon_shape"] == [216, 180]
    assert fresh["processing"]["stored_shape_anterior_up"] == [217, 181]
    assert fresh["processing"]["voxel_mm"] == 1.0
    assert fresh["processing"]["interpolation"] == "none"
    assert fresh["magnitude_sha256"]["object"] == cartesian["magnitude_sha256"]["object"]
    assert fresh["magnitude_sha256"]["object"] == committed["magnitude_sha256"]["object"]
    assert fresh["noise"]["sigma"] == cartesian["noise"]["sigma"]
    assert fresh["protocol"]["cartesian_te_s"] == cartesian["protocol"]["te_s"]
    assert fresh["cartesian_records"]["fully_sampled_roemer"] == CARTESIAN_FULLY_SAMPLED_ROEMER_NRMSE
    assert fresh["cartesian_records"]["unregularized_cg_sense"] == CARTESIAN_CG_SENSE_NRMSE
    assert fresh["cartesian_records"]["identity_tikhonov"] == CARTESIAN_TIKHONOV_NRMSE
    assert fresh["cartesian_records"]["tikhonov_lambda"] == CARTESIAN_TIKHONOV_LAMBDA == 5e-4
    assert fresh["cartesian_records"]["fully_sampled_roemer"] == cartesian["nrmse_magnitude_inside_brain"]["fully_sampled_roemer"]
    assert fresh["cartesian_records"]["unregularized_cg_sense"] == cartesian["nrmse_magnitude_inside_brain"]["cg_sense"]
    assert fresh["cartesian_records"]["identity_tikhonov"] == tikhonov["tikhonov"]["nrmse_magnitude_inside_brain"]
    assert fresh["mismatches"] == committed["mismatches"]
    assert fresh["stopping_rule"] == committed["stopping_rule"] == STOPPING_RULE
    assert fresh["cross_runner"] == committed["cross_runner"] == CROSS_RUNNER_NOTE
    assert RADIAL_CG_HISTORY_ABSOLUTE_TOL == 2e-3
    assert RADIAL_CG_RECORDED_ABSOLUTE_TOL == 1e-4
    assert committed["nrmse_magnitude_inside_brain"]["radial_gridding"] == RECORDED_RADIAL_GRIDDING_NRMSE
    assert committed["nrmse_magnitude_inside_brain"]["radial_cg_sense"] == RECORDED_RADIAL_CG_NRMSE
    assert RECORDED_RADIAL_CG_NRMSE != GITHUB_RADIAL_CG_NRMSE
    _close(
        fresh["nrmse_magnitude_inside_brain"]["radial_gridding"],
        committed["nrmse_magnitude_inside_brain"]["radial_gridding"],
        RADIAL_ONE_SHOT_TOL,
    )
    _close(
        fresh["nrmse_magnitude_inside_brain"]["radial_cg_sense"],
        committed["nrmse_magnitude_inside_brain"]["radial_cg_sense"],
        RADIAL_CG_RECORDED_ABSOLUTE_TOL,
    )
    _close(fresh["cg"]["relative_residual"], committed["cg"]["relative_residual"], RADIAL_CG_RECORDED_ABSOLUTE_TOL)
    _close(
        fresh["cg"]["final_relative_residual"],
        committed["cg"]["final_relative_residual"],
        RADIAL_CG_RECORDED_ABSOLUTE_TOL,
    )
    _close(fresh["cg"]["nrmse_at_argmin"], committed["cg"]["nrmse_at_argmin"], RADIAL_ONE_SHOT_TOL)
    _close(
        fresh["cg"]["data_residual_recorded"],
        committed["cg"]["data_residual_recorded"],
        RADIAL_CG_RECORDED_ABSOLUTE_TOL,
    )
    _close(fresh["noise"]["radial_kspace_rms"], committed["noise"]["radial_kspace_rms"], RADIAL_ONE_SHOT_TOL)
    _close(
        fresh["noise"]["radial_rms_over_sigma"],
        committed["noise"]["radial_rms_over_sigma"],
        RADIAL_RMS_RATIO_TOL,
    )
    _close(
        fresh["density_compensation"]["constant_image_mean"]["real"],
        committed["density_compensation"]["constant_image_mean"]["real"],
        RADIAL_ONE_SHOT_TOL,
    )
    _close(
        fresh["density_compensation"]["constant_image_mean"]["imag"],
        committed["density_compensation"]["constant_image_mean"]["imag"],
        RADIAL_ONE_SHOT_TOL,
    )
    assert fresh["noise"]["radial_rms_over_sigma"] > 30.0
    assert fresh["noise"]["sigma"] == committed["noise"]["sigma"]
    for key in ("cartesian_te_s", "radial_waveform_te_s", "radial_waveform_played_tr_s"):
        assert fresh["protocol"][key] == committed["protocol"][key]
    assert (
        fresh["noise_floor_expression"]["expected_least_squares_data_residual"]
        == committed["noise_floor_expression"]["expected_least_squares_data_residual"]
    )
    hist = fresh["cg"]["nrmse_magnitude_history"]
    committed_hist = committed["cg"]["nrmse_magnitude_history"]
    assert len(hist) == 201
    assert len(fresh["cg"]["relative_residual_history"]) == 201
    for got, stored in zip(hist, committed_hist):
        _close(got, stored, RADIAL_CG_HISTORY_ABSOLUTE_TOL)
    for got, stored in zip(
        fresh["cg"]["relative_residual_history"], committed["cg"]["relative_residual_history"]
    ):
        _close(got, stored, RADIAL_CG_HISTORY_ABSOLUTE_TOL)
    assert hist[80] == pytest.approx(fresh["nrmse_magnitude_inside_brain"]["radial_cg_sense"], abs=1e-12)
    assert hist[62] < hist[80] - 5e-4
    assert hist[200] > hist[80] + 1e-2
    assert fresh["nrmse_magnitude_inside_brain"]["radial_cg_sense"] > fresh["cartesian_records"]["unregularized_cg_sense"]
    assert fresh["trajectory"]["waveform"]["k_err_per_m"] < 1e-3 * fresh["trajectory"]["delta_k_per_m"]
    _close(
        fresh["trajectory"]["waveform"]["kx_err_per_m"],
        committed["trajectory"]["waveform"]["kx_err_per_m"],
        RADIAL_ONE_SHOT_TOL,
    )
    _close(
        fresh["trajectory"]["waveform"]["ky_err_per_m"],
        committed["trajectory"]["waveform"]["ky_err_per_m"],
        RADIAL_ONE_SHOT_TOL,
    )


def test_documentation_states_the_radial_mismatches_and_keeps_official_nmae_separate(radial_run):
    fresh = brainweb_radial_document(radial_run)
    committed = json.loads(RECORD.read_text())
    reconstruction = (ROOT / "docs" / "reconstruction.md").read_text()
    section = reconstruction.split("### Radial sampling on the same BrainWeb slice", 1)[1]
    section = section.split("## Phantom parameters", 1)[0]
    assert section.strip().startswith("This section cites")
    assert "partial-volume-freeze.md" in section
    assert FREEZE_SHA256 in section
    assert hashlib.sha256(FREEZE.read_bytes()).hexdigest() == FREEZE_SHA256
    assert fresh["freeze"]["sha256"] == FREEZE_SHA256
    assert fresh["stopping_rule"] in section
    for phrase in fresh["mismatches"]:
        assert phrase in section
    # The markdown quotes the recorded run. It does not have to contain
    # json.dumps of a fresh recompute.
    for value in (
        committed["nrmse_magnitude_inside_brain"]["radial_gridding"],
        committed["nrmse_magnitude_inside_brain"]["radial_cg_sense"],
        committed["cg"]["nrmse_at_argmin"],
        committed["cg"]["nrmse_magnitude_history"][-1],
        committed["cg"]["relative_residual"],
        committed["cg"]["final_relative_residual"],
        committed["cg"]["data_residual_recorded"],
        committed["noise"]["sigma"],
        committed["noise"]["radial_kspace_rms"],
        committed["noise"]["radial_rms_over_sigma"],
        committed["trajectory"]["waveform"]["kx_err_per_m"],
        committed["trajectory"]["waveform"]["ky_err_per_m"],
        committed["protocol"]["cartesian_te_s"],
        committed["protocol"]["radial_waveform_te_s"],
        committed["protocol"]["radial_waveform_played_tr_s"],
        committed["noise_floor_expression"]["expected_least_squares_data_residual"],
        committed["density_compensation"]["constant_image_mean"]["real"],
        committed["density_compensation"]["constant_image_mean"]["imag"],
        committed["trajectory"]["golden_angle_rad"],
        committed["trajectory"]["kmax_per_m"],
        committed["trajectory"]["delta_k_per_m"],
        committed["cartesian_records"]["fully_sampled_roemer"],
        committed["cartesian_records"]["unregularized_cg_sense"],
        committed["cartesian_records"]["identity_tikhonov"],
    ):
        assert json.dumps(float(value)) in section
    recorded_cg = committed["nrmse_magnitude_inside_brain"]["radial_cg_sense"]
    recorded_grid = committed["nrmse_magnitude_inside_brain"]["radial_gridding"]
    assert recorded_cg == RECORDED_RADIAL_CG_NRMSE
    assert recorded_grid == RECORDED_RADIAL_GRIDDING_NRMSE
    assert f"{recorded_grid:.4f}" == "0.1109"
    assert f"{recorded_cg:.4f}" == "0.0585"
    assert f"{committed['cg']['nrmse_at_argmin']:.4f}" == "0.0577"
    assert f"{committed['cg']['nrmse_magnitude_history'][-1]:.4f}" == "0.0863"
    ratio_cg = recorded_cg / committed["cartesian_records"]["unregularized_cg_sense"]
    ratio_full = recorded_cg / committed["cartesian_records"]["fully_sampled_roemer"]
    assert f"{ratio_cg:.2f}" == "2.68"
    assert f"{ratio_full:.2f}" == "6.92"
    for phrase in (
        "not official qMRI nmae",
        "winner-take-all",
        "not chosen by the phantom NRMSE",
        "python scripts/run_recon_demo.py --phantom brainweb-radial --seed 42",
        "docs/demo_outputs/recon_radial_brainweb.json",
        "docs/demo_outputs/recon_radial_brainweb.png",
        "216×180",
        "217×181",
        "finufft",
        "1e-9",
        "iteration 62",
        "iteration 200",
        "0.1109",
        "0.0585",
        "about 2.68 times",
        "about 6.92 times",
        "not a patient-specific digital twin",
        "not a reproduction of Pruessmann et al., MRM 2001",
        "not a reproduction of Maier et al., MRM 2021",
        "not a cross-runner identity",
        "2e-3",
        "1e-4",
        "0.058530569689064726",
        "The recorded digits are not replaced by any of these recomputes.",
        "a fresh run is not claimed to print 0.0585",
    ):
        assert phrase in section
    assert committed["cross_runner"] == CROSS_RUNNER_NOTE
    assert "2e-3" in committed["cross_runner"]
    assert "1e-4" in committed["cross_runner"]
    assert "not a cross-runner identity" in committed["cross_runner"]
    readme = README.read_text()
    assert "已复现" not in readme
    assert "已复现" not in reconstruction
    assert "closer to a real brain" not in reconstruction
    demo = readme.split("## Demo", 1)[1].split("## Limits", 1)[0]
    assert "recon_radial_brainweb" not in demo
    assert "recon_cgsense_brainweb" not in demo
    assert demo.index("demo_preview.gif") < demo.index("sequence_waveform.png")
    assert "python scripts/run_recon_demo.py --phantom brainweb-radial --seed 42" in readme
    later = (ROOT / "docs" / "next-increments.md").read_text()
    assert "partial-volume-freeze.md" in later
    assert "Cartesian identity Tikhonov" in later
    assert "Maier et al.'s DCF" in later
    assert "Golden-angle radial sampling" in later
    for rel, digest in OFFICIAL_SHA256.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest
    for rel, digest in CARTESIAN_SHA256.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest


def test_radial_figure_is_a_real_image_and_does_not_replace_cartesian_records():
    assert FIGURE.is_file()
    assert FIGURE.stat().st_size > 20_000
    image = plt.imread(FIGURE)
    assert image.ndim == 3
    assert image.shape[0] >= 600
    assert image.shape[1] >= 900
    overview = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_overview.png"
    tikhonov = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_tikhonov.png"
    figure_hash = hashlib.sha256(FIGURE.read_bytes()).hexdigest()
    assert figure_hash == RADIAL_FIGURE_SHA256
    assert figure_hash != hashlib.sha256(overview.read_bytes()).hexdigest()
    assert figure_hash != hashlib.sha256(tikhonov.read_bytes()).hexdigest()
    recon_dir = ROOT / "auto_qmri" / "recon"
    for path in recon_dir.glob("*.py"):
        text = path.read_text()
        assert "MRzeroCore" not in text
        assert "isochromat_sim" not in text
        assert "已复现" not in text
    assert "已复现" not in RECORD.read_text()
    assert abs(GOLDEN_ANGLE_RAD - np.pi * (np.sqrt(5.0) - 1.0) / 2.0) < 1e-15
