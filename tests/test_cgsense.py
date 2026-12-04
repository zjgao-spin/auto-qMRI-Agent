"""Cartesian CG-SENSE on the circular disk. Not a paper reproduction."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from auto_qmri.phantom import build_brain_phantom
from auto_qmri.recon.cgsense import (
    DEMO_FLIP_DEG,
    DEMO_FOV_M,
    DEMO_KSPACE_SNR,
    DEMO_SEED,
    DEMO_TR_S,
    add_complex_noise,
    cg_sense,
    encode,
    ernst_weighted_image,
    metrics_document,
    nrmse_magnitude,
    phase_encode_mask,
    run_cartesian_cgsense,
    sequence_matches_grid,
    synthetic_coil_maps,
    zero_filled_roemer,
)

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "docs" / "demo_outputs" / "recon_cgsense_metrics.json"
FIGURE = ROOT / "docs" / "demo_outputs" / "recon_cgsense_overview.png"
README = ROOT / "README.md"


@pytest.fixture(scope="module")
def demo_run():
    return run_cartesian_cgsense()


def test_rectangular_noiseless_cg_inverts_and_the_trajectory_matches():
    """Even rectangular grid. The square disk calls do not pass these axes."""
    ny, nx = 32, 24
    disk = build_brain_phantom(ny, nx)
    fov_y, fov_x = 0.160, 0.120
    mask, ky = phase_encode_mask(ny, 2, nx)
    assert mask.shape == (ny, nx)
    assert ny // 2 in set(int(k) for k in ky)
    grid = sequence_matches_grid(
        nx, fov_x, ky, DEMO_TR_S, DEMO_FLIP_DEG, ny=ny, fov_y=fov_y
    )
    # Absolute cycles/m depends on the gradient raster. A ten-thousandth of a bin
    # still means the ADC samples are the FFT grid this encoding uses.
    assert grid["kx_err_per_m"] < 1e-4 / fov_x
    assert grid["ky_err_per_m"] < 1e-4 / fov_y
    image = ernst_weighted_image(disk, DEMO_FLIP_DEG, DEMO_TR_S, grid["te_s"])
    sensitivities = synthetic_coil_maps(ny, 4, nx=nx)
    assert sensitivities.shape == (4, ny, nx)
    kspace = encode(image, sensitivities, mask)
    reconstructed, info = cg_sense(kspace, sensitivities, mask)
    assert info["hit_tolerance"] is True
    assert nrmse_magnitude(reconstructed, image, disk.mask) < 1e-5


def test_zero_tikhonov_matches_the_unregularized_solver_and_a_positive_lambda_shrinks():
    """λ = 0 is the existing solver. A positive λ is a real identity term.

    This is a disk-sized regression of the solver. It is not the BrainWeb
    acceptance comparison.
    """
    n = 32
    disk = build_brain_phantom(n, n)
    mask, ky = phase_encode_mask(n, 2)
    grid = sequence_matches_grid(n, DEMO_FOV_M, ky, DEMO_TR_S, DEMO_FLIP_DEG)
    image = ernst_weighted_image(disk, DEMO_FLIP_DEG, DEMO_TR_S, grid["te_s"])
    sensitivities = synthetic_coil_maps(n, 4)
    kspace = encode(image, sensitivities, mask)
    plain, plain_info = cg_sense(kspace, sensitivities, mask)
    zero, zero_info = cg_sense(kspace, sensitivities, mask, tikhonov=0.0)
    assert np.array_equal(plain, zero)
    assert plain_info == zero_info
    shrunk, shrunk_info = cg_sense(kspace, sensitivities, mask, tikhonov=0.1)
    assert shrunk_info["hit_tolerance"] is True
    assert np.linalg.norm(shrunk) < np.linalg.norm(plain)
    assert nrmse_magnitude(shrunk, image, disk.mask) > nrmse_magnitude(plain, image, disk.mask)
    with pytest.raises(ValueError):
        cg_sense(kspace, sensitivities, mask, tikhonov=-1.0)


def test_noiseless_cg_inverts_the_r2_encoding_and_the_trajectory_matches():
    n = 32
    disk = build_brain_phantom(n, n)
    mask, ky = phase_encode_mask(n, 2)
    assert n // 2 in set(int(k) for k in ky)
    grid = sequence_matches_grid(n, DEMO_FOV_M, ky, DEMO_TR_S, DEMO_FLIP_DEG)
    assert grid["kx_err_per_m"] < 1e-6
    assert grid["ky_err_per_m"] < 1e-6
    assert abs(grid["tr_s"] - DEMO_TR_S) < 2e-4
    image = ernst_weighted_image(disk, DEMO_FLIP_DEG, DEMO_TR_S, grid["te_s"])
    sensitivities = synthetic_coil_maps(n, 4)
    assert np.any(np.abs(sensitivities.imag) > 1e-8)
    kspace = encode(image, sensitivities, mask)
    reconstructed, info = cg_sense(kspace, sensitivities, mask)
    assert info["hit_tolerance"] is True
    assert nrmse_magnitude(reconstructed, image, disk.mask) < 1e-5
    zero_filled = zero_filled_roemer(kspace, sensitivities, mask)
    assert nrmse_magnitude(zero_filled, image, disk.mask) > 0.2


def test_demo_run_matches_the_committed_record(demo_run):
    fresh = metrics_document(demo_run)
    committed = json.loads(METRICS.read_text())
    # The object is analytic and its bytes match on every NumPy CPU kernel
    # checked. Reconstructed magnitude bytes follow the kernel: x86-64-v3 and
    # x86-64-v4 disagree in the last bits, which changes SHA-256. The committed
    # hashes remain the v4 record. Scalar errors are the cross-runner lock.
    # The kernel gap on the residual is about 1e-23; 1e-18 still sits far
    # below the 1e-8 CG tolerance.
    assert fresh["magnitude_sha256"]["object"] == committed["magnitude_sha256"]["object"]
    for key, value in fresh["nrmse_magnitude_inside_disk"].items():
        assert abs(value - committed["nrmse_magnitude_inside_disk"][key]) < 1e-12
    assert fresh["noise"]["sigma"] == committed["noise"]["sigma"]
    for key, value in committed["cg"].items():
        if key == "relative_residual":
            assert abs(fresh["cg"][key] - value) < 1e-18
        else:
            assert fresh["cg"][key] == value
    assert committed["protocol"]["acceleration"] == 2
    assert committed["protocol"]["seed"] == DEMO_SEED
    assert committed["cg"]["hit_tolerance"] is True
    assert committed["cg"]["tikhonov"] == 0.0
    assert committed["trajectory"]["kx_err_per_m"] < 1e-6
    assert "not a brain" in committed["scope"]
    assert "Not a reproduction of Pruessmann" in committed["claim"]
    assert "Not a reproduction of Maier" in committed["claim"]
    nrmse = committed["nrmse_magnitude_inside_disk"]
    assert nrmse["cg_sense"] < nrmse["zero_filled_roemer"] / 5
    assert nrmse["fully_sampled_roemer"] < nrmse["cg_sense"] < 0.05
    assert nrmse["zero_filled_roemer"] > 0.2


def test_r3_unregularized_cg_is_semi_convergent(demo_run):
    """R = 3 is not the figure. More iterations make the image error worse."""
    image = demo_run["image"]
    sensitivities = demo_run["sensitivities"]
    n = image.shape[0]
    mask, _ = phase_encode_mask(n, 3)
    clean = encode(image, sensitivities, np.ones((n, n), dtype=bool))
    noisy, _ = add_complex_noise(clean, DEMO_KSPACE_SNR, np.random.default_rng(DEMO_SEED))
    undersampled = np.where(mask, noisy, 0.0)
    early, early_info = cg_sense(undersampled, sensitivities, mask, max_iter=40, tol=0.0)
    late, late_info = cg_sense(undersampled, sensitivities, mask, max_iter=200, tol=0.0)
    early_nrmse = nrmse_magnitude(early, image, demo_run["phantom_mask"])
    late_nrmse = nrmse_magnitude(late, image, demo_run["phantom_mask"])
    assert early_info["iterations"] == 40
    assert late_info["iterations"] == 200
    assert early_nrmse < 0.2
    assert late_nrmse > 1.0
    assert late_nrmse > early_nrmse * 2
    assert demo_run["protocol"]["acceleration"] == 2


def test_readme_reports_the_run_and_does_not_claim_a_reproduction():
    readme = README.read_text()
    assert "已复现" not in readme
    reconstruction = (ROOT / "docs" / "reconstruction.md").read_text()
    section = reconstruction.split("## Reconstruction", 1)[1].split("## Phantom parameters", 1)[0]
    committed = json.loads(METRICS.read_text())
    nrmse = committed["nrmse_magnitude_inside_disk"]
    for key in ("fully_sampled_roemer", "zero_filled_roemer", "cg_sense"):
        assert f"{nrmse[key]:.4f}" in section
    assert f"{committed['cg']['iterations']} iterations" in section
    assert f"{committed['cg']['relative_residual']:.2e}" in section
    played_ms = committed["protocol"]["played_tr_s"] * 1e3
    echo_ms = committed["protocol"]["te_s"] * 1e3
    assert f"{played_ms:.2f}" in section
    assert f"{echo_ms:.2f}" in section
    ky = committed["protocol"]["ky_indices"]
    shown = [ky[0], ky[len(ky) // 2], ky[len(ky) // 4], ky[-1]]
    for index in shown:
        assert str(index) in section
    ratio = nrmse["cg_sense"] / nrmse["fully_sampled_roemer"]
    assert abs(ratio - 2.6) < 0.15
    assert "2.6" in section
    for phrase in (
        "not a brain",
        "not a clinical diagnostic tool, and not in-vivo or scanner validation",
        "not a reproduction of Pruessmann et al., MRM 2001",
        "not a reproduction of Maier et al., MRM 2021",
        "semi-convergent",
        "no Tikhonov",
        "not an MRzero isochromat simulation",
        "docs/demo_outputs/recon_cgsense_overview.png",
        "docs/demo_outputs/recon_cgsense_metrics.json",
    ):
        assert phrase in section
    # The qMRI demo block is unchanged in structure: preview, then the three panels.
    demo = readme.split("## Demo", 1)[1].split("## Limits", 1)[0]
    assert demo.index("demo_preview.gif") < demo.index("sequence_waveform.png")


def test_joint_figure_is_a_real_image_and_recon_code_does_not_call_mrzero():
    assert FIGURE.is_file()
    assert FIGURE.stat().st_size > 50_000
    image = plt.imread(FIGURE)
    assert image.shape[0] >= 800
    assert image.shape[1] >= 1000
    assert image.ndim == 3
    recon_dir = ROOT / "auto_qmri" / "recon"
    for path in recon_dir.glob("*.py"):
        text = path.read_text()
        assert "MRzeroCore" not in text
        assert "isochromat_sim" not in text
    assert not (FIGURE.parent / "_cgsense_waveform.png").exists()
    assert not (FIGURE.parent / "_cgsense_schematic.png").exists()
