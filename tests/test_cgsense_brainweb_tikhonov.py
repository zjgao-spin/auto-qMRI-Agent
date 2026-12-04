"""Identity Tikhonov on the processed BrainWeb slice, beside λ = 0.

The circular disk is only a solver regression in test_cgsense.py. Official
qMRI nmae, maps, and scoring are not this comparison.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from auto_qmri.recon.brainweb_cgsense import (
    TIKHONOV_LAMBDA_GRID,
    brainweb_tikhonov_document,
    run_brainweb_tikhonov_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_tikhonov.json"
FIGURE = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_tikhonov.png"
UNREGULARIZED = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_metrics.json"
FREEZE = ROOT / "docs" / "partial-volume-freeze.md"
FREEZE_SHA256 = "1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9"
OFFICIAL_SHA256 = {
    "docs/demo_outputs/metrics.json": "c9b1b2bcf451520c514fc461a95e9df6a5aab4f5bb1519f3857720cbb4624ba9",
    "docs/demo_outputs/maps.png": "386da0374d0c96e2191a140327a0651ac72c7374aaa236adb97e818c3c391112",
    "docs/demo_outputs/qmt_maps.png": "5fb9345414ea0d0985e4b74ddfab33a80ec5891eea0b1886d847d86747e52558",
}


@pytest.fixture(scope="module")
def comparison():
    return run_brainweb_tikhonov_comparison()


def _close(fresh: float, committed: float) -> None:
    # Residuals sit near 1e-9. NRMSE sits near 1e-2. Both paths have hit the
    # residual tolerance, so a cross-runner gap is a last bit: one GitHub-hosted
    # recompute of the unregularized NRMSE differed by 1e-17. That is below
    # either tolerance. The documentation quotes the recorded digits, not
    # json.dumps of the fresh value.
    tol = 1e-18 if abs(committed) < 1e-6 else 1e-12
    assert abs(fresh - committed) <= tol


def test_tikhonov_record_matches_the_same_acquisition(comparison):
    fresh = brainweb_tikhonov_document(comparison)
    committed = json.loads(RECORD.read_text())
    unregularized = json.loads(UNREGULARIZED.read_text())
    assert fresh["lambda"] == 5e-4
    assert fresh["lambda"] == committed["lambda"]
    assert list(fresh["lambda_grid"]) == list(TIKHONOV_LAMBDA_GRID)
    assert fresh["protocol"]["seed"] == 42
    assert fresh["protocol"]["acceleration"] == 2
    assert fresh["protocol"]["kspace_snr"] == 30.0
    assert fresh["protocol"]["matrix_ny"] == 216
    assert fresh["protocol"]["matrix_nx"] == 180
    assert fresh["protocol"]["density_compensation"] is None
    assert fresh["processing"]["recon_shape"] == [216, 180]
    assert fresh["processing"]["stored_shape_anterior_up"] == [217, 181]
    for label in ("unregularized", "tikhonov"):
        for key in ("iterations", "hit_tolerance", "tikhonov"):
            assert fresh[label][key] == committed[label][key]
        assert fresh[label]["iterations"] == 32
        assert fresh[label]["hit_tolerance"] is True
        for key in ("relative_residual", "nrmse_magnitude_inside_brain", "data_residual"):
            _close(fresh[label][key], committed[label][key])
        assert len(fresh[label]["relative_residual_history"]) == fresh[label]["iterations"] + 1
        assert len(fresh[label]["nrmse_magnitude_history"]) == fresh[label]["iterations"] + 1
        _close(fresh[label]["relative_residual_history"][-1], fresh[label]["relative_residual"])
        _close(
            fresh[label]["nrmse_magnitude_history"][-1],
            fresh[label]["nrmse_magnitude_inside_brain"],
        )
        for got, stored in zip(
            fresh[label]["relative_residual_history"],
            committed[label]["relative_residual_history"],
        ):
            _close(got, stored)
        for got, stored in zip(
            fresh[label]["nrmse_magnitude_history"],
            committed[label]["nrmse_magnitude_history"],
        ):
            _close(got, stored)
    assert fresh["unregularized"]["tikhonov"] == 0.0
    assert fresh["tikhonov"]["tikhonov"] == fresh["lambda"]
    _close(
        fresh["unregularized"]["nrmse_magnitude_inside_brain"],
        unregularized["nrmse_magnitude_inside_brain"]["cg_sense"],
    )
    _close(
        fresh["unregularized"]["relative_residual"],
        unregularized["cg"]["relative_residual"],
    )
    assert fresh["noise_floor"]["n_sampled_coil_samples"] == 77760
    assert fresh["noise_floor"]["n_pixels"] == 216 * 180
    _close(fresh["noise_floor"]["sigma"], unregularized["noise"]["sigma"])
    _close(
        fresh["noise_floor"]["expected_least_squares_data_residual"],
        committed["noise_floor"]["expected_least_squares_data_residual"],
    )
    sweep_nrmse = [row["nrmse_magnitude_inside_brain"] for row in fresh["lambda_sweep"]]
    assert len(fresh["lambda_sweep"]) == len(TIKHONOV_LAMBDA_GRID)
    assert min(sweep_nrmse) == fresh["tikhonov"]["nrmse_magnitude_inside_brain"]
    assert TIKHONOV_LAMBDA_GRID[int(np.argmin(sweep_nrmse))] == fresh["lambda"]
    for got, stored in zip(fresh["lambda_sweep"], committed["lambda_sweep"]):
        assert got["iterations"] == stored["iterations"] == 32
        assert got["hit_tolerance"] is True
        _close(got["nrmse_magnitude_inside_brain"], stored["nrmse_magnitude_inside_brain"])
        _close(got["relative_residual"], stored["relative_residual"])
        _close(got["data_residual"], stored["data_residual"])
    gap = (
        fresh["unregularized"]["nrmse_magnitude_inside_brain"]
        - fresh["tikhonov"]["nrmse_magnitude_inside_brain"]
    )
    assert 1e-5 < gap < 1e-4


def test_documentation_states_the_mismatches_and_keeps_official_nmae_separate(comparison):
    fresh = brainweb_tikhonov_document(comparison)
    committed = json.loads(RECORD.read_text())
    reconstruction = (ROOT / "docs" / "reconstruction.md").read_text()
    section = reconstruction.split("### Identity Tikhonov on the same BrainWeb slice", 1)[1]
    section = section.split("### Radial sampling on the same BrainWeb slice", 1)[0]
    disk = reconstruction.split("## Reconstruction", 1)[1].split("### BrainWeb hero slice", 1)[0]
    assert "semi-convergent" in disk
    assert "not a measurement on the BrainWeb 216×180 grid" in disk
    for phrase in fresh["mismatches"]:
        assert phrase in section
    recorded_unreg = committed["unregularized"]["nrmse_magnitude_inside_brain"]
    recorded_tik = committed["tikhonov"]["nrmse_magnitude_inside_brain"]
    # Recorded digits. A later runner's last bits are not written back here.
    assert recorded_unreg == 0.021831810735084306
    assert recorded_tik == 0.021778424124173714
    for got, stored in (
        (fresh["unregularized"]["nrmse_magnitude_inside_brain"], recorded_unreg),
        (fresh["tikhonov"]["nrmse_magnitude_inside_brain"], recorded_tik),
        (fresh["unregularized"]["relative_residual"], committed["unregularized"]["relative_residual"]),
        (fresh["tikhonov"]["relative_residual"], committed["tikhonov"]["relative_residual"]),
    ):
        _close(got, stored)
        assert json.dumps(float(stored)) in section
    for phrase in (
        "partial-volume-freeze.md",
        FREEZE_SHA256,
        "doi:10.1002/mrm.28569",
        "not official qMRI nmae",
        "winner-take-all",
        "5e-4",
        "0.0005",
        "not a cross-runner identity",
        "0.021831810735084296",
        "1e-17",
        "1e-12",
        "1e-18",
        "The recorded digits are not replaced by the recompute.",
        "has not been measured on this BrainWeb 216×180 grid",
        "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.json",
        "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.png",
    ):
        assert phrase in section
    assert f"{recorded_unreg:.4f}" == "0.0218"
    assert f"{recorded_tik:.4f}" == "0.0218"
    assert f"{float(fresh['unregularized']['nrmse_magnitude_inside_brain']):.4f}" == "0.0218"
    assert f"{float(fresh['tikhonov']['nrmse_magnitude_inside_brain']):.4f}" == "0.0218"
    assert "0.0218" in section
    assert "Choosing λ" in section
    assert "stopping rule" in section.lower() or "Stopping rule" in section
    later = (ROOT / "docs" / "next-increments.md").read_text()
    assert "partial-volume-freeze.md" in later
    assert "Cartesian identity Tikhonov" in later
    assert "Maier et al.'s DCF" in later
    freeze_hash = hashlib.sha256(FREEZE.read_bytes()).hexdigest()
    assert freeze_hash == FREEZE_SHA256
    assert freeze_hash == fresh["freeze"]["sha256"]
    for rel, digest in OFFICIAL_SHA256.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest


def test_tikhonov_figure_is_a_real_image_and_does_not_replace_the_unregularized_record():
    assert FIGURE.is_file()
    assert FIGURE.stat().st_size > 20_000
    image = plt.imread(FIGURE)
    assert image.ndim == 3
    assert image.shape[0] >= 400
    assert image.shape[1] >= 800
    overview = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_overview.png"
    assert hashlib.sha256(FIGURE.read_bytes()).hexdigest() != hashlib.sha256(overview.read_bytes()).hexdigest()
    committed = json.loads(UNREGULARIZED.read_text())
    assert committed["cg"]["tikhonov"] == 0.0
    assert "Tikhonov regularization" in committed["not_done"]
