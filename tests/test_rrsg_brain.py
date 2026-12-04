"""Unofficial RRSG radial brain object.

The raw HDF5 is not in git. Tests that open it skip when it is absent.
The committed JSON and PNG are one recorded run. A fresh recompute is not
required to reproduce those digits.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from auto_qmri.recon.rrsg_brain import (
    CG_PERCENTILE_RELATIVE_TOL,
    CROSS_RUNNER_NOTE,
    DATASET_DOI,
    DATASET_LICENSE,
    FILE_BYTES,
    FILE_MD5,
    FILE_NAME,
    FILE_URL,
    FREEZE_SHA256,
    GRIDDING_PERCENTILE_RELATIVE_TOL,
    HISTORY_ABSOLUTE_TOL,
    MISMATCHES,
    PAPER_DOI,
    RESIDUAL_ABSOLUTE_TOL,
    STOPPING_RULE,
    enclosed_hole_pixels,
    pack_samples,
    polar_cell_weights,
    require_brain_layout,
    rrsg_brain_document,
    run_rrsg_brain,
)

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "demo_outputs" / "recon_rrsg_brain.json"
FIGURE = ROOT / "docs" / "demo_outputs" / "recon_rrsg_brain.png"
README = ROOT / "README.md"
RECON = ROOT / "docs" / "reconstruction.md"
FREEZE = ROOT / "docs" / "partial-volume-freeze.md"
DEFAULT_H5 = ROOT / "data" / "rrsg" / FILE_NAME

FIGURE_SHA256 = "0b3cb3be76c6de62dc3605fc4a5e86066e9558a88345fe4a8aa30a6f2a751489"

OFFICIAL_SHA256 = {
    "docs/demo_outputs/metrics.json": "c9b1b2bcf451520c514fc461a95e9df6a5aab4f5bb1519f3857720cbb4624ba9",
    "docs/demo_outputs/maps.png": "386da0374d0c96e2191a140327a0651ac72c7374aaa236adb97e818c3c391112",
    "docs/demo_outputs/qmt_maps.png": "5fb9345414ea0d0985e4b74ddfab33a80ec5891eea0b1886d847d86747e52558",
    "docs/partial-volume-freeze.md": "1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9",
    "docs/demo_outputs/recon_cgsense_brainweb_metrics.json": "fa3ec01ee2dec84b29f2f8d3f2bb52978b2f3028cbb8adfacec0649627bd507a",
    "docs/demo_outputs/recon_cgsense_brainweb_overview.png": "f1d21fad10e5b5ae1892eb8385ccf80aa6e289203758231542e0baba2bf45609",
    "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.json": "b89173e626dac95d39d0d1451d7c6e8437db4eeb296288b79772109e72c26bfb",
    "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.png": "55424aee6268d559c349654a722b027d7eeb30ff01b104b664ed63ac36bb2edc",
    "docs/demo_outputs/recon_radial_brainweb.png": "c7083ef7647d192e26d79121721b50b97e4aa9501b84dc4a54b8a08879d47514",
    "docs/demo_outputs/recon_radial_brainweb.json": "c7e28dd176856034ee0786f0591a6044d7e50c0cb54bb08c7abcf83da20bcf98",
}


def _brain_h5() -> Path | None:
    override = os.environ.get("RRSG_BRAIN_H5")
    path = Path(override) if override else DEFAULT_H5
    return path if path.is_file() else None


def test_pack_samples_keeps_a_marked_location_and_the_ramp_is_rho_dk_dtheta():
    raw = np.zeros((1, 8, 4, 2), dtype=np.complex128)
    raw[0, 3, 1, 0] = 2.0 + 3.0j
    trajectory = np.zeros((3, 8, 4), dtype=np.float64)
    trajectory[0, 3, 1] = 4.5
    trajectory[1, 3, 1] = -1.25
    samples, kx, ky = pack_samples(raw, trajectory)
    assert samples.shape == (2, 32)
    assert samples[0, 1 * 8 + 3] == 2.0 + 3.0j
    assert kx[1, 3] == 4.5
    assert ky[1, 3] == -1.25
    weights = polar_cell_weights(
        np.array([0.0, 3.0]),
        np.array([0.0, 4.0]),
        delta_k=300.0 / 511.0,
        delta_theta=np.pi / 96.0,
    )
    assert weights[0] == 0.0
    rho = 5.0
    assert abs(weights[1] - rho * (300.0 / 511.0) * (np.pi / 96.0)) < 1e-12


def test_enclosed_hole_count_and_layout_guard():
    support = np.ones((5, 5), dtype=bool)
    support[2, 2] = False
    assert enclosed_hole_pixels(support) == 1
    border = np.zeros((5, 5), dtype=bool)
    border[1:4, 1:4] = True
    assert enclosed_hole_pixels(border) == 0
    require_brain_layout((1, 512, 96, 12), (3, 512, 96))
    with pytest.raises(ValueError, match="layout"):
        require_brain_layout((1, 8, 4, 2), (3, 8, 4))


def test_loader_rejects_a_tiny_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / FILE_NAME
    with h5py.File(path, "w") as handle:
        handle.create_dataset("rawdata", data=np.zeros((1, 4, 4, 2), dtype=np.complex64))
        handle.create_dataset("trajectory", data=np.zeros((3, 4, 4), dtype=np.float32))
        handle.create_dataset("Coils", data=np.zeros((2, 4, 4), dtype=np.complex64))
        handle.create_dataset("mask", data=np.zeros((4, 4), dtype=np.float64))
        handle.create_dataset("InScale", data=np.zeros((1, 4, 4), dtype=np.float32))
    from auto_qmri.recon.rrsg_brain import load_rrsg_brain

    with pytest.raises(ValueError, match="layout"):
        load_rrsg_brain(path, check_md5=False)


def test_missing_cli_does_not_download(tmp_path):
    missing = tmp_path / "missing.h5"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_recon_demo.py"),
            "--phantom",
            "rrsg-brain",
            "--h5",
            str(missing),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "does not download" in proc.stdout
    assert FILE_MD5 in proc.stdout
    assert FILE_URL in proc.stdout
    assert not missing.exists()


def test_fetch_constants_and_the_raw_file_are_not_in_git():
    assert FILE_MD5 == "6d52f9fd01c0441f3e680811a6839824"
    assert FILE_BYTES == 53762112
    assert FILE_NAME in FILE_URL
    assert DATASET_DOI == "10.5281/zenodo.3975887"
    assert DATASET_LICENSE == "CC-BY-4.0"
    assert PAPER_DOI == "10.1002/mrm.28569"
    readme = (ROOT / "data" / "rrsg" / "README.md").read_text()
    fetch = (ROOT / "scripts" / "fetch_rrsg_brain.py").read_text()
    ignore = (ROOT / ".gitignore").read_text()
    assert FILE_URL in readme
    assert FILE_MD5 in readme
    assert "CC-BY-4.0" in readme
    assert "heart" in readme
    assert "spiral" in readme
    assert "已复现" not in readme
    assert "已复现" not in fetch
    assert "data/rrsg/*.h5" in ignore
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    assert FILE_NAME not in tracked


def test_committed_record_states_the_mismatches_and_does_not_report_nrmse():
    committed = json.loads(RECORD.read_text())
    raw = RECORD.read_text()
    reconstruction = RECON.read_text()
    section = reconstruction.split("### Unofficial RRSG radial brain", 1)[1]
    section = section.split("## Phantom parameters", 1)[0]
    assert section.strip().startswith("This section cites")
    assert "partial-volume-freeze.md" in section
    assert FREEZE_SHA256 in section
    assert hashlib.sha256(FREEZE.read_bytes()).hexdigest() == FREEZE_SHA256
    assert committed["freeze"]["sha256"] == FREEZE_SHA256
    assert committed["ground_truth"] is False
    assert committed["nrmse"] is None
    assert committed["official_qmri_nmae"] is False
    assert committed["replaces_brainweb_phantom"] is False
    assert "nrmse_magnitude" not in raw
    assert committed["mismatches"] == list(MISMATCHES)
    assert committed["stopping_rule"] == STOPPING_RULE
    assert committed["cross_runner"] == CROSS_RUNNER_NOTE
    assert committed["cg"]["recorded_iteration"] == 80
    assert committed["cg"]["hit_tolerance"] is False
    assert committed["cg"]["residual_argmin_iteration"] == 75
    assert committed["cg"]["residual_argmin_is_recorded_image"] is False
    assert committed["cg"]["tikhonov"] == 0.0
    assert committed["density_compensation"]["used_in_cg"] is False
    assert committed["density_compensation"]["maier_dcf"] is False
    assert committed["sensitivities"]["known_synthetic_brainweb_maps"] is False
    assert committed["sensitivities"]["hdf5_coils_dataset_used"] is False
    assert committed["sensitivities"]["enclosed_hole_pixels"] == 0
    assert committed["unused_datasets"]["Coils"]["shape"] == [12, 680, 680]
    assert committed["unused_datasets"]["InScale"]["shape"] == [1, 300, 300]
    assert committed["attribution"]["license"] == "CC-BY-4.0"
    assert committed["attribution"]["md5"] == FILE_MD5
    assert "Maier, Oliver" in committed["attribution"]["creators"]
    for phrase in MISMATCHES:
        assert phrase in section
    assert STOPPING_RULE in section
    assert CROSS_RUNNER_NOTE in section
    for value in (
        committed["cg"]["relative_residual"],
        committed["cg"]["residual_at_argmin"],
        committed["cg"]["data_residual_recorded"],
        committed["trajectory"]["radius_min"],
        committed["trajectory"]["delta_k_per_fov"],
        committed["magnitude_inside_support"]["cg_recorded"]["max"],
        committed["density_compensation"]["constant_image_mean"]["real"],
    ):
        assert json.dumps(float(value)) in section
    assert "6.387302447304308e-05" in section
    assert "not a cross-runner identity" in section
    assert "python scripts/fetch_rrsg_brain.py" in section
    assert "python scripts/run_recon_demo.py --phantom rrsg-brain" in section
    assert "docs/demo_outputs/recon_rrsg_brain.json" in section
    assert "docs/demo_outputs/recon_rrsg_brain.png" in section
    assert "已复现" not in raw
    assert "已复现" not in reconstruction
    assert "已复现" not in README.read_text()
    assert "closer to a real brain" not in reconstruction
    demo = README.read_text().split("## Demo", 1)[1].split("## Limits", 1)[0]
    assert "recon_rrsg_brain" not in demo
    assert "rawdata_brain_radial" not in demo
    assert demo.index("demo_preview.gif") < demo.index("sequence_waveform.png")
    assert demo.index("sequence_waveform.png") < demo.index("method_schematic.png")
    assert demo.index("method_schematic.png") < demo.index("demo_overview.png")
    assert "not a clinical diagnostic tool, and not in-vivo or scanner validation." in demo
    assert "Map comparisons are not painted for looks" in demo
    readme = README.read_text()
    assert "MTsat R² is **0.9997** (JSON **0.999747**), not 1.000." in readme
    assert "| T1 | 0.0109 | +0.00042 s | 0.9981 |" in demo
    later = (ROOT / "docs" / "next-increments.md").read_text()
    assert "partial-volume-freeze.md" in later
    assert "Golden-angle radial sampling" in later
    assert "Cartesian identity Tikhonov" in later
    assert "Maier et al.'s DCF" in later
    assert "heart" in later
    source = (ROOT / "auto_qmri" / "recon" / "rrsg_brain.py").read_text()
    assert "已复现" not in source
    assert "MRzeroCore" not in source
    assert "isochromat_sim" not in source


def test_figure_is_the_recorded_png_and_official_assets_are_unchanged():
    assert FIGURE.is_file()
    assert hashlib.sha256(FIGURE.read_bytes()).hexdigest() == FIGURE_SHA256
    image = plt.imread(FIGURE)
    assert image.ndim == 3
    assert image.shape[0] >= 600
    assert image.shape[1] >= 900
    for rel, digest in OFFICIAL_SHA256.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest


def test_fresh_run_stays_inside_the_recorded_bands():
    path = _brain_h5()
    if path is None:
        pytest.skip(
            "RRSG brain HDF5 is absent. Fetch it with python scripts/fetch_rrsg_brain.py. "
            "This test does not download it."
        )
    committed = json.loads(RECORD.read_text())
    fresh_run = run_rrsg_brain(path)
    fresh = rrsg_brain_document(fresh_run)
    assert fresh["nrmse"] is None
    assert fresh["ground_truth"] is False
    assert fresh["cg"]["recorded_iteration"] == 80
    assert fresh["cg"]["hit_tolerance"] is False
    assert fresh["sensitivities"]["enclosed_hole_pixels"] == 0
    assert fresh["sensitivities"]["support_pixels"] == committed["sensitivities"]["support_pixels"]
    assert fresh["mismatches"] == committed["mismatches"]
    assert abs(fresh["cg"]["relative_residual"] - committed["cg"]["relative_residual"]) <= RESIDUAL_ABSOLUTE_TOL
    assert abs(fresh["cg"]["residual_at_argmin"] - committed["cg"]["residual_at_argmin"]) <= RESIDUAL_ABSOLUTE_TOL
    for got, stored in zip(
        fresh["cg"]["relative_residual_history"],
        committed["cg"]["relative_residual_history"],
    ):
        assert abs(float(got) - float(stored)) <= HISTORY_ABSOLUTE_TOL
    for kind, tol in (
        ("gridding", GRIDDING_PERCENTILE_RELATIVE_TOL),
        ("cg_recorded", CG_PERCENTILE_RELATIVE_TOL),
    ):
        for key in ("p50", "p99", "max"):
            got = fresh["magnitude_inside_support"][kind][key]
            stored = committed["magnitude_inside_support"][kind][key]
            assert abs(got - stored) <= tol * abs(stored)
