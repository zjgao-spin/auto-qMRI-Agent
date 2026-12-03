"""Cartesian CG-SENSE on the processed BrainWeb hero slice.

The slice is a digital phantom. It is not in-vivo and it is not a patient.
This is not a reproduction of Pruessmann et al., MRM 2001, or of Maier et al.,
MRM 2021.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from auto_qmri.brainweb_phantom import build_digital_brain_phantom
from auto_qmri.recon.brainweb_cgsense import (
    brainweb_figure_text,
    brainweb_metrics_document,
    hero_npz_path,
    processed_brainweb_phantom,
    run_brainweb_cartesian_cgsense,
)
from auto_qmri.recon.cgsense import DEMO_SEED

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_metrics.json"
FIGURE = ROOT / "docs" / "demo_outputs" / "recon_cgsense_brainweb_overview.png"
README = ROOT / "README.md"

# qMRI hero artifacts. Preview, overview, and metrics.json match the official
# BrainWeb run. Waveform and schematic stay byte-for-byte.
QMRI_SHA256 = {
    "docs/demo_outputs/demo_preview.gif": "cc5187573679be300b42cf254d7b98492c66c18928673a5c68c1b611ca9c0274",
    "docs/demo_outputs/sequence_waveform.png": "9904b9d10e44d6b03acaae23617c82d39623fd288a3054f311369ce9aee82e6d",
    "docs/demo_outputs/method_schematic.png": "2fc31c4deff36b741fd93ba2b15bbb2c22b3420269785b289e1fccfe689bfa8f",
    "docs/demo_outputs/demo_overview.png": "bcc8952f82c56715b19491b0317921e39e1faf5710a899242063aa2b360d2da7",
    "docs/demo_outputs/metrics.json": "c9b1b2bcf451520c514fc461a95e9df6a5aab4f5bb1519f3857720cbb4624ba9",
}


@pytest.fixture(scope="module")
def brain_run():
    return run_brainweb_cartesian_cgsense()


def test_processed_grid_is_the_hero_slice_with_an_empty_even_crop(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTO_QMRI_BRAIN_NPZ", str(tmp_path / "other.npz"))
    cropped, info = processed_brainweb_phantom()
    full = build_digital_brain_phantom(hero_npz_path())
    assert info["subject"] == 4
    assert info["slice_idx"] == 182
    assert info["plane"] == "axial"
    assert info["inplane_subsample"] == 2
    assert info["further_downsample_factor"] == 1
    assert info["interpolation"] == "none"
    assert info["stored_shape_anterior_up"] == [217, 181]
    assert info["recon_shape"] == [216, 180]
    assert info["rows_dropped"] == 1 and info["cols_dropped"] == 1
    assert info["native_shape_xyz"] == [362, 434, 362]
    assert info["voxel_mm"] == 1.0
    assert np.array_equal(cropped.PD, full.PD[:216, :180])
    assert np.array_equal(cropped.labels, full.labels[:216, :180])
    assert not np.any(full.mask[-1] > 0)
    assert not np.any(full.mask[:, -1] > 0)
    assert "subject 04" in info["source"]
    center = cropped.labels[54:162, 45:135]
    assert {1, 2, 3} <= set(int(v) for v in np.unique(center))
    ys, xs = np.nonzero(cropped.mask > 0)
    assert ys.max() - ys.min() > 140
    assert xs.max() - xs.min() > 110


def test_brainweb_run_matches_the_committed_record(brain_run):
    fresh = brainweb_metrics_document(brain_run)
    committed = json.loads(METRICS.read_text())
    # The object is analytic and its bytes match on every NumPy CPU kernel
    # checked. Reconstructed magnitude bytes follow the kernel: x86-64-v3 and
    # x86-64-v4 disagree in the last bits, which changes SHA-256. The committed
    # hashes remain the v4 record. Scalar errors are the cross-runner lock.
    # The kernel gap on the residual is about 1e-23; 1e-18 still sits far
    # below the 1e-8 CG tolerance. Figure text formats that residual to one
    # significant digit, so the caption stays the same.
    assert fresh["magnitude_sha256"]["object"] == committed["magnitude_sha256"]["object"]
    assert fresh["figure_text"] == committed["figure_text"]
    for key, value in fresh["nrmse_magnitude_inside_brain"].items():
        assert abs(value - committed["nrmse_magnitude_inside_brain"][key]) < 1e-12
    assert fresh["noise"]["sigma"] == committed["noise"]["sigma"]
    for key, value in committed["cg"].items():
        if key == "relative_residual":
            assert abs(fresh["cg"][key] - value) < 1e-18
        else:
            assert fresh["cg"][key] == value
    assert committed["protocol"]["acceleration"] == 2
    assert committed["protocol"]["seed"] == DEMO_SEED
    assert committed["protocol"]["matrix_ny"] == 216
    assert committed["protocol"]["matrix_nx"] == 180
    assert committed["processing"]["further_downsample_factor"] == 1
    assert committed["processing"]["inplane_subsample"] == 2
    assert "processed" in committed["nrmse_reference"]
    assert "216×180" in committed["nrmse_reference"]
    assert "217×181" in committed["nrmse_reference"]
    assert committed["cg"]["hit_tolerance"] is True
    assert committed["cg"]["tikhonov"] == 0.0
    assert committed["trajectory"]["ky_err_per_m"] < 1e-6
    bin_x = 1.0 / committed["protocol"]["fov_x_m"]
    assert committed["trajectory"]["kx_err_per_m"] < 1e-3 * bin_x
    assert "not in-vivo" in committed["scope"]
    assert "not a patient" in committed["scope"]
    assert "Not an MRzero isochromat simulation" in committed["scope"]
    assert "Not a reproduction of Pruessmann" in committed["claim"]
    assert "Not a reproduction of Maier" in committed["claim"]
    assert "BrainWeb" not in committed["not_done"]
    nrmse = committed["nrmse_magnitude_inside_brain"]
    assert nrmse["cg_sense"] < nrmse["zero_filled_roemer"] / 5
    assert nrmse["fully_sampled_roemer"] < nrmse["cg_sense"] < 0.05
    assert nrmse["zero_filled_roemer"] > 0.2
    text = brainweb_figure_text(brain_run)
    joined = "\n".join(
        [text["suptitle"], text["note"], text["waveform_title"], text["schematic_title"]]
    )
    for phrase in (
        "216×180",
        "217×181",
        "subsample 2",
        "factor 1",
        "No interpolation",
        "processed grid",
        "Not in-vivo",
        "Not a patient",
        "Not an MRzero isochromat simulation",
        "Not a reproduction of that paper or of Maier et al., MRM 2021",
    ):
        assert phrase in joined


def test_readme_reports_the_brainweb_grid_and_does_not_claim_a_reproduction():
    readme = README.read_text()
    assert "已复现" not in readme
    reconstruction = (ROOT / "docs" / "reconstruction.md").read_text()
    section = reconstruction.split("### BrainWeb hero slice", 1)[1].split("## Phantom parameters", 1)[0]
    committed = json.loads(METRICS.read_text())
    nrmse = committed["nrmse_magnitude_inside_brain"]
    for key in ("fully_sampled_roemer", "zero_filled_roemer", "cg_sense"):
        assert f"{nrmse[key]:.4f}" in section
        assert json.dumps(nrmse[key]) in section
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
    kx = committed["trajectory"]["kx_err_per_m"]
    ky_err = committed["trajectory"]["ky_err_per_m"]
    bin_frac = kx * committed["protocol"]["fov_x_m"]
    assert f"{kx:.2e}" in section
    assert json.dumps(kx) in section
    assert f"{ky_err:.2e}" in section
    assert json.dumps(ky_err) in section
    assert f"{bin_frac:.2e}" in section
    for phrase in (
        "not in-vivo",
        "not a patient",
        "not a clinical diagnostic tool, and not in-vivo or scanner validation",
        "not a reproduction of Pruessmann et al., MRM 2001",
        "not a reproduction of Maier et al., MRM 2021",
        "not an MRzero isochromat simulation",
        "Cartesian FFT case with known sensitivities",
        "216×180",
        "217×181",
        "in-plane subsample 2",
        "further downsample factor is **1**",
        "no interpolation",
        "processed grid",
        "seed 42",
        "docs/demo_outputs/recon_cgsense_brainweb_overview.png",
        "docs/demo_outputs/recon_cgsense_brainweb_metrics.json",
        "No Tikhonov term",
    ):
        assert phrase in section
    # The qMRI demo block is still the three official panels, ahead of this recon.
    demo = readme.split("## Demo", 1)[1].split("## Limits", 1)[0]
    assert demo.index("demo_preview.gif") < demo.index("sequence_waveform.png")
    assert "recon_cgsense_brainweb" not in demo


def test_joint_figure_exists_and_qmri_hero_files_are_unchanged():
    assert FIGURE.is_file()
    assert FIGURE.stat().st_size > 50_000
    image = plt.imread(FIGURE)
    assert image.shape[0] >= 800
    assert image.shape[1] >= 1000
    assert image.ndim == 3
    assert not (FIGURE.parent / "_cgsense_waveform.png").exists()
    assert not (FIGURE.parent / "_cgsense_schematic.png").exists()
    recon_dir = ROOT / "auto_qmri" / "recon"
    for path in recon_dir.glob("*.py"):
        text = path.read_text()
        assert "MRzeroCore" not in text
        assert "isochromat_sim" not in text
        assert "已复现" not in text
    for rel, digest in QMRI_SHA256.items():
        data = (ROOT / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
