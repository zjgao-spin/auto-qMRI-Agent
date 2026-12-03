"""Centric k-space filling on the processed BrainWeb slice.

The 216×180 figure is locked by hash. A 16×16 point isochromat is the live
MRzero check that the IFFT peak is the voxel that was simulated.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pypulseq as pp

from auto_qmri.brainweb_phantom import (
    build_digital_brain_phantom,
    partial_volume_compartments,
)
from auto_qmri.kspace_process import (
    DEMO_FLIP_DEG,
    DEMO_TR_S,
    QMRI_HERO_SHA256,
    acquisition_k_errors,
    assemble_kspace,
    build_centric_spoiled_gre,
    cartesian_ifft,
    centric_linear_indices,
    ernst_of_compartments,
    kspace_floor,
    ky_offsets,
    log_kspace,
    mrzero_system,
    readout_flat_time,
    run_encoded_gre,
    spoiled_gre_ernst_echo,
    spoiler_duration,
    stride_brainweb,
)
from tests.test_demo_preview import gif_frame_delays_cs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs"
README = ROOT / "README.md"
GIF = OUT / "kspace_process_brainweb.gif"
PNG = OUT / "kspace_process_brainweb_keyframes.png"
METRICS = OUT / "kspace_process_brainweb_metrics.json"

# Byte locks of the files this increment commits. A later regeneration has to
# update both the files and these digests together.
OUTPUT_SHA256 = {
    "docs/demo_outputs/kspace_process_brainweb.gif": "1a9c0e6dd1ac1987a1c891f4db17ee66aa09a43b43a9b4a70fc134adc7d759ef",
    "docs/demo_outputs/kspace_process_brainweb_keyframes.png": "36be835a62475203db8e8e1776d10cc777d0cfaf337a667436b74f7ae6ffe584",
    "docs/demo_outputs/kspace_process_brainweb_metrics.json": "7072fbb8d24c45dfbfe5cce8022c9f4eaab5456ae014e3c1cb3be2423463f7a2",
}

# Independent copy of the qMRI hero lock. The module constant is checked
# against this one so editing only the module does not move the lock.
HERO_SHA256 = {
    "docs/demo_outputs/demo_preview.gif": "dbf936fa0cd0ac8469c43e6a3c3b021ba561e026c525145fb9ab4147aa1e1ce2",
    "docs/demo_outputs/sequence_waveform.png": "9904b9d10e44d6b03acaae23617c82d39623fd288a3054f311369ce9aee82e6d",
    "docs/demo_outputs/method_schematic.png": "2fc31c4deff36b741fd93ba2b15bbb2c22b3420269785b289e1fccfe689bfa8f",
    "docs/demo_outputs/demo_overview.png": "3c0ab842e674c3bfdb6dd2bdb04e330669f75a8257e9b70ebef6be689f87609a",
    "docs/demo_outputs/metrics.json": "aa2542e4a44b9b78bdd3c5626f6913a333fb95054cd64ddbfaabe272d0dbe78d",
}


def test_centric_order_starts_at_dc_and_ends_on_the_unpaired_negative_line():
    order = centric_linear_indices(108)
    offsets = ky_offsets(order, 108)
    assert offsets[0] == 0
    assert list(offsets[:5]) == [0, 1, -1, 2, -2]
    assert offsets[-1] == -54
    assert order[0] == 54
    assert order[-1] == 0
    assert set(order.tolist()) == set(range(108))
    assert round(readout_flat_time(90) * 1e6) == 2520
    order_216 = centric_linear_indices(216)
    offsets_216 = ky_offsets(order_216, 216)
    assert offsets_216[0] == 0
    assert offsets_216[-1] == -108
    assert round(readout_flat_time(180) * 1e6) == 2520


def test_partial_kspace_uses_the_full_acquisition_floor_and_the_ifft_does_not_roll():
    order = centric_linear_indices(8)
    lines = np.ones((8, 4), dtype=np.complex64)
    full = assemble_kspace(lines, order, 8, 4, 8)
    partial = assemble_kspace(lines, order, 8, 4, 1)
    floor = kspace_floor(full)
    shown = log_kspace(partial, floor)
    missing = np.ones(8, dtype=bool)
    missing[int(order[0])] = False
    assert np.all(shown[missing] == np.log10(floor))
    full_log = log_kspace(full, floor)
    assert shown.min() == full_log.min()
    assert shown.max() <= full_log.max()
    dc = np.zeros((8, 8), dtype=np.complex128)
    dc[4, 4] = 1.0
    image = cartesian_ifft(dc)
    assert np.allclose(image, image[0, 0])
    assert "np.roll" not in cartesian_ifft.__doc__


def test_brainweb_sequence_adc_is_on_the_fft_grid_and_gz_is_absent(tmp_path):
    committed = json.loads(METRICS.read_text())
    protocol = committed["protocol"]
    ny, nx = int(protocol["matrix_ny"]), int(protocol["matrix_nx"])
    fov_y, fov_x = float(protocol["fov_y_m"]), float(protocol["fov_x_m"])
    n_dummy = int(protocol["n_dummy"])
    order = centric_linear_indices(ny)
    seq = build_centric_spoiled_gre(nx, ny, fov_x, fov_y, order, n_dummy=n_dummy)
    path = tmp_path / "centric.seq"
    seq.write(str(path))
    ok, errors = seq.check_timing()
    assert ok, errors[:3]
    reread = pp.Sequence(mrzero_system())
    reread.read(str(path))
    grid = acquisition_k_errors(
        reread, nx=nx, ny=ny, fov_x=fov_x, fov_y=fov_y, order=order, n_dummy=n_dummy
    )
    assert grid["kx_err_per_m"] == committed["trajectory"]["kx_err_per_m"]
    assert grid["ky_err_per_m"] == committed["trajectory"]["ky_err_per_m"]
    assert grid["kz_max_abs_per_m"] == 0.0
    assert grid["te_s"] == protocol["te_s"]
    duration = float(reread.duration()[0])
    played = duration / (n_dummy + ny)
    assert played == protocol["played_tr_s"]
    # Six events per TR: RF, prephaser, readout, rewind, spoiler, delay.
    spoil = reread.get_block(5)
    assert abs(float(pp.calc_duration(spoil)) - protocol["spoil_duration_s"]) < 1e-12
    assert spoiler_duration(2.0 * nx / fov_x, mrzero_system()) == protocol["spoil_duration_s"]
    wave, *_ = reread.waveforms_and_times(append_RF=True)
    gz = np.asarray(wave[2])
    assert gz.shape[-1] == 0 or not np.any(np.abs(gz[1]) > 0)


def test_stride_of_the_processed_slice_keeps_the_216_by_180_grid_without_interpolation():
    coarse = stride_brainweb(2)
    coarse_info = coarse["processing"]
    assert coarse["pd"].shape == (108, 90)
    assert coarse_info["further_downsample_factor"] == 2
    assert coarse_info["voxel_mm"] == 2.0
    assert "skipped voxels are not copied" in coarse_info["stride"]
    grid = stride_brainweb(1)
    info = grid["processing"]
    assert grid["pd"].shape == (216, 180)
    assert info["further_downsample_factor"] == 1
    assert info["interpolation"] == "none"
    assert info["averaging"] == "none"
    assert info["voxel_mm"] == 1.0
    assert info["processed_shape_216"] == [216, 180]
    assert info["stored_shape_anterior_up"] == [217, 181]
    assert info["inplane_subsample"] == 2
    assert info["fov_y_m"] == 0.216
    assert info["fov_x_m"] == 0.18
    assert "no further stride" in info["stride"]
    assert "not the native 0.5 mm volume" in info["stride"]
    center = grid["labels"][40:160, 40:140]
    for label in (1, 2, 3):
        assert np.any(center == label)


def test_partial_volume_splits_mixed_voxels_and_leaves_the_hero_paint_alone():
    """The k-space object sums tissue channels. The hero T1 map stays one value per label."""
    hero = build_digital_brain_phantom()
    for label in (1, 2, 3):
        values = hero.T1[hero.labels == label]
        assert np.unique(values).size == 1

    synthetic_wm = np.array([[0.70, 0.35], [0.0, 0.005]], dtype=np.float32)
    synthetic_gm = np.array([[0.0, 0.40], [0.80, 0.0]], dtype=np.float32)
    synthetic_csf = np.array([[0.0, 0.0], [0.0, 0.50]], dtype=np.float32)
    synthetic = {
        item["name"]: item
        for item in partial_volume_compartments(synthetic_wm, synthetic_gm, synthetic_csf)
    }
    assert np.isclose(synthetic["WM"]["pd"][0, 0], np.float32(0.70) * np.float32(0.85))
    assert synthetic["GM"]["pd"][0, 0] == 0.0
    assert synthetic["CSF"]["pd"][0, 0] == 0.0
    assert np.isclose(synthetic["WM"]["pd"][0, 1], np.float32(0.35) * np.float32(0.85))
    assert np.isclose(synthetic["GM"]["pd"][0, 1], np.float32(0.40) * np.float32(0.80))
    assert synthetic["WM"]["pd"][1, 1] == 0.0
    assert np.isclose(synthetic["CSF"]["pd"][1, 1], np.float32(0.50))
    assert synthetic["WM"]["t1"] == np.float32(1.0 / 0.9)
    assert synthetic["GM"]["t2"] == np.float32(0.1)
    assert synthetic["CSF"]["t2"] == np.float32(1.0 / 3.0)

    grid = stride_brainweb(1)
    compartments = grid["compartments"]
    names = [item["name"] for item in compartments]
    assert names == ["WM", "GM", "CSF"]
    occupied = np.stack([item["pd"] > 0 for item in compartments])
    n_iso = int(occupied.sum())
    labeled = int(np.count_nonzero(grid["labels"] > 0))
    assert n_iso > labeled
    n_multi = int(np.count_nonzero(occupied.sum(axis=0) >= 2))
    assert n_multi > 1000
    summary = grid["processing"]["partial_volume"]
    assert summary["n_isochromats_total"] == n_iso
    assert "TissueDict.build" in summary["model"]
    assert "no within-class" in summary["single_compartment"].lower() or "one T1" in summary["single_compartment"]
    assert "fat" in summary["omitted"]
    # Winner-take-all T1 on this grid is still the hero paint. The image is not.
    for label in (1, 2, 3):
        assert np.unique(grid["t1"][grid["labels"] == label]).size == 1
    reference = ernst_of_compartments(
        compartments, grid["pd"].shape, DEMO_FLIP_DEG, DEMO_TR_S, 0.002447
    )
    painted = np.zeros(grid["pd"].shape, dtype=np.float64)
    brain = grid["labels"] > 0
    painted[brain] = spoiled_gre_ernst_echo(
        grid["pd"][brain], grid["t1"][brain], grid["t2"][brain], DEMO_FLIP_DEG, DEMO_TR_S, 0.002447
    )
    mixed = occupied.sum(axis=0) >= 2
    gap = np.abs(reference[mixed] - painted[mixed]) / np.maximum(painted[mixed], 1e-8)
    assert float(np.median(gap)) > 0.02
    only_wm = occupied[0] & ~occupied[1] & ~occupied[2]
    only_echo = spoiled_gre_ernst_echo(
        compartments[0]["pd"][only_wm],
        compartments[0]["t1"],
        compartments[0]["t2"],
        DEMO_FLIP_DEG,
        DEMO_TR_S,
        0.002447,
    )
    assert np.allclose(reference[only_wm], only_echo, rtol=1e-6, atol=1e-8)
    # Sub-threshold channels still sit in the painted PD, so a single-compartment
    # voxel is close to the hero paint and is not a new relaxation.
    pure_gap = np.abs(reference[only_wm] - painted[only_wm]) / np.maximum(painted[only_wm], 1e-8)
    assert float(np.median(pure_gap)) < 0.01
    assert float(np.max(pure_gap)) < 0.03


def test_colocated_compartments_are_not_the_winner_relaxation(tmp_path):
    """Two tissues at one voxel. The echo follows the sum, not the winner's T1."""
    ny = nx = 8
    y, x = 3, 5
    wm = np.zeros((ny, nx), dtype=np.float32)
    gm = np.zeros((ny, nx), dtype=np.float32)
    wm[y, x] = np.float32(0.4)
    gm[y, x] = np.float32(0.3)
    labels = np.zeros((ny, nx), dtype=np.int32)
    labels[y, x] = 2
    t1 = np.ones((ny, nx), dtype=np.float32)
    t2 = np.full((ny, nx), 0.1, dtype=np.float32)
    t1[y, x] = np.float32(1.0 / 0.9)
    t2[y, x] = np.float32(1.0 / 14.0)
    compartments = partial_volume_compartments(wm, gm, np.zeros((ny, nx), dtype=np.float32))
    both = run_encoded_gre(
        wm + gm,
        t1,
        t2,
        labels,
        voxel_m_y=0.002,
        voxel_m_x=0.002,
        seq_path=tmp_path / "both.seq",
        n_dummy=80,
        seed=42,
        compartments=compartments,
    )
    assert both["n_voxels"] == 2
    assert both["prepass_warnings"] == []
    assert set(both["probes"]) == {"WM", "GM"}
    image = np.abs(both["image"])
    peak = np.unravel_index(int(np.argmax(image)), image.shape)
    assert peak == (y, x)
    reference = ernst_of_compartments(
        compartments,
        (ny, nx),
        both["flip_deg"],
        both["played_tr_s"],
        both["grid"]["te_s"],
    )
    winner = spoiled_gre_ernst_echo(
        float(wm[y, x] * 0.85 + gm[y, x] * 0.80),
        float(t1[y, x]),
        float(t2[y, x]),
        both["flip_deg"],
        both["played_tr_s"],
        both["grid"]["te_s"],
    )
    got = float(image[y, x])
    assert abs(got - reference[y, x]) / reference[y, x] < 0.05
    assert abs(got - winner) / winner > 0.05


def test_point_isochromat_peaks_on_its_voxel(tmp_path):
    ny = nx = 16
    y, x = 4, 10
    pd = np.zeros((ny, nx), dtype=np.float32)
    t1 = np.ones((ny, nx), dtype=np.float32)
    t2 = np.full((ny, nx), 0.1, dtype=np.float32)
    labels = np.zeros((ny, nx), dtype=np.int32)
    pd[y, x] = 1.0
    t1[y, x] = np.float32(1.0 / 0.9)
    t2[y, x] = np.float32(1.0 / 14.0)
    labels[y, x] = 2
    result = run_encoded_gre(
        pd,
        t1,
        t2,
        labels,
        voxel_m_y=0.002,
        voxel_m_x=0.002,
        seq_path=tmp_path / "point.seq",
        n_dummy=8,
        seed=42,
    )
    image = np.abs(result["image"])
    peak = np.unravel_index(int(np.argmax(image)), image.shape)
    assert peak == (y, x)
    others = image.copy()
    others[y, x] = 0.0
    assert image[y, x] > 5.0 * float(np.max(others))
    assert result["n_voxels"] == 1
    assert result["grid"]["kz_max_abs_per_m"] == 0.0
    assert result["prepass_warnings"] == []


def test_committed_outputs_match_their_locks_and_the_gif_loops():
    for rel, digest in OUTPUT_SHA256.items():
        data = (ROOT / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
    data = GIF.read_bytes()
    assert data[:6] == b"GIF89a"
    width, height = struct.unpack_from("<HH", data, 6)
    assert (width, height) == (1140, 450)
    delays = gif_frame_delays_cs(data)
    assert delays == [8] * 216
    assert b"NETSCAPE2.0\x03\x01\x00\x00\x00" in data
    committed = json.loads(METRICS.read_text())
    assert committed["magnitude_sha256"] == "b8226a79c503feae8fd47d8702277cfb68b410e6201f073ed391ea28e3627aaa"
    assert committed["kspace_magnitude_sha256"] == "2a14a0c6f86a0633c228a26a7c6fa817cbf99f33a0de5241dc96d0ed19501744"
    assert committed["mrzero"]["version"] == "1.6.1"
    partial = committed["processing"]["partial_volume"]
    assert committed["mrzero"]["n_voxels"] == partial["n_isochromats_total"] == 33412
    assert partial["n_isochromats"] == {"WM": 11394, "GM": 13427, "CSF": 8591}
    assert partial["n_voxels_by_compartment_count"]["1"] == 7300
    assert partial["per_tissue"]["WM"]["n_single_compartment"] == 4404
    assert "within-class" in partial["single_compartment"]
    assert "fat" in partial["omitted"]
    assert committed["mrzero"]["n_states"] == 140199
    assert committed["mrzero"]["prepass_warnings"] == []
    assert committed["mrzero"]["nyquist_per_m"] == [500.0, 500.0, 500.0]
    assert committed["protocol"]["n_dummy"] == 433
    assert committed["protocol"]["matrix_ny"] == 216
    assert committed["protocol"]["matrix_nx"] == 180
    assert committed["protocol"]["gz"] == "not played"
    assert committed["protocol"]["slice_selection"] == "none"
    assert committed["processing"]["further_downsample_factor"] == 1
    assert committed["processing"]["voxel_mm"] == 1.0
    assert committed["processing"]["unlabeled_pd_voxels_not_simulated"] == 6
    assert committed["display"]["image_vmin"] == 0.0
    means = committed["tissue_mean_magnitude"]
    assert means["background"] < 0.01 * means["GM"]
    assert means["CSF"] < means["GM"] < means["WM"]
    assert means["WM"] / means["CSF"] > 1.8
    probe = committed["steady_state"]["probe"]["tissues"]
    for name in ("GM", "WM", "CSF"):
        assert probe[name]["echo_ptp_over_mean"] < 0.01
        assert probe[name]["phase_ptp_deg"] < 1.0
    assert committed["ernst_comparison"]["nrmse_inside_brain_mask"] < 0.05
    assert "not a reproduction" in committed["claim"].lower() or "Not a reproduction" in committed["claim"]


def test_readme_quotes_the_json_and_keeps_the_honesty_lines():
    readme = README.read_text()
    assert "已复现" not in readme
    kspace = (ROOT / "docs" / "kspace-filling.md").read_text()
    section = kspace.split("## K-space filling", 1)[1].split("## Tests", 1)[0]
    committed = json.loads(METRICS.read_text())
    played_ms = committed["protocol"]["played_tr_s"] * 1e3
    echo_ms = committed["protocol"]["te_s"] * 1e3
    assert f"{played_ms:.2f}" in section
    assert f"{echo_ms:.2f}" in section
    assert json.dumps(committed["protocol"]["played_tr_s"]) in section
    assert json.dumps(committed["protocol"]["te_s"]) in section
    kx = committed["trajectory"]["kx_err_per_m"]
    ky_err = committed["trajectory"]["ky_err_per_m"]
    assert f"{kx:.2e}" in section
    assert json.dumps(kx) in section
    assert f"{ky_err:.2e}" in section
    assert json.dumps(ky_err) in section
    assert f"{kx * committed['protocol']['fov_x_m']:.2e}" in section
    assert f"{ky_err * committed['protocol']['fov_y_m']:.2e}" in section
    for name, value in committed["tissue_mean_magnitude"].items():
        assert json.dumps(value) in section
        assert name in ("background", "GM", "WM", "CSF")
    for name in ("GM", "WM", "CSF"):
        assert json.dumps(committed["tissue_magnitude_spread"][name]["cv"]) in section
    assert json.dumps(committed["tissue_magnitude_spread"]["WM"]["p05"]) in section
    assert json.dumps(committed["tissue_magnitude_spread"]["WM"]["p95"]) in section
    partial = committed["processing"]["partial_volume"]
    for name in ("WM", "GM", "CSF"):
        assert json.dumps(partial["per_tissue"][name]["single_compartment_pd_cv"]) in section
        assert str(partial["per_tissue"][name]["n_single_compartment"]) in section
    assert json.dumps(committed["display"]["kspace_floor"]) in section
    assert json.dumps(committed["display"]["image_vmax"]) in section
    assert json.dumps(committed["protocol"]["spoil_duration_s"]) in section
    assert json.dumps(committed["ernst_comparison"]["nrmse_inside_brain_mask"]) in section
    for name, value in committed["ernst_comparison"]["tissue_mean_ernst"].items():
        assert json.dumps(value) in section
    for name, item in committed["steady_state"]["probe"]["tissues"].items():
        assert json.dumps(item["echo_ptp_over_mean"]) in section
        assert json.dumps(item["phase_ptp_deg"]) in section
        assert json.dumps(item["echo_over_ernst"]) in section
    assert committed["magnitude_sha256"] in section
    assert committed["kspace_magnitude_sha256"] in section
    for phrase in (
        "216×180",
        "217×181",
        "further downsample factor here is **1**",
        "no interpolation",
        "1.0 mm",
        "not the native 0.5 mm volume",
        "33412",
        "TissueDict.build",
        "TissueDict.combine",
        "within-class",
        "not a within-class T1 map",
        "4404",
        "7300",
        "11616",
        "960",
        "Fat, muscle, skin, skull, vessels",
        "433",
        "140199",
        "72 dummy TRs leave that echo moving",
        "seed 42",
        "python scripts/run_kspace_process.py --seed 42",
        "Gz is not played",
        "instantaneous rotation",
        "no slice selection",
        "not in the animation",
        "not in-vivo",
        "not a patient",
        "not a patient-specific digital twin",
        "not a clinical diagnostic tool",
        "not a brain",
        "not MT, MTR, MTsat, or qMT",
        "not a quantitative fit",
        "not a reproduction of a paper",
        "point isochromats",
        "compute_graph",
        "execute_graph",
        "MRzero-Core",
        "AGPL-3.0",
        "MIT",
        "ifftshift(ifft2(fftshift(K)))",
        "no roll",
        "grayscale",
        "nearest-neighbour",
        "fixed window",
        "isocenter",
        "less than 1% in magnitude and less than 1 degree in phase",
        "500 cycles/m",
        "Pillow 13.0.0",
        "docs/demo_outputs/kspace_process_brainweb.gif",
        "docs/demo_outputs/kspace_process_brainweb_keyframes.png",
        "docs/demo_outputs/kspace_process_brainweb_metrics.json",
        "docs/demo_outputs/sequence_waveform.png",
    ):
        assert phrase in section, phrase
    demo = readme.split("## Demo", 1)[1].split("## Limits", 1)[0]
    assert "kspace_process_brainweb" not in demo
    assert demo.index("demo_preview.gif") < demo.index("sequence_waveform.png")


def test_hero_files_and_recon_package_are_unchanged_and_this_path_calls_mrzero():
    assert HERO_SHA256 == QMRI_HERO_SHA256
    for rel, digest in HERO_SHA256.items():
        data = (ROOT / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
    recon = ROOT / "auto_qmri" / "recon"
    for path in recon.glob("*.py"):
        text = path.read_text()
        assert "MRzeroCore" not in text
        assert "isochromat_sim" not in text
    source = (ROOT / "auto_qmri" / "kspace_process.py").read_text()
    assert "MRzeroCore" in source
    assert "execute_graph" in source
    assert "compute_graph" in source
    assert "已复现" not in source
