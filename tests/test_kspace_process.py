"""Centric k-space filling on a strided BrainWeb slice.

The 108×90 figure is locked by hash. A 16×16 point isochromat is the live
MRzero check that the IFFT peak is the voxel that was simulated.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pypulseq as pp

from auto_qmri.kspace_process import (
    QMRI_HERO_SHA256,
    acquisition_k_errors,
    assemble_kspace,
    build_centric_spoiled_gre,
    cartesian_ifft,
    centric_linear_indices,
    kspace_floor,
    ky_offsets,
    log_kspace,
    mrzero_system,
    readout_flat_time,
    run_encoded_gre,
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
    "docs/demo_outputs/kspace_process_brainweb.gif": "134debf2e67f2be9fc0d79117aab9e3bc24ea76d487dde33e1d4ae9e46af1ee2",
    "docs/demo_outputs/kspace_process_brainweb_keyframes.png": "5622bf519222aa441d7c73c95b037dec471dd4c86d546bb63198b16bcd0008b8",
    "docs/demo_outputs/kspace_process_brainweb_metrics.json": "f5c19974c5a4ae8348ab32d7a85ea731fb69336ef9f6ef97fc01319b808134d7",
}

# Independent copy of the qMRI hero lock. The module constant is checked
# against this one so editing only the module does not move the lock.
HERO_SHA256 = {
    "docs/demo_outputs/demo_preview.gif": "252bac5be5e0e670133de43e70560522ac7d155031492dcf6c1d8716933cca5e",
    "docs/demo_outputs/sequence_waveform.png": "9904b9d10e44d6b03acaae23617c82d39623fd288a3054f311369ce9aee82e6d",
    "docs/demo_outputs/method_schematic.png": "2fc31c4deff36b741fd93ba2b15bbb2c22b3420269785b289e1fccfe689bfa8f",
    "docs/demo_outputs/demo_overview.png": "2845a757ee203649f96781feea3a56b0b88c21d1d307167915c5e358bf824a5a",
    "docs/demo_outputs/metrics.json": "53379f32636b2cd42ff0cc0e8f064a6d7be0f9cab9f8d11793e3e498bd16cece",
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
    ny, nx = 108, 90
    fov_y, fov_x = 0.216, 0.18
    order = centric_linear_indices(ny)
    seq = build_centric_spoiled_gre(nx, ny, fov_x, fov_y, order, n_dummy=72)
    path = tmp_path / "centric.seq"
    seq.write(str(path))
    ok, errors = seq.check_timing()
    assert ok, errors[:3]
    reread = pp.Sequence(mrzero_system())
    reread.read(str(path))
    grid = acquisition_k_errors(
        reread, nx=nx, ny=ny, fov_x=fov_x, fov_y=fov_y, order=order, n_dummy=72
    )
    committed = json.loads(METRICS.read_text())
    assert grid["kx_err_per_m"] == committed["trajectory"]["kx_err_per_m"]
    assert grid["ky_err_per_m"] == committed["trajectory"]["ky_err_per_m"]
    assert grid["kz_max_abs_per_m"] == 0.0
    assert grid["te_s"] == committed["protocol"]["te_s"]
    duration = float(reread.duration()[0])
    played = duration / (72 + ny)
    assert played == committed["protocol"]["played_tr_s"]
    wave, *_ = reread.waveforms_and_times(append_RF=True)
    gz = np.asarray(wave[2])
    assert gz.shape[-1] == 0 or not np.any(np.abs(gz[1]) > 0)


def test_stride_of_the_processed_slice_is_108_by_90_without_interpolation():
    grid = stride_brainweb(2)
    info = grid["processing"]
    assert grid["pd"].shape == (108, 90)
    assert info["further_downsample_factor"] == 2
    assert info["interpolation"] == "none"
    assert info["averaging"] == "none"
    assert info["voxel_mm"] == 2.0
    assert info["processed_shape_216"] == [216, 180]
    assert info["stored_shape_anterior_up"] == [217, 181]
    assert info["inplane_subsample"] == 2
    assert info["fov_y_m"] == 0.216
    assert info["fov_x_m"] == 0.18
    center = grid["labels"][20:80, 20:70]
    for label in (1, 2, 3):
        assert np.any(center == label)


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
    assert delays == [8] * 108
    assert b"NETSCAPE2.0\x03\x01\x00\x00\x00" in data
    committed = json.loads(METRICS.read_text())
    assert committed["magnitude_sha256"] == "37373bc0c25f8cbec570c6886f4bfa4f427dad844af6be0363ca2d7044ec82b6"
    assert committed["kspace_magnitude_sha256"] == "0c4c304e0db48be3954822c1317b271b180997ff045485534c9803445c1760fd"
    assert committed["mrzero"]["version"] == "1.6.1"
    assert committed["mrzero"]["n_voxels"] == 4964
    assert committed["mrzero"]["n_states"] == 45368
    assert committed["mrzero"]["prepass_warnings"] == []
    assert committed["protocol"]["n_dummy"] == 72
    assert committed["protocol"]["gz"] == "not played"
    assert committed["protocol"]["slice_selection"] == "none"
    assert committed["processing"]["unlabeled_pd_voxels_not_simulated"] == 1
    assert "not a reproduction" in committed["claim"].lower() or "Not a reproduction" in committed["claim"]


def test_readme_quotes_the_json_and_keeps_the_honesty_lines():
    readme = README.read_text()
    assert "已复现" not in readme
    section = readme.split("## K-space filling", 1)[1].split("## Tests", 1)[0]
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
    assert json.dumps(committed["display"]["kspace_floor"]) in section
    assert json.dumps(committed["display"]["image_vmax"]) in section
    assert committed["magnitude_sha256"] in section
    assert committed["kspace_magnitude_sha256"] in section
    for phrase in (
        "108×90",
        "216×180",
        "217×181",
        "further downsample factor here is **2**",
        "no interpolation",
        "2.0 mm",
        "4964",
        "72",
        "45368",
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
        "fixed window",
        "CSF",
        "not in a steady echo",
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
