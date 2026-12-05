"""One-pulse teaching FID.

The committed figure and JSON are hash-locked. A fresh ``isochromat_sim``
is compared with the recorded real and imaginary samples at 1e-4. That
comparison is not a cross-runner identity. ``json.dumps`` of a fresh
recompute is not required to match the committed file.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pypulseq as pp

from auto_qmri.fid import (
    B0_HZ,
    FRESH_SIGNAL_ATOL,
    N_ADC,
    PD,
    T2_S,
    single_isochromat_model,
    run_teaching_fid,
)
from auto_qmri.phantom import COMPARTMENTS
from auto_qmri.sequences.pypulseq_protocols import (
    _system,
    build_demo_sequences,
    free_induction_decay,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs"
FIGURE = OUT / "fid_teaching.png"
RECORD = OUT / "fid_teaching.json"
README = ROOT / "README.md"
FID_DOC = ROOT / "docs" / "fid.md"

FIGURE_SHA256 = "ae3d23b7f47103fe3a1adb3b751b8602d7942678da03c5d7940f157020f3a05a"
JSON_SHA256 = "11b97b8dda0d6cc8ebeb5c40ff94b1b3344631469180c742af83938b59f0d7e2"
README_DEMO_SHA256 = "abf07e39f37b5945e5adbd9a461b7904543329b3c0fdfc8ffcad6967e93ed305"

# Official qMRI outputs, the walkthrough, the freeze note, and the existing
# recon and k-space records. This increment must leave them byte-identical.
UNCHANGED_SHA256 = {
    "docs/demo_outputs/demo_preview.gif": "cc5187573679be300b42cf254d7b98492c66c18928673a5c68c1b611ca9c0274",
    "docs/demo_outputs/sequence_waveform.png": "9904b9d10e44d6b03acaae23617c82d39623fd288a3054f311369ce9aee82e6d",
    "docs/demo_outputs/method_schematic.png": "2fc31c4deff36b741fd93ba2b15bbb2c22b3420269785b289e1fccfe689bfa8f",
    "docs/demo_outputs/demo_overview.png": "bcc8952f82c56715b19491b0317921e39e1faf5710a899242063aa2b360d2da7",
    "docs/demo_outputs/metrics.json": "c9b1b2bcf451520c514fc461a95e9df6a5aab4f5bb1519f3857720cbb4624ba9",
    "docs/demo_outputs/maps.png": "386da0374d0c96e2191a140327a0651ac72c7374aaa236adb97e818c3c391112",
    "docs/demo_outputs/qmt_maps.png": "5fb9345414ea0d0985e4b74ddfab33a80ec5891eea0b1886d847d86747e52558",
    "docs/demo_outputs/demo_maps.gif": "9ee594eac3f2a2b82c5c0067746fd81df218fe3d322e49e1c4be623db955e0ef",
    "docs/demo_outputs/circular_maps.png": "c525d2259ab3cb1b6f0798fb43e47833868b5e91bc55784cab680235cf2b3dd1",
    "docs/demo_outputs/circular_qmt_maps.png": "a9ca0af492c744cbe3ed1d5f5e439ba0b583008979939837cfe8eb0c156e19c7",
    "docs/demo_outputs/circular_metrics.json": "032518fc942a3a1344efb57036c0e2a1b5ae04299a91af4dc06cee119675327f",
    "docs/demo_outputs/fitting_walkthrough.gif": "85950a113045404f4f7b1447c0031aea5d6baf08c3ad4de5398eaa2bbb870f23",
    "docs/demo_outputs/fitting_walkthrough.mp4": "c03114704f1e303b6887b2a5497e92e77e6f8d6f64fdfa17333d1272cd19a5d5",
    "docs/demo_outputs/fitting_walkthrough_keyframes.png": "ec72152b231e62ca93c2c374a0f9ba11b834cb014d906d12d2002b819750d29c",
    "docs/demo_outputs/fitting_walkthrough_meta.json": "9828362d89d2e8ee17f83d891c81d5ffdfc750f0041954c2f81ab0126887bc68",
    "docs/partial-volume-freeze.md": "1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9",
    "docs/maps_wta_boundary_diagnostic.png": "3405f8a3bcdcc7b53d08b322250959dd612872835140fc954d8faa92c90ef973",
    "docs/compartment_geometry.png": "db635c968b1b512065ee8d5b8c3aa6c7e5bbfd8a5227187bd362fc1929cba683",
    "docs/demo_outputs/recon_cgsense_metrics.json": "8a11057a501d93d40bd32fe7b600371c9ba00f1cbada388d6ac5d0b5fe6f9421",
    "docs/demo_outputs/recon_cgsense_overview.png": "a9c1b741652740de5e977a6a98dbff36ce4c07265475b657d2984bda4cb2895e",
    "docs/demo_outputs/recon_cgsense_brainweb_metrics.json": "fa3ec01ee2dec84b29f2f8d3f2bb52978b2f3028cbb8adfacec0649627bd507a",
    "docs/demo_outputs/recon_cgsense_brainweb_overview.png": "f1d21fad10e5b5ae1892eb8385ccf80aa6e289203758231542e0baba2bf45609",
    "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.json": "b89173e626dac95d39d0d1451d7c6e8437db4eeb296288b79772109e72c26bfb",
    "docs/demo_outputs/recon_cgsense_brainweb_tikhonov.png": "55424aee6268d559c349654a722b027d7eeb30ff01b104b664ed63ac36bb2edc",
    "docs/demo_outputs/recon_radial_brainweb.json": "c7e28dd176856034ee0786f0591a6044d7e50c0cb54bb08c7abcf83da20bcf98",
    "docs/demo_outputs/recon_radial_brainweb.png": "c7083ef7647d192e26d79121721b50b97e4aa9501b84dc4a54b8a08879d47514",
    "docs/demo_outputs/recon_rrsg_brain.json": "3449ae9e40c01e3682acfc0017b5fad581617835e2d7c53a2fa20bd801158873",
    "docs/demo_outputs/recon_rrsg_brain.png": "0b3cb3be76c6de62dc3605fc4a5e86066e9558a88345fe4a8aa30a6f2a751489",
    "docs/demo_outputs/kspace_process_brainweb.gif": "1a9c0e6dd1ac1987a1c891f4db17ee66aa09a43b43a9b4a70fc134adc7d759ef",
    "docs/demo_outputs/kspace_process_brainweb_keyframes.png": "36be835a62475203db8e8e1776d10cc777d0cfaf337a667436b74f7ae6ffe584",
    "docs/demo_outputs/kspace_process_brainweb_metrics.json": "7072fbb8d24c45dfbfe5cce8022c9f4eaab5456ae014e3c1cb3be2423463f7a2",
}


def _load_record() -> dict:
    return json.loads(RECORD.read_text())


def _recorded_signal(committed: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    samples = committed["samples"]
    time_s = np.asarray(samples["time_after_rf_center_s"], dtype=np.float64)
    real = np.asarray(samples["real"], dtype=np.float64)
    imag = np.asarray(samples["imag"], dtype=np.float64)
    return time_s, real, imag


def test_recorded_figure_and_json_are_the_seed_42_fid():
    assert hashlib.sha256(FIGURE.read_bytes()).hexdigest() == FIGURE_SHA256
    assert hashlib.sha256(RECORD.read_bytes()).hexdigest() == JSON_SHA256
    assert FIGURE.stat().st_size > 20_000
    image = plt.imread(FIGURE)
    assert image.ndim == 3
    assert image.shape[0] >= 400
    assert image.shape[1] >= 700
    assert float(image.std()) > 0.02
    waveform = OUT / "sequence_waveform.png"
    assert hashlib.sha256(FIGURE.read_bytes()).hexdigest() != hashlib.sha256(waveform.read_bytes()).hexdigest()

    committed = _load_record()
    assert committed["seed"] == 42
    assert committed["fresh_signal_atol"] == FRESH_SIGNAL_ATOL
    assert committed["packages"]["MRzeroCore"] == "1.6.1"
    assert committed["sequence"]["n_excitations"] == 1
    assert committed["sequence"]["refocusing_pulse"] is False
    assert committed["sequence"]["gradients"] == "none"
    assert committed["sequence"]["blocks"] == {
        "n_blocks": 2,
        "n_rf": 1,
        "n_adc_blocks": 1,
        "n_gradient_blocks": 0,
    }
    assert committed["sequence"]["gradient_moment_max_abs"] == 0.0
    assert committed["simulation"]["engine"] == "MRzeroCore.isochromat_sim"
    assert committed["simulation"]["spin_count"] == 1
    assert committed["simulation"]["perfect_spoiling"] is False
    assert committed["simulation"]["noise"] == "none"
    assert committed["simulation"]["PD"] == 1.0
    assert committed["simulation"]["T1_s"] == COMPARTMENTS["WM"].T1
    assert committed["simulation"]["T2_s"] == COMPARTMENTS["WM"].T2
    assert committed["simulation"]["PD"] != COMPARTMENTS["WM"].PD
    assert committed["simulation"]["B0_Hz"] == 50.0
    assert committed["simulation"]["T2dash_s"] == 1.0e6
    time_s, real, imag = _recorded_signal(committed)
    assert time_s.size == real.size == imag.size == N_ADC
    assert committed["summary"]["n_samples"] == N_ADC
    assert committed["summary"]["first_real"] == real[0]
    assert committed["summary"]["first_imag"] == imag[0]
    assert abs(committed["summary"]["first_magnitude"] - float(np.hypot(real[0], imag[0]))) < 1e-15
    assert "not a cross-runner identity" in committed["cross_runner"]
    assert "json.dumps" in committed["cross_runner"]
    assert "已复现" not in RECORD.read_text()


def test_sequence_is_one_excitation_then_an_adc_and_no_gradients(tmp_path):
    seq = free_induction_decay()
    ok, errors = seq.check_timing()
    assert ok, errors[:3]
    path = tmp_path / "fid.seq"
    seq.write(str(path))
    reread = pp.Sequence(_system())
    reread.read(str(path))
    n_rf = n_adc = n_grad = 0
    events = reread.block_events
    keys = list(events.keys()) if isinstance(events, dict) else list(events)
    assert len(keys) == 2
    for key in keys:
        block = reread.get_block(key)
        if block.rf is not None:
            n_rf += 1
            assert block.rf.use == "excitation"
        if block.adc is not None:
            n_adc += 1
            assert int(block.adc.num_samples) == N_ADC
        if block.gx is not None or block.gy is not None or block.gz is not None:
            n_grad += 1
    assert n_rf == 1
    assert n_adc == 1
    assert n_grad == 0
    wave, *_ = reread.waveforms_and_times(append_RF=True)
    for channel in wave[:3]:
        arr = np.asarray(channel)
        assert arr.size == 0 or not np.any(np.abs(arr) > 0)
    assert "free_induction_decay" not in inspect.getsource(build_demo_sequences)


def test_recorded_samples_are_a_decaying_oscillation_near_the_bloch_check():
    committed = _load_record()
    time_s, real, imag = _recorded_signal(committed)
    signal = real + 1j * imag
    model = single_isochromat_model(
        time_s,
        pd=PD,
        flip_rad=float(committed["model_check"]["flip_rad_used"]),
        t2_s=T2_S,
        b0_hz=B0_HZ,
    )
    err = float(np.max(np.abs(signal - model)))
    assert err < 1e-4
    assert abs(err - float(committed["model_check"]["max_abs_error"])) < 1e-12
    magnitude = np.abs(signal)
    ratio = float(magnitude[-1] / magnitude[0])
    assert 0.05 < ratio < 0.12
    crossings = int(np.sum(real[:-1] * real[1:] < 0))
    assert crossings >= 10
    slope = float(np.polyfit(time_s, np.unwrap(np.angle(signal)), 1)[0])
    assert abs(slope / (2.0 * np.pi) - (-B0_HZ)) < 0.05
    dwell = np.diff(time_s)
    assert np.max(np.abs(dwell - 0.001)) < 1e-6


def test_fresh_isochromat_sim_matches_the_record_within_tolerance(tmp_path):
    committed_text = RECORD.read_text()
    committed = json.loads(committed_text)
    fresh = run_teaching_fid(seed=42, seq_path=tmp_path / "fid.seq")
    time_s, real, imag = _recorded_signal(committed)
    assert np.max(np.abs(fresh["time_s"] - time_s)) <= 1e-9
    assert np.max(np.abs(np.real(fresh["signal"]) - real)) <= FRESH_SIGNAL_ATOL
    assert np.max(np.abs(np.imag(fresh["signal"]) - imag)) <= FRESH_SIGNAL_ATOL
    assert fresh["max_abs_error"] < 1e-4
    # The tolerance above is the cross-runner check. Byte identity of a fresh
    # JSON document is not required, so this test does not compare dumps.


def test_cli_rerun_stays_inside_the_tolerance_and_does_not_require_json_identity(tmp_path):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_fid_demo.py"),
        "--seed",
        "42",
        "--out",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT, timeout=60)
    fresh = json.loads((tmp_path / "fid_teaching.json").read_text())
    committed = _load_record()
    _, real, imag = _recorded_signal(committed)
    fresh_real = np.asarray(fresh["samples"]["real"], dtype=np.float64)
    fresh_imag = np.asarray(fresh["samples"]["imag"], dtype=np.float64)
    assert np.max(np.abs(fresh_real - real)) <= FRESH_SIGNAL_ATOL
    assert np.max(np.abs(fresh_imag - imag)) <= FRESH_SIGNAL_ATOL
    assert (tmp_path / "fid_teaching.png").stat().st_size > 20_000
    assert (tmp_path / "fid_teaching.seq").is_file()
    assert fresh["cross_runner"] == committed["cross_runner"]


def test_docs_keep_the_demo_block_and_state_the_limit():
    readme = README.read_text()
    demo = readme.split("## Demo", 1)[1].split("## Limits", 1)[0]
    assert hashlib.sha256(demo.encode()).hexdigest() == README_DEMO_SHA256
    assert "python scripts/run_fid_demo.py --seed 42" in readme
    assert "fid.md" in readme
    doc = FID_DOC.read_text()
    for phrase in (
        "Educational digital-phantom demo",
        "Not a clinical diagnostic tool",
        "Not in-vivo or scanner validation",
        "Not a paper reproduction",
        "not a T2* envelope",
        "not a cross-runner identity",
        "json.dumps",
        "1e-4",
        "python scripts/run_fid_demo.py --seed 42",
        "isochromat_sim",
        "1.9549331887660148e-05",
        "not a quantitative fit",
    ):
        assert phrase in doc, phrase
    assert "已复现" not in doc
    assert "已复现" not in readme
    tests_doc = (ROOT / "docs" / "tests.md").read_text()
    assert "tests/test_fid.py" in tests_doc
    assert "1e-4" in tests_doc
    assert "not a cross-runner identity" in tests_doc
    later = (ROOT / "docs" / "next-increments.md").read_text()
    assert "fid.md" in later
    assert "1D, 2D, and 3D encoding" in later
    assert "are not in this demo" in later
    source = (ROOT / "auto_qmri" / "fid.py").read_text()
    assert "isochromat_sim" in source
    assert "已复现" not in source
    for name in ("fit_vfa_t1", "fit_qmt", "nmae", "cg_sense", "finufft"):
        assert name not in source


def test_official_qmri_files_recon_artifacts_and_the_mtv_gate_are_unchanged():
    for rel, digest in UNCHANGED_SHA256.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    honesty = (ROOT / "tests" / "test_simulation_honesty.py").read_text()
    assert '"MTV": {"nmae_max": 0.20, "bias_abs_max": 0.02}' in honesty
    freeze = (ROOT / "docs" / "partial-volume-freeze.md").read_text()
    assert "nmae ≤ 0.20 and |bias| ≤ 0.02" in freeze
    recon = ROOT / "auto_qmri" / "recon"
    for path in recon.glob("*.py"):
        text = path.read_text()
        assert "MRzeroCore" not in text
        assert "isochromat_sim" not in text
