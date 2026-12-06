"""Tests for the multi-isochromat FID spectrum teaching path."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pypulseq as pp
import pytest

from auto_qmri.fid_spectrum import (
    ACQ_DELAYS_S,
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    SET_A_ADC_DURATION_S,
    SET_A_N_ADC,
    SPIN_ECHO_TES_S,
    TEACHING_PEAKS,
    WATER_PPM,
    fft_spectrum,
    ppm_to_chemical_shift_hz,
    run_pulse_acquire,
    run_spin_echo,
)
from auto_qmri.sequences.pypulseq_protocols import (
    build_demo_sequences,
    free_induction_decay,
    pulse_acquire,
    pulse_acquire_spin_echo,
    spin_echo,
)

ROOT = Path(__file__).resolve().parents[1]
FID_TEACHING_PNG = ROOT / "docs" / "demo_outputs" / "fid_teaching.png"
FID_TEACHING_JSON = ROOT / "docs" / "demo_outputs" / "fid_teaching.json"
# Locked in tests/test_fid.py — restate here so this file also guards them.
FID_PNG_SHA256 = "ae3d23b7f47103fe3a1adb3b751b8602d7942678da03c5d7940f157020f3a05a"
FID_JSON_SHA256 = "11b97b8dda0d6cc8ebeb5c40ff94b1b3344631469180c742af83938b59f0d7e2"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_official_fid_artifacts_unchanged():
    assert _sha256(FID_TEACHING_PNG) == FID_PNG_SHA256
    assert _sha256(FID_TEACHING_JSON) == FID_JSON_SHA256


def test_new_builders_not_in_build_demo_sequences():
    source = inspect.getsource(build_demo_sequences)
    assert "pulse_acquire" not in source
    assert "pulse_acquire_spin_echo" not in source
    assert "free_induction_decay" not in source


def test_free_induction_decay_defaults_untouched():
    seq = free_induction_decay()
    assert len(seq.block_events) == 2
    keys = list(seq.block_events.keys())
    assert seq.get_block(keys[0]).rf is not None
    assert seq.get_block(keys[1]).adc is not None
    assert seq.get_block(keys[1]).adc.num_samples == 200


def test_chemical_shift_locked_table():
    assert B0_TESLA == 3.0
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    by_name = {p.name: p for p in TEACHING_PEAKS}
    assert "Cho" not in by_name and "choline" not in by_name
    assert abs(by_name["lipid_CH2"].chemical_shift_hz - (-434.3)) < 0.05
    assert abs(by_name["NAA"].chemical_shift_hz - (-343.6)) < 0.05
    assert abs(by_name["Cr"].chemical_shift_hz - (-213.3)) < 0.05
    assert by_name["water"].pd == 1.00
    assert by_name["lipid_CH2"].pd == 0.25
    assert by_name["NAA"].pd == 0.12
    assert by_name["Cr"].pd == 0.08


def test_fft_peak_at_minus_b0():
    result = run_pulse_acquire(seed=42, n_adc=512, adc_duration=0.256)
    freq, spec = result["freq_hz"], result["spectrum"]
    mag = np.abs(spec)
    lipid = next(p for p in TEACHING_PEAKS if p.name == "lipid_CH2")
    # Expected display frequency = chemical shift = -mrzero_B0
    expected = lipid.chemical_shift_hz
    assert abs(expected - (-lipid.mrzero_b0_hz)) < 1e-9
    peak_hz = float(freq[int(np.argmax(mag * (np.abs(freq - expected) < 30)))])
    # Restrict argmax to neighborhood of lipid to avoid water dominance
    mask = np.abs(freq - expected) < 30
    peak_hz = float(freq[mask][int(np.argmax(mag[mask]))])
    assert abs(peak_hz - expected) < 5.0


def test_pulse_acquire_delay_is_not_named_te_in_module():
    import auto_qmri.fid_spectrum as mod

    source = Path(mod.__file__).read_text()
    # F4 rendering must not label acquisition delay as TE.
    assert "acquisition delay" in source.lower() or "Acquisition delay" in source
    assert "not TE" in source or "not called TE" in source or "Never call this TE" in source or "not an echo time" in inspect.getsource(pulse_acquire)


def test_spin_echo_te_equals_two_tau():
    for te in SPIN_ECHO_TES_S:
        seq = pulse_acquire_spin_echo(te=te)
        ok, _ = seq.check_timing()
        assert ok
        out = seq.calculate_kspace(output_as_dict=True)
        t_adc = np.asarray(out["t_adc"])
        t_ex = float(np.asarray(out["t_excitation"])[0])
        t_ref = float(np.asarray(out["t_refocusing"])[0])
        mid = 0.5 * (float(t_adc[0]) + float(t_adc[-1]))
        assert abs((t_ref - t_ex) - te / 2) < 1e-6
        assert abs((mid - t_ref) - te / 2) < 1e-6
        assert abs((mid - t_ex) - te) < 1e-6


def test_official_spin_echo_signature_unchanged():
    sig = inspect.signature(spin_echo)
    assert list(sig.parameters) == ["te", "n_adc"]
    assert sig.parameters["n_adc"].default == 32


def test_run_pulse_acquire_model_check():
    result = run_pulse_acquire(seed=42)
    assert result["n_adc"] == SET_A_N_ADC
    assert abs(result["adc_duration_s"] - SET_A_ADC_DURATION_S) < 1e-12
    assert result["max_abs_error"] < 5e-3
    assert result["blocks"]["n_gradient_blocks"] == 0


def test_acq_delay_runs():
    result = run_pulse_acquire(seed=42, acq_delay=ACQ_DELAYS_S[1], use_free_induction_decay=False)
    assert result["acq_delay_s"] == ACQ_DELAYS_S[1]
    assert "te_s" not in result


def test_aliasing_neighborhood_at_narrow_sw():
    result = run_pulse_acquire(seed=42, n_adc=128, adc_duration=0.256)
    freq = result["freq_hz"]
    mag = np.abs(result["spectrum"])
    lipid = next(p for p in TEACHING_PEAKS if p.name == "lipid_CH2")
    aliased = lipid.chemical_shift_hz + 500.0  # ≈ +65.7
    mask = np.abs(freq - aliased) < 40
    assert mask.any()
    # Energy near the aliased bin should exceed energy near the true (out-of-band) bin
    true_mask = np.abs(freq - lipid.chemical_shift_hz) < 40
    if true_mask.any():
        assert float(np.max(mag[mask])) >= float(np.max(mag[true_mask])) * 0.5


@pytest.mark.parametrize("te", list(SPIN_ECHO_TES_S))
def test_spin_echo_sim_runs(te):
    result = run_spin_echo(seed=42, te_s=te)
    assert result["te_s"] == te
    assert result["echo_magnitude"] > 0
    assert abs(result["pypulseq_te_check_s"]["te_s"] - te) < 1e-6
