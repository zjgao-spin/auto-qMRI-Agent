"""One excitation and the free-induction decay of one isochromat.

The sequence is ``free_induction_decay`` (pypulseq). The samples are
MRzero-Core ``isochromat_sim``, the same Bloch call the circular-phantom
spoiled GRE uses. There is no imaging gradient, no second radiofrequency
pulse, no reconstruction, and no quantitative fit.

MRzero rotates the magnetization instantaneously at the radiofrequency
center. Sample times are seconds after that center. With ``spin_count=1``
the magnitude follows T2 of that spin. It is not a T2* cloud. T2' is set
very long so the single intra-voxel frequency draw does not move the phase
by a meaningful amount. This is an educational digital phantom. It is not
a clinical tool, not in-vivo or scanner validation, and not a paper
reproduction.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import MRzeroCore as mr0
import numpy as np
import torch

from auto_qmri.sequences.pypulseq_protocols import free_induction_decay

DEMO_SEED = 42
FLIP_DEG = 90.0
RF_DURATION_S = 200e-6
N_ADC = 200
ADC_DURATION_S = 0.200
PD = 1.0
T1_S = 1.0
T2_S = 0.08
# One spin still draws the edge of MRzero's truncated Cauchy grid. A long
# T2' keeps that extra phase far below FRESH_SIGNAL_ATOL. It is not a
# measured linewidth and it is not a T2* envelope.
T2DASH_S = 1.0e6
DIFFUSION = 0.0
B0_HZ = 50.0
B1 = 1.0
SPIN_COUNT = 1
FRESH_SIGNAL_ATOL = 1e-4

CROSS_RUNNER_NOTE = (
    "The real and imaginary arrays are the recorded seed-42 run. "
    "A fresh MRzero isochromat_sim is compared at an absolute tolerance of 1e-4 "
    "on each real and imaginary sample. That comparison is not a cross-runner identity. "
    "json.dumps of a fresh recompute is not required to match this file. "
    "The recorded digits are not replaced by a later runner."
)

SCOPE = (
    "Educational FID simulation of one isochromat after one excitation pulse. "
    "Not a clinical diagnostic tool, not in-vivo or scanner validation, and not a paper reproduction. "
    "Not 1D, 2D, or 3D spatial encoding, not a reconstruction, and not a quantitative fit."
)


def _package_versions() -> dict[str, str]:
    return {
        "MRzeroCore": version("MRzeroCore"),
        "pypulseq": version("pypulseq"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def _block_counts(seq) -> dict[str, int]:
    events = seq.block_events
    keys = list(events.keys()) if isinstance(events, dict) else list(events)
    n_rf = n_adc = n_grad = 0
    for key in keys:
        block = seq.get_block(key)
        if block.rf is not None:
            n_rf += 1
        if block.adc is not None:
            n_adc += 1
        if block.gx is not None or block.gy is not None or block.gz is not None:
            n_grad += 1
    return {"n_blocks": len(keys), "n_rf": n_rf, "n_adc_blocks": n_adc, "n_gradient_blocks": n_grad}


def single_isochromat_model(
    time_s: np.ndarray,
    *,
    pd: float,
    flip_rad: float,
    t2_s: float,
    b0_hz: float,
) -> np.ndarray:
    """Complex FID used only as a check on the simulated samples.

    ``t`` is seconds after the instantaneous radiofrequency rotation.
    The sign ``exp(-i 2π B0 t)`` is the combination of MRzero's B0 rotation
    and its ADC phase of π/2. It is not a claim about a scanner receiver.
    """
    time_s = np.asarray(time_s, dtype=np.float64)
    envelope = float(pd) * np.sin(float(flip_rad)) * np.exp(-time_s / float(t2_s))
    return envelope * np.exp(-1j * 2.0 * np.pi * float(b0_hz) * time_s)


def run_teaching_fid(*, seed: int = DEMO_SEED, seq_path: Path | None = None) -> dict:
    """Simulate the teaching FID and return samples plus the sequence facts.

    NumPy and PyTorch seeds are set before the Bloch call. With one spin and
    no gradients those draws do not move the ADC samples; the seed is still
    fixed and recorded.
    """
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    seq = free_induction_decay(
        flip_deg=FLIP_DEG,
        n_adc=N_ADC,
        adc_duration=ADC_DURATION_S,
        rf_duration=RF_DURATION_S,
    )
    timing_ok, timing_errors = seq.check_timing()
    if not timing_ok:
        raise RuntimeError(f"FID sequence failed timing: {timing_errors[:3]}")
    counts = _block_counts(seq)

    own_file = seq_path is None
    if own_file:
        handle, name = tempfile.mkstemp(prefix="auto_qmri_fid_", suffix=".seq")
        os.close(handle)
        seq_path = Path(name)
    seq_path = Path(seq_path)
    seq_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        seq.write(str(seq_path))
        mrseq = mr0.Sequence.import_file(
            str(seq_path),
            exact_trajectories=True,
            backend="pulseq_rs",
            samples_offres=1,
            samples_slicesel=1,
            samples_onres=1,
        )
    finally:
        if own_file:
            seq_path.unlink(missing_ok=True)

    if len(mrseq) != 1:
        raise RuntimeError(f"expected one MRzero repetition, got {len(mrseq)}")
    rep = mrseq[0]
    if float(rep.gradm.abs().max()) != 0.0:
        raise RuntimeError("FID readout must not carry a gradient moment")
    times = rep.event_time.detach().cpu().double().cumsum(0).numpy()
    adc = rep.adc_usage.detach().cpu().numpy() > 0
    time_s = np.ascontiguousarray(times[adc], dtype=np.float64)
    if time_s.size != N_ADC:
        raise RuntimeError(f"expected {N_ADC} ADC samples, got {time_s.size}")

    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, 0.0]],
        PD=PD,
        T1=T1_S,
        T2=T2_S,
        T2dash=T2DASH_S,
        D=DIFFUSION,
        B0=B0_HZ,
        B1=B1,
    )
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
    with warnings.catch_warnings():
        # MRzero wraps an existing tensor with torch.tensor. The samples do not depend on that copy.
        warnings.filterwarnings(
            "ignore",
            message="To copy construct from a tensor",
            category=UserWarning,
        )
        signal = mr0.isochromat_sim(
            mrseq,
            data,
            spin_count=SPIN_COUNT,
            perfect_spoiling=False,
            print_progress=False,
        )
    samples = np.ascontiguousarray(signal.detach().cpu().numpy().reshape(-1))
    if samples.shape != (N_ADC,):
        raise RuntimeError(f"unexpected signal shape {samples.shape}")
    samples = samples.astype(np.complex128, copy=False)

    flip_rad = float(rep.pulse.angle.detach().cpu())
    model = single_isochromat_model(
        time_s, pd=PD, flip_rad=flip_rad, t2_s=T2_S, b0_hz=B0_HZ
    )
    max_abs_error = float(np.max(np.abs(samples - model)))
    return {
        "seed": int(seed),
        "time_s": time_s,
        "signal": samples,
        "flip_rad": flip_rad,
        "pulse_phase_rad": float(rep.pulse.phase.detach().cpu()),
        "gradient_moment_max_abs": float(rep.gradm.abs().max().detach().cpu()),
        "n_repetitions": len(mrseq),
        "timing_ok": bool(timing_ok),
        "blocks": counts,
        "max_abs_error": max_abs_error,
        "versions": _package_versions(),
    }


def render_fid_figure(path: Path, result: dict) -> None:
    """Plot the simulated real, imaginary, and magnitude samples."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    time_ms = np.asarray(result["time_s"], dtype=np.float64) * 1e3
    signal = np.asarray(result["signal"])
    real = np.real(signal)
    imag = np.imag(signal)
    magnitude = np.abs(signal)

    plt.close("all")
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=120)
    ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
    ax.plot(time_ms, real, color="#4C72B0", lw=1.25, label="real")
    ax.plot(time_ms, imag, color="#C44E52", lw=1.25, label="imaginary")
    ax.plot(time_ms, magnitude, color="#222222", lw=1.45, ls="--", label="magnitude")
    ax.set_xlim(float(time_ms[0]), float(time_ms[-1]))
    ax.set_xlabel("Time after the RF center (ms)")
    ax.set_ylabel("Simulated ADC signal")
    ax.set_title("Simulated free induction decay, one isochromat")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.text(
        0.01,
        0.012,
        "One 90° excitation, then the ADC. No imaging gradients. Educational simulation, not a scanner measurement.",
        fontsize=8,
        ha="left",
        va="bottom",
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _float_list(values: np.ndarray) -> list[float]:
    return [float(item) for item in np.asarray(values).reshape(-1)]


def teaching_fid_document(result: dict) -> dict:
    """JSON record. Samples are the simulator output, not the check expression."""
    signal = np.asarray(result["signal"])
    time_s = np.asarray(result["time_s"], dtype=np.float64)
    magnitude = np.abs(signal)
    return {
        "method": "one_excitation_fid_mrzero_isochromat",
        "scope": SCOPE,
        "claim": (
            "One pypulseq excitation and one ADC, simulated with MRzero-Core "
            "isochromat_sim on a single isochromat. The plotted curves are those "
            "ADC samples. They are not a hand-drawn exponential."
        ),
        "cross_runner": CROSS_RUNNER_NOTE,
        "fresh_signal_atol": FRESH_SIGNAL_ATOL,
        "seed": int(result["seed"]),
        "packages": result["versions"],
        "sequence": {
            "builder": "auto_qmri.sequences.pypulseq_protocols.free_induction_decay",
            "rf": "nonselective block pulse",
            "use": "excitation",
            "flip_deg": FLIP_DEG,
            "rf_duration_s": RF_DURATION_S,
            "rf_dead_time_s": 100e-6,
            "n_adc": N_ADC,
            "adc_duration_s": ADC_DURATION_S,
            "adc_dead_time_s": 20e-6,
            "nominal_dwell_s": ADC_DURATION_S / N_ADC,
            "gradients": "none",
            "refocusing_pulse": False,
            "n_excitations": 1,
            "imported_pulse_angle_rad": result["flip_rad"],
            "imported_pulse_phase_rad": result["pulse_phase_rad"],
            "gradient_moment_max_abs": result["gradient_moment_max_abs"],
            "n_repetitions": result["n_repetitions"],
            "timing_ok": result["timing_ok"],
            "blocks": result["blocks"],
        },
        "simulation": {
            "engine": "MRzeroCore.isochromat_sim",
            "import_backend": "pulseq_rs",
            "exact_trajectories": True,
            "samples_onres": 1,
            "spin_count": SPIN_COUNT,
            "perfect_spoiling": False,
            "noise": "none",
            "position_m": [0.0, 0.0, 0.0],
            "PD": PD,
            "T1_s": T1_S,
            "T2_s": T2_S,
            "T2dash_s": T2DASH_S,
            "D": DIFFUSION,
            "D_unit": "10^-3 mm^2/s (MRzero)",
            "B0_Hz": B0_HZ,
            "B1": 1.0,
            "pd_note": (
                "T1 and T2 match the example white-matter compartment in "
                "auto_qmri.phantom (1.0 s and 0.08 s). Proton density is 1, "
                "not that compartment's 0.85. This isochromat is not a voxel "
                "of the circular disk and not a voxel of the BrainWeb slice."
            ),
            "t2_note": (
                "Magnitude follows T2 of this one spin. spin_count is 1, so "
                "there is no T2* cloud. T2' is 1e6 s so the single Cauchy "
                "frequency draw does not add a meaningful phase. That T2' is "
                "not a measured linewidth."
            ),
        },
        "model_check": {
            "expression": "PD * sin(flip) * exp(-t/T2) * exp(-i*2*pi*B0*t)",
            "time_origin": "MRzero instantaneous RF center",
            "flip_rad_used": result["flip_rad"],
            "max_abs_error": result["max_abs_error"],
            "note": (
                "The expression is a check. The stored samples are the "
                "isochromat_sim output. The residual is float32 arithmetic "
                "plus the unused single-spin T2' phase. The sign of the "
                "oscillation is this simulator's receiver convention."
            ),
        },
        "summary": {
            "n_samples": int(signal.size),
            "t_first_s": float(time_s[0]),
            "t_last_s": float(time_s[-1]),
            "first_real": float(np.real(signal[0])),
            "first_imag": float(np.imag(signal[0])),
            "first_magnitude": float(magnitude[0]),
            "last_magnitude": float(magnitude[-1]),
        },
        "samples": {
            "time_after_rf_center_s": _float_list(time_s),
            "real": _float_list(np.real(signal)),
            "imag": _float_list(np.imag(signal)),
        },
    }


def write_teaching_fid_json(path: Path, document: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
