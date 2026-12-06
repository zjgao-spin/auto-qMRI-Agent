"""Pulse sequence design with pypulseq."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pypulseq as pp


def _system() -> pp.Opts:
    return pp.Opts(
        max_grad=30,
        grad_unit="mT/m",
        max_slew=130,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        adc_dead_time=20e-6,
        rf_raster_time=10e-6,
        grad_raster_time=10e-6,
    )


def _rf_block(flip_rad: float, system: pp.Opts):
    """Non-selective excitation (block pulse) for steady-state GRE in MRzero."""
    return pp.make_block_pulse(
        flip_rad,
        system=system,
        duration=200e-6,
        delay=system.rf_dead_time,
        use="excitation",
    )


def _rf_sinc(flip_rad: float, system: pp.Opts):
    out = pp.make_sinc_pulse(
        flip_rad, system=system, duration=1e-3, slice_thickness=5e-3, time_bw_product=4
    )
    return out.rf if hasattr(out, "rf") else out


def _tr_repetitions_for_t1(t1: float, tr: float, *, cap: int = 1000) -> int:
    """TR count for longitudinal steady state (~6.5× T1 at given TR)."""
    need = int(np.ceil(6.5 * max(float(t1), 1e-3) / max(float(tr), 1e-6)))
    return int(max(40, min(cap, need)))


def spoiled_gre(
    flip_deg: float,
    tr: float,
    te: float,
    n_adc: int = 4,
    n_tr: int = 80,
    *,
    steady_state: bool = True,
) -> pp.Sequence:
    """Spoiled GRE with ``n_tr`` RF readouts (each RF block = one MRzero repetition).

    Each TR: non-selective RF → delay TE → short ADC → spoiler gradient → TR fill.
    Use MRzero ``isochromat_sim(..., perfect_spoiling=True)`` at simulate time.
    """
    system = _system()
    seq = pp.Sequence(system)
    fa = np.deg2rad(flip_deg)
    rf_fn = _rf_block if steady_state else _rf_sinc

    gx_spoil = pp.make_trapezoid(channel="x", area=800, duration=3.4e-3, system=system)
    gz_spoil = pp.make_trapezoid(channel="z", area=800, duration=3.4e-3, system=system)
    spoil_dur = float(pp.calc_duration(gx_spoil, gz_spoil))
    adc_dur = 0.2e-3
    raster = float(system.grad_raster_time)

    reps = max(1, int(n_tr)) if steady_state else 1
    for _ in range(reps):
        rf = rf_fn(fa, system)
        # ADC delay stays 0. A delay *inside* the ADC block used to be omitted from the
        # TR budget, so the played TR was ~19 ms while VFA fitting assumed 15 ms and T1
        # came out short by that ratio.
        adc = pp.make_adc(
            num_samples=n_adc,
            duration=adc_dur,
            delay=system.adc_dead_time,
            system=system,
        )
        rf_dur = float(pp.calc_duration(rf))
        adc_block = float(pp.calc_duration(adc))
        pre = max(float(te) - rf_dur, raster)
        pre = round(pre / raster) * raster
        fixed = rf_dur + pre + adc_block + spoil_dur
        remain = float(tr) - fixed
        if remain < raster:
            raise ValueError(
                f"TR {tr * 1e3:.2f} ms is shorter than the spoiled-GRE blocks ({fixed * 1e3:.2f} ms)."
            )
        remain = np.floor(remain / raster) * raster
        remain = max(float(remain), raster)
        seq.add_block(rf)
        seq.add_block(pp.make_delay(pre))
        seq.add_block(adc)
        seq.add_block(gx_spoil, gz_spoil)
        seq.add_block(pp.make_delay(float(remain)))
    return seq


def free_induction_decay(
    flip_deg: float = 90.0,
    n_adc: int = 200,
    adc_duration: float = 0.200,
    rf_duration: float = 200e-6,
) -> pp.Sequence:
    """One non-selective excitation, then an ADC, with no gradients.

    The block pulse is the same 200 µs hard pulse used by the spoiled GRE,
    played once. Nothing refocuses it and no imaging gradient is added, so
    the ADC is a free-induction readout. ``build_demo_sequences`` does not
    call this function. MRzero imports the radiofrequency event as one
    instantaneous rotation at the pulse center.
    """
    system = _system()
    if int(n_adc) < 2:
        raise ValueError(f"n_adc must be at least 2, got {n_adc}")
    if float(adc_duration) <= 0 or float(rf_duration) <= 0:
        raise ValueError("adc_duration and rf_duration must be positive")
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg),
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    adc = pp.make_adc(
        num_samples=int(n_adc),
        duration=float(adc_duration),
        delay=system.adc_dead_time,
        system=system,
    )
    seq.add_block(rf)
    seq.add_block(adc)
    return seq



def pulse_acquire(
    flip_deg: float = 90.0,
    n_adc: int = 512,
    adc_duration: float = 0.256,
    rf_duration: float = 200e-6,
    *,
    acq_delay: float = 0.0,
    b0_tesla: float = 3.0,
) -> pp.Sequence:
    """One hard-pulse excitation, optional delay, then ADC. No gradients.

    ``acq_delay`` is an extra delay block between the RF block and the ADC
    block (raster-rounded). It is an acquisition delay after excitation, not
    an echo time: there is no 180° pulse. Do not call this delay TE.

    ``b0_tesla`` is written only onto this sequence's ``Opts`` for documentation
    of the teaching field used to convert ppm→Hz elsewhere. It does not change
    the shared ``_system()`` defaults used by official GRE/SE builders.
    """
    if int(n_adc) < 2:
        raise ValueError(f"n_adc must be at least 2, got {n_adc}")
    if float(adc_duration) <= 0 or float(rf_duration) <= 0:
        raise ValueError("adc_duration and rf_duration must be positive")
    if float(acq_delay) < 0:
        raise ValueError(f"acq_delay must be >= 0, got {acq_delay}")
    system = pp.Opts(
        max_grad=30,
        grad_unit="mT/m",
        max_slew=130,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        adc_dead_time=20e-6,
        rf_raster_time=10e-6,
        grad_raster_time=10e-6,
        B0=float(b0_tesla),
    )
    raster = float(system.grad_raster_time)
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg),
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    adc = pp.make_adc(
        num_samples=int(n_adc),
        duration=float(adc_duration),
        delay=system.adc_dead_time,
        system=system,
    )
    seq.add_block(rf)
    if float(acq_delay) > 0:
        delay = max(raster, round(float(acq_delay) / raster) * raster)
        seq.add_block(pp.make_delay(delay))
    seq.add_block(adc)
    return seq


def pulse_acquire_spin_echo(
    te: float,
    n_adc: int = 64,
    adc_duration: float = 0.008,
    rf_duration: float = 200e-6,
    *,
    b0_tesla: float = 3.0,
) -> pp.Sequence:
    """Hard-pulse 90°–τ–180°–τ spin echo with ADC centered on TE=2τ.

    Uses the same 200 µs hard-pulse family as the FID lesson (not the official
    sinc ``spin_echo``). No slice-select, no crushers, no imaging gradients.
    ``te`` is the echo time from the 90° center to the ADC mid-sample; τ=TE/2
    is the 90-center→180-center and 180-center→ADC-mid interval.
    """
    if float(te) <= 0:
        raise ValueError(f"te must be positive, got {te}")
    if int(n_adc) < 2:
        raise ValueError(f"n_adc must be at least 2, got {n_adc}")
    if float(adc_duration) <= 0 or float(rf_duration) <= 0:
        raise ValueError("adc_duration and rf_duration must be positive")
    system = pp.Opts(
        max_grad=30,
        grad_unit="mT/m",
        max_slew=130,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        adc_dead_time=20e-6,
        rf_raster_time=10e-6,
        grad_raster_time=10e-6,
        B0=float(b0_tesla),
    )
    raster = float(system.grad_raster_time)
    seq = pp.Sequence(system)
    rf90 = pp.make_block_pulse(
        np.pi / 2,
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="excitation",
    )
    rf180 = pp.make_block_pulse(
        np.pi,
        system=system,
        duration=float(rf_duration),
        delay=system.rf_dead_time,
        use="refocusing",
    )
    rf_center = float(system.rf_dead_time) + float(rf_duration) / 2.0
    rf_block = float(pp.calc_duration(rf90))
    half = float(te) / 2.0
    d1 = half - rf_block
    if d1 < raster:
        raise ValueError(f"TE={te} is too short for the RF blocks (d1={d1})")
    d1 = round(d1 / raster) * raster
    adc_mid_into = float(system.adc_dead_time) + float(adc_duration) / 2.0
    d2 = half - (rf_block - rf_center) - adc_mid_into
    if d2 < raster:
        raise ValueError(
            f"adc_duration={adc_duration} is too long to center the ADC on TE={te} (d2={d2})"
        )
    d2 = round(d2 / raster) * raster
    adc = pp.make_adc(
        num_samples=int(n_adc),
        duration=float(adc_duration),
        delay=system.adc_dead_time,
        system=system,
    )
    seq.add_block(rf90)
    seq.add_block(pp.make_delay(d1))
    seq.add_block(rf180)
    seq.add_block(pp.make_delay(d2))
    seq.add_block(adc)
    return seq


def spin_echo(te: float, n_adc: int = 32) -> pp.Sequence:
    """90°–180° spin-echo block with echo at ``te`` (pypulseq → MRzero)."""
    system = _system()
    seq = pp.Sequence(system)
    rf90 = _rf_sinc(np.pi / 2, system)
    rf180 = _rf_sinc(np.pi, system)
    half = max(te / 2, system.rf_raster_time * 2)
    adc = pp.make_adc(
        num_samples=n_adc,
        duration=min(1.6e-3, te * 0.25),
        delay=max(0, half - min(1.6e-3, te * 0.25)),
        system=system,
    )
    seq.add_block(rf90)
    seq.add_block(pp.make_delay(half))
    seq.add_block(rf180)
    seq.add_block(adc)
    return seq


def export_spin_echo(out_dir: Path, te: float) -> Path:
    seq = spin_echo(te)
    te_ms = int(round(te * 1000))
    path = out_dir / f"se_mese_te{te_ms}ms.seq"
    seq.write(str(path))
    return path


def export_spoiled_gre(
    out_dir: Path,
    flip_deg: float,
    tr: float,
    te: float,
    tag: str,
    *,
    n_tr: int = 24,
) -> Path:
    """Write a Pulseq snippet (subset of TRs for inspection; runtime sim rebuilds full train)."""
    seq = spoiled_gre(flip_deg, tr, te, n_tr=min(n_tr, 24))
    path = out_dir / f"gre_{tag}_fa{int(flip_deg)}_tr{int(tr*1e3)}ms.seq"
    seq.write(str(path))
    return path


def build_demo_sequences(out_dir: Path) -> List[Path]:
    """Write all Pulseq files used by the demo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for fa in (5, 20, 35):
        paths.append(export_spoiled_gre(out_dir, fa, tr=15e-3, te=4e-3, tag="vfa", n_tr=20))
    paths.append(export_spoiled_gre(out_dir, 6, tr=28e-3, te=4e-3, tag="pdw", n_tr=12))
    paths.append(export_spoiled_gre(out_dir, 20, tr=18e-3, te=4e-3, tag="t1w", n_tr=12))
    paths.append(export_spoiled_gre(out_dir, 6, tr=28e-3, te=4e-3, tag="mtw", n_tr=12))
    paths.append(export_spoiled_gre(out_dir, 6, tr=28e-3, te=4e-3, tag="mtoff", n_tr=12))
    for te_ms in (10, 20, 40, 80):
        paths.append(export_spin_echo(out_dir, te_ms * 1e-3))
    return paths


def tr_repetitions_for_t1(t1: float, tr: float) -> int:
    """Public helper for MRzero steady-state length."""
    return _tr_repetitions_for_t1(t1, tr)


def cartesian_spoiled_gre(
    n: int,
    fov: float,
    ky_indices: Iterable[int],
    *,
    tr: float = 15e-3,
    flip_deg: float = 20.0,
    ny: int | None = None,
    fov_y: float | None = None,
) -> pp.Sequence:
    """Non-selective 2D Cartesian spoiled GRE for one set of phase-encode lines.

    Readout samples are placed on the orthonormal FFT grid
    ``fftshift(fftfreq(nx)) * nx / fov_x`` (cycles per metre). Phase-encode
    index ``ky`` is the row of that shifted grid: its ky is
    ``(ky - ny/2) / fov_y``. A half-dwell shift on the prephaser is what puts
    the ADC samples on that grid rather than halfway between bins.

    ``ny`` and ``fov_y`` default to ``n`` and ``fov``, which is the square
    grid used by the circular-disk demo. A rectangular call is the BrainWeb
    recon grid (readout along x, phase encode along y).

    The sequence is the acquisition waveform for the Cartesian CG-SENSE demo.
    It is not an MRzero simulation input in that demo.
    """
    nx = int(n)
    ny = nx if ny is None else int(ny)
    fov_x = float(fov)
    fov_y = fov_x if fov_y is None else float(fov_y)
    if nx < 2 or nx % 2 != 0 or ny < 2 or ny % 2 != 0:
        raise ValueError(
            f"readout n={nx} and phase-encode ny={ny} must both be even integers >= 2"
        )
    system = _system()
    seq = pp.Sequence(system)
    deltak_x = 1.0 / fov_x
    deltak_y = 1.0 / fov_y
    gx = pp.make_trapezoid(
        channel="x", flat_area=float(nx) * deltak_x, flat_time=2.56e-3, system=system
    )
    adc = pp.make_adc(
        num_samples=nx, duration=gx.flat_time, delay=gx.rise_time, system=system
    )
    # Without the extra half-bin, sample centers fall at (i - nx/2 + 0.5) / fov_x.
    pre_area = -float(gx.area) / 2.0 - 0.5 * deltak_x
    gx_pre = pp.make_trapezoid(channel="x", area=pre_area, duration=1.0e-3, system=system)
    gx_rew_area = -(pre_area + float(gx.area))
    gz_spoil = pp.make_trapezoid(channel="z", area=800, duration=1.0e-3, system=system)
    raster = float(system.grad_raster_time)

    rf_probe = _rf_block(np.deg2rad(float(flip_deg)), system)
    gx_rew_probe = pp.make_trapezoid(
        channel="x", area=gx_rew_area, duration=1.0e-3, system=system
    )
    fixed = (
        float(pp.calc_duration(rf_probe))
        + float(pp.calc_duration(gx_pre))
        + float(pp.calc_duration(gx, adc))
        + float(pp.calc_duration(gx_rew_probe, gz_spoil))
    )
    remain = float(tr) - fixed
    if remain < raster:
        raise ValueError(
            f"TR {tr * 1e3:.2f} ms is shorter than the Cartesian GRE blocks ({fixed * 1e3:.2f} ms)."
        )
    remain = float(np.floor(remain / raster) * raster)
    remain = max(remain, raster)

    indices = [int(k) for k in ky_indices]
    for ky_index in indices:
        if ky_index < 0 or ky_index >= ny:
            raise ValueError(f"ky index {ky_index} is outside 0..{ny - 1}")
        rf = _rf_block(np.deg2rad(float(flip_deg)), system)
        gy_area = (float(ky_index) - ny / 2.0) * deltak_y
        gy = pp.make_trapezoid(channel="y", area=gy_area, duration=1.0e-3, system=system)
        gx_rew = pp.make_trapezoid(channel="x", area=gx_rew_area, duration=1.0e-3, system=system)
        gy_rew = pp.make_trapezoid(channel="y", area=-gy_area, duration=1.0e-3, system=system)
        seq.add_block(rf)
        seq.add_block(gx_pre, gy)
        seq.add_block(gx, adc)
        seq.add_block(gx_rew, gy_rew, gz_spoil)
        seq.add_block(pp.make_delay(remain))
    return seq


def radial_spoiled_gre(
    angles_rad: Iterable[float],
    n_read: int,
    kmax_per_m: float,
    *,
    tr: float = 15e-3,
    flip_deg: float = 20.0,
) -> pp.Sequence:
    """Non-selective 2D radial spoiled GRE, one spoke per TR.

    Each spoke is a full diameter at ``angles_rad`` (radians from +kx toward
    +ky). Samples are aimed at ``(i - n_read/2) * Δk`` along that direction,
    with ``Δk = 2 kmax / n_read``. Both gradient axes use the rise time of a
    full-length readout so a diagonal spoke does not finish its ramp during
    the ADC. A half-dwell shift on the prephaser is the same device as in
    ``cartesian_spoiled_gre``.

    The waveform is not an MRzero simulation input. Gradient raster rounding
    leaves the ADC samples slightly off the ideal spoke; the radial demo
    records that gap and encodes the ideal coordinates.
    """
    n = int(n_read)
    kmax = float(kmax_per_m)
    if n < 2 or n % 2 != 0:
        raise ValueError(f"radial readout length must be an even integer >= 2, got {n}")
    if kmax <= 0:
        raise ValueError("kmax_per_m must be positive")
    angles = [float(a) for a in angles_rad]
    if not angles:
        raise ValueError("angles_rad must contain at least one spoke")
    system = _system()
    dk = (2.0 * kmax) / n
    probe = pp.make_trapezoid(
        channel="x", flat_area=n * dk, flat_time=2.56e-3, system=system
    )
    rise = float(probe.rise_time)
    flat = float(probe.flat_time)
    gz_spoil = pp.make_trapezoid(channel="z", area=800, duration=1.0e-3, system=system)
    raster = float(system.grad_raster_time)

    def _readout(angle: float):
        ct = float(np.cos(angle))
        st = float(np.sin(angle))
        gx = pp.make_trapezoid(
            channel="x",
            flat_area=n * dk * ct,
            flat_time=flat,
            rise_time=rise,
            system=system,
        )
        gy = pp.make_trapezoid(
            channel="y",
            flat_area=n * dk * st,
            flat_time=flat,
            rise_time=rise,
            system=system,
        )
        step_x = float(gx.amplitude) * float(gx.flat_time) / n
        step_y = float(gy.amplitude) * float(gy.flat_time) / n
        gx_pre = pp.make_trapezoid(
            channel="x",
            area=-float(gx.area) / 2.0 - 0.5 * step_x,
            duration=1.0e-3,
            system=system,
        )
        gy_pre = pp.make_trapezoid(
            channel="y",
            area=-float(gy.area) / 2.0 - 0.5 * step_y,
            duration=1.0e-3,
            system=system,
        )
        gx_rew = pp.make_trapezoid(
            channel="x",
            area=-(float(gx_pre.area) + float(gx.area)),
            duration=1.0e-3,
            system=system,
        )
        gy_rew = pp.make_trapezoid(
            channel="y",
            area=-(float(gy_pre.area) + float(gy.area)),
            duration=1.0e-3,
            system=system,
        )
        adc = pp.make_adc(num_samples=n, duration=flat, delay=rise, system=system)
        return gx, gy, gx_pre, gy_pre, gx_rew, gy_rew, adc

    gx, gy, gx_pre, gy_pre, gx_rew, gy_rew, adc = _readout(angles[0])
    rf_probe = _rf_block(np.deg2rad(float(flip_deg)), system)
    fixed = (
        float(pp.calc_duration(rf_probe))
        + float(pp.calc_duration(gx_pre, gy_pre))
        + float(pp.calc_duration(gx, gy, adc))
        + float(pp.calc_duration(gx_rew, gy_rew, gz_spoil))
    )
    remain = float(tr) - fixed
    if remain < raster:
        raise ValueError(
            f"TR {tr * 1e3:.2f} ms is shorter than the radial GRE blocks ({fixed * 1e3:.2f} ms)."
        )
    remain = float(np.floor(remain / raster) * raster)
    remain = max(remain, raster)

    seq = pp.Sequence(system)
    for angle in angles:
        rf = _rf_block(np.deg2rad(float(flip_deg)), system)
        gx, gy, gx_pre, gy_pre, gx_rew, gy_rew, adc = _readout(angle)
        seq.add_block(rf)
        seq.add_block(gx_pre, gy_pre)
        seq.add_block(gx, gy, adc)
        seq.add_block(gx_rew, gy_rew, gz_spoil)
        seq.add_block(pp.make_delay(remain))
    return seq


def radial_echo_time_s(seq: pp.Sequence, n_read: int) -> float:
    """Time from the first RF center to the first-spoke sample closest to k = 0."""
    out = seq.calculate_kspace(output_as_dict=True)
    k = np.asarray(out["k_traj_adc"], dtype=np.float64)
    t_adc = np.asarray(out["t_adc"], dtype=np.float64)
    t_ex = np.asarray(out["t_excitation"], dtype=np.float64)
    n = int(n_read)
    if k.shape[1] < n or t_ex.size == 0:
        raise ValueError("sequence has no excitation or fewer ADC samples than n_read")
    radius = np.sqrt(k[0, :n] ** 2 + k[1, :n] ** 2)
    nearest = int(np.argmin(radius))
    return float(t_adc[nearest] - t_ex[0])


def adc_kspace_cycles(seq: pp.Sequence) -> np.ndarray:
    """ADC k-space samples in cycles/m, shape (3, n_samples), from pypulseq."""
    out = seq.calculate_kspace(output_as_dict=True)
    return np.asarray(out["k_traj_adc"], dtype=np.float64)


def echo_time_s(seq: pp.Sequence, n: int) -> float:
    """Time from the first RF center to the ADC sample closest to kx = 0."""
    out = seq.calculate_kspace(output_as_dict=True)
    k = np.asarray(out["k_traj_adc"], dtype=np.float64)
    t_adc = np.asarray(out["t_adc"], dtype=np.float64)
    t_ex = np.asarray(out["t_excitation"], dtype=np.float64)
    if k.shape[1] < n or t_ex.size == 0:
        raise ValueError("sequence has no excitation or fewer ADC samples than n")
    nearest = int(np.argmin(np.abs(k[0, :n])))
    return float(t_adc[nearest] - t_ex[0])