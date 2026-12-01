"""Pulse sequence design with pypulseq (exported to Pulseq .seq for MRzero)."""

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