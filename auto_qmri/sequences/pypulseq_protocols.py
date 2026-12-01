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


def _rf(flip_rad: float, system: pp.Opts):
    out = pp.make_sinc_pulse(
        flip_rad, system=system, duration=1e-3, slice_thickness=5e-3, time_bw_product=4
    )
    return out.rf if hasattr(out, "rf") else out


def spoiled_gre(flip_deg: float, tr: float, te: float, n_adc: int = 32) -> pp.Sequence:
    """Spoiled gradient echo readout block (one repetition)."""
    system = _system()
    seq = pp.Sequence(system)
    fa = np.deg2rad(flip_deg)
    rf = _rf(fa, system)
    adc = pp.make_adc(
        num_samples=n_adc,
        duration=min(te, 2e-3),
        delay=max(0, te - min(te, 2e-3)),
        system=system,
    )
    seq.add_block(rf)
    seq.add_block(pp.make_delay(max(tr - te, system.grad_raster_time)))
    seq.add_block(adc)
    return seq


def spin_echo(te: float, n_adc: int = 32) -> pp.Sequence:
    """90°–180° spin-echo block with echo at ``te`` (pypulseq → MRzero)."""
    system = _system()
    seq = pp.Sequence(system)
    rf90 = _rf(np.pi / 2, system)
    rf180 = _rf(np.pi, system)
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
) -> Path:
    seq = spoiled_gre(flip_deg, tr, te)
    path = out_dir / f"gre_{tag}_fa{int(flip_deg)}_tr{int(tr*1e3)}ms.seq"
    seq.write(str(path))
    return path


def build_demo_sequences(out_dir: Path) -> List[Path]:
    """Write all Pulseq files used by the demo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    # qMRLab vfa_t1 default TR 15 ms; dual FA for classic VFA (Fram 1987)
    for fa in (5, 20, 35):
        paths.append(export_spoiled_gre(out_dir, fa, tr=15e-3, te=4e-3, tag="vfa"))
    # qMRLab mt_sat default PD/T1/MT GRE (6° and 20°, TR 28/18 ms)
    paths.append(export_spoiled_gre(out_dir, 6, tr=28e-3, te=4e-3, tag="pdw"))
    paths.append(export_spoiled_gre(out_dir, 20, tr=18e-3, te=4e-3, tag="t1w"))
    paths.append(export_spoiled_gre(out_dir, 6, tr=28e-3, te=4e-3, tag="mtw"))
    paths.append(export_spoiled_gre(out_dir, 6, tr=28e-3, te=4e-3, tag="mtoff"))
    # MESE: spin-echo .seq per echo time (used by MRzero isochromat_sim)
    for te_ms in (10, 20, 40, 80):
        paths.append(export_spin_echo(out_dir, te_ms * 1e-3))
    return paths