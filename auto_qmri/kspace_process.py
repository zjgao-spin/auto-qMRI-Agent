"""Centric Cartesian spoiled GRE, one MRzero spatial simulation, partial IFFT.

The object is BrainWeb subject 04, mid-axial z = 182, on the 216×180
processed hero grid (1.0 mm). That grid is not the native 0.5 mm volume.
This is a digital phantom. It is not in-vivo, not a patient, and not a
clinical diagnostic tool.

Point isochromats are one per BrainWeb WM, GM, or CSF channel above 0.01.
``TissueDict.build`` concatenates them, so a mixed voxel is the sum of
those compartments, and ``compute_graph`` plus ``execute_graph`` simulate
that list. A voxel with only one such channel keeps that class's single
T1 and T2. Each animation frame keeps the first acquired lines in that
order, zero-fills the rest, and reconstructs with
``ifftshift(ifft2(fftshift(K)))``. There is no roll. The waveform is
``waveforms_and_times`` of the same ``.seq`` that was imported.

Gz is not played. The RF block is one instantaneous rotation in MRzero.
There is no slice selection. This is one contrast. It is not MT, MTR,
MTsat, or qMT, and it is not a quantitative fit.
"""

from __future__ import annotations

import hashlib
import json
import textwrap
import warnings
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import MRzeroCore as mr0
import numpy as np
import pypulseq as pp
import torch
from MRzeroCore.phantom.tissue_dict import TissueDict
from MRzeroCore.phantom.voxel_grid_phantom import center_affine

from auto_qmri.brainweb_phantom import (
    load_brainweb_slice,
    partial_volume_compartments,
    partial_volume_summary,
)
from auto_qmri.recon.brainweb_cgsense import (
    NATIVE_VOXEL_MM,
    hero_npz_path,
    processed_brainweb_phantom,
)

DEMO_SEED = 42
# Factor 1 keeps the 216×180 processed grid (1.0 mm). Factor 2 is the older
# 108×90 stride and is still a valid call of ``stride_brainweb``.
DEMO_FACTOR = 1
# CSF T2 is about 0.33 s. A point isochromat is not nulled by the crusher
# (see ``spoiler_duration`` / the metrics note), so the echo keeps moving
# for a few hundred TRs. 433 is the count at which an isocenter CSF point
# stays still across the imaging train that follows. WM and GM settle sooner.
DEMO_N_DUMMY = 433
DEMO_FLIP_DEG = 30.0
DEMO_TR_S = 15e-3
DEMO_RF_SPOIL_DEG = 117.0
DEMO_SPOIL_FOVS = 2.0
DEMO_T2DASH_S = 10.0
DEMO_PD_THRESHOLD = 1e-6
READOUT_FLAT_TARGET_S = 2.56e-3
# The 2 mm crusher fits in 1.2 ms. A finer voxel doubles the moment of a
# two-cycle crusher, so the lobe is lengthened up to what the gradient can play.
SPOIL_MIN_DURATION_S = 1.2e-3
MAX_STATE_COUNT = 2000
MIN_STATE_MAG = 1e-5
MIN_EMITTED_SIGNAL = 1e-6
MIN_LATENT_SIGNAL = 1e-6

# SHA-256 of the five qMRI hero files. Duplicated in the test modules so a
# change here is not the only copy of the lock. Waveform and schematic stay
# byte-for-byte across fitting updates; preview, overview, and metrics.json
# move together when the official BrainWeb run is regenerated.
QMRI_HERO_SHA256 = {
    "docs/demo_outputs/demo_preview.gif": "cc5187573679be300b42cf254d7b98492c66c18928673a5c68c1b611ca9c0274",
    "docs/demo_outputs/sequence_waveform.png": "9904b9d10e44d6b03acaae23617c82d39623fd288a3054f311369ce9aee82e6d",
    "docs/demo_outputs/method_schematic.png": "2fc31c4deff36b741fd93ba2b15bbb2c22b3420269785b289e1fccfe689bfa8f",
    "docs/demo_outputs/demo_overview.png": "bcc8952f82c56715b19491b0317921e39e1faf5710a899242063aa2b360d2da7",
    "docs/demo_outputs/metrics.json": "c9b1b2bcf451520c514fc461a95e9df6a5aab4f5bb1519f3857720cbb4624ba9",
}


def mrzero_system() -> pp.Opts:
    """Same gradient and RF limits as the other Pulseq builders in this repo."""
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


def centric_linear_indices(ny: int) -> np.ndarray:
    """Phase-encode row indices in centric order.

    Row ``ny/2`` is ky = 0. The order is 0, +1, −1, +2, −2, … and ends on
    ky = −ny/2, which has no positive partner when ``ny`` is even.
    """
    ny = int(ny)
    if ny < 2 or ny % 2 != 0:
        raise ValueError(f"phase-encode length must be even and >= 2, got {ny}")
    dc = ny // 2
    order = [dc]
    for step in range(1, dc):
        order.append(dc + step)
        order.append(dc - step)
    order.append(0)
    if len(order) != ny or len(set(order)) != ny:
        raise RuntimeError("centric order is not a permutation of the ky rows")
    return np.asarray(order, dtype=np.int64)


def ky_offsets(order: np.ndarray, ny: int) -> np.ndarray:
    """ky in FFT bins relative to DC. DC is 0."""
    return np.asarray(order, dtype=np.int64) - int(ny) // 2


def spoiler_duration(area: float, system: pp.Opts, minimum_s: float = SPOIL_MIN_DURATION_S) -> float:
    """Trapezoid length that can carry ``area`` and is at least ``minimum_s``.

    Units of ``area`` are cycles/m, the same units ``make_trapezoid`` uses.
    The length is rounded up to the gradient raster. A requested TR of 15 ms
    still closes if the extra length fits in the TR delay.
    """
    from pypulseq.make_trapezoid import calculate_shortest_params_for_area

    _amplitude, rise, flat, fall = calculate_shortest_params_for_area(
        abs(float(area)),
        float(system.max_slew),
        float(system.max_grad),
        float(system.grad_raster_time),
    )
    raster = float(system.grad_raster_time)
    duration = max(float(minimum_s), float(rise + flat + fall))
    steps = int(np.ceil((duration / raster) - 1e-9))
    return float(steps * raster)


def spoiled_gre_ernst_echo(pd: float, t1: float, t2: float, flip_deg: float, tr: float, te: float):
    """Analytic spoiled-GRE echo, assuming perfect spoiling.

    ``PD * sin(alpha) * (1-E1) / (1-E1*cos(alpha)) * exp(-TE/T2)`` with
    ``E1 = exp(-TR/T1)``. ``pd`` may be an array. This is a comparison for
    the phase-graph echo. The simulation does not replace its signal with
    this expression.
    """
    pd_arr = np.asarray(pd, dtype=np.float64)
    alpha = float(np.deg2rad(float(flip_deg)))
    e1 = np.exp(-float(tr) / np.asarray(t1, dtype=np.float64))
    mz = (1.0 - e1) / (1.0 - e1 * np.cos(alpha))
    echo = pd_arr * float(np.sin(alpha)) * mz * np.exp(-float(te) / np.asarray(t2, dtype=np.float64))
    if np.asarray(pd).shape == ():
        return float(echo)
    return echo


def readout_flat_time(nx: int, target_s: float = READOUT_FLAT_TARGET_S) -> float:
    """Flat-top duration whose dwell sits on both the ADC and gradient rasters.

    ADC raster is 100 ns and the gradient raster is 10 µs, so
    ``nx * dwell`` has to be a multiple of 10 µs and ``dwell`` a multiple of
    100 ns. The chosen flat is the one nearest ``target_s``.
    """
    nx = int(nx)
    if nx < 2:
        raise ValueError("readout length must be >= 2")
    adc_raster = 1e-7
    nearest = None
    guess = int(round(float(target_s) / (nx * adc_raster)))
    for delta in range(0, 20000):
        for samples in (guess + delta, guess - delta):
            if samples > 0 and (samples * nx) % 100 == 0:
                nearest = samples
                break
        if nearest is not None:
            break
    if nearest is None:
        raise RuntimeError(f"no raster-legal readout flat for nx={nx}")
    return float(nx * nearest * adc_raster)


def build_centric_spoiled_gre(
    nx: int,
    ny: int,
    fov_x: float,
    fov_y: float,
    ky_indices: np.ndarray,
    *,
    n_dummy: int = DEMO_N_DUMMY,
    tr: float = DEMO_TR_S,
    flip_deg: float = DEMO_FLIP_DEG,
    rf_spoil_deg: float = DEMO_RF_SPOIL_DEG,
    spoil_fovs: float = DEMO_SPOIL_FOVS,
    flat_time: float | None = None,
) -> pp.Sequence:
    """2D Cartesian spoiled GRE, centric ky, no Gz.

    Readout samples are placed on ``fftshift(fftfreq(nx)) * nx / fov_x``.
    The ADC delay is at least the ADC dead time, and the prephaser area
    includes that extra delay so the samples stay on the bins.

    Each TR rewinds the readout and the phase encode, then plays an
    unbalanced Gx spoiler of ``spoil_fovs * nx / fov_x`` cycles/m. The
    spoiler is at least 1.2 ms and longer when that moment does not fit
    in 1.2 ms. Gz is not played. There is no slice-select gradient.

    RF spoiling is the Pulseq quadratic increment: the phase step grows by
    ``rf_spoil_deg`` every TR, and the ADC phase offset of that TR equals
    the RF phase offset. Dummy TRs, if any, are the DC line (ky = 0) and
    are part of the file. They are not a separate sequence.
    """
    nx = int(nx)
    ny = int(ny)
    if nx < 2 or nx % 2 != 0 or ny < 2 or ny % 2 != 0:
        raise ValueError("nx and ny must both be even integers >= 2")
    if n_dummy < 0:
        raise ValueError("n_dummy must be >= 0")
    system = mrzero_system()
    seq = pp.Sequence(system)
    flat = readout_flat_time(nx) if flat_time is None else float(flat_time)
    deltak_x = 1.0 / float(fov_x)
    deltak_y = 1.0 / float(fov_y)
    gx = pp.make_trapezoid(
        channel="x", flat_area=float(nx) * deltak_x, flat_time=flat, system=system
    )
    delay = max(float(gx.rise_time), float(system.adc_dead_time))
    extra = delay - float(gx.rise_time)
    amplitude = float(gx.flat_area) / float(gx.flat_time)
    pre_area = -float(gx.area) / 2.0 - 0.5 * deltak_x - amplitude * extra
    spoil_area = float(spoil_fovs) * float(nx) * deltak_x
    spoil_dur = spoiler_duration(spoil_area, system)
    rf_probe = pp.make_block_pulse(
        np.deg2rad(float(flip_deg)),
        system=system,
        duration=200e-6,
        delay=system.rf_dead_time,
        use="excitation",
    )
    gx_pre = pp.make_trapezoid(channel="x", area=pre_area, duration=1.0e-3, system=system)
    gy_probe = pp.make_trapezoid(channel="y", area=0.0, duration=1.0e-3, system=system)
    adc_probe = pp.make_adc(num_samples=nx, duration=flat, delay=delay, system=system)
    gx_rew = pp.make_trapezoid(
        channel="x", area=-(pre_area + float(gx.area)), duration=1.0e-3, system=system
    )
    gy_rew = pp.make_trapezoid(channel="y", area=0.0, duration=1.0e-3, system=system)
    gx_spoil = pp.make_trapezoid(channel="x", area=spoil_area, duration=spoil_dur, system=system)
    fixed = (
        float(pp.calc_duration(rf_probe))
        + float(pp.calc_duration(gx_pre, gy_probe))
        + float(pp.calc_duration(gx, adc_probe))
        + float(pp.calc_duration(gx_rew, gy_rew))
        + float(pp.calc_duration(gx_spoil))
    )
    raster = float(system.grad_raster_time)
    remain = float(tr) - fixed
    if remain < raster:
        raise ValueError(
            f"TR {tr * 1e3:.2f} ms is shorter than the centric GRE blocks ({fixed * 1e3:.2f} ms)."
        )
    remain = float(np.floor(remain / raster) * raster)
    if remain < raster:
        raise ValueError("TR fill rounded below one gradient raster")

    rf_phase = 0.0
    rf_inc = 0.0
    inc = float(np.deg2rad(rf_spoil_deg))
    two_pi = float(2.0 * np.pi)

    def add_tr(ky_index: int) -> None:
        nonlocal rf_phase, rf_inc
        phase = float(rf_phase)
        if ky_index < 0 or ky_index >= ny:
            raise ValueError(f"ky index {ky_index} is outside 0..{ny - 1}")
        gy_area = (float(ky_index) - ny / 2.0) * deltak_y
        rf = pp.make_block_pulse(
            np.deg2rad(float(flip_deg)),
            system=system,
            duration=200e-6,
            delay=system.rf_dead_time,
            phase_offset=phase,
            use="excitation",
        )
        seq.add_block(rf)
        seq.add_block(
            pp.make_trapezoid(channel="x", area=pre_area, duration=1.0e-3, system=system),
            pp.make_trapezoid(channel="y", area=gy_area, duration=1.0e-3, system=system),
        )
        gx_line = pp.make_trapezoid(
            channel="x", flat_area=float(nx) * deltak_x, flat_time=flat, system=system
        )
        adc = pp.make_adc(
            num_samples=nx, duration=flat, delay=delay, phase_offset=phase, system=system
        )
        seq.add_block(gx_line, adc)
        seq.add_block(
            pp.make_trapezoid(
                channel="x",
                area=-(pre_area + float(gx_line.area)),
                duration=1.0e-3,
                system=system,
            ),
            pp.make_trapezoid(channel="y", area=-gy_area, duration=1.0e-3, system=system),
        )
        seq.add_block(pp.make_trapezoid(channel="x", area=spoil_area, duration=spoil_dur, system=system))
        seq.add_block(pp.make_delay(remain))
        rf_inc = (rf_inc + inc) % two_pi
        rf_phase = (rf_phase + rf_inc) % two_pi

    dc = ny // 2
    for _ in range(int(n_dummy)):
        add_tr(dc)
    for ky_index in np.asarray(ky_indices, dtype=np.int64):
        add_tr(int(ky_index))
    return seq


def cartesian_ifft(kspace: np.ndarray) -> np.ndarray:
    """Centered-k-space IFFT: fftshift, ifft2, ifftshift.

    ``kspace`` has DC at the centre. NumPy's default ``norm="backward"``
    divides by the number of samples. Even lengths make ``fftshift`` and
    ``ifftshift`` the same swap of halves. Nothing is rolled afterwards.
    """
    return np.fft.ifftshift(np.fft.ifft2(np.fft.fftshift(np.asarray(kspace))))


def assemble_kspace(lines: np.ndarray, order: np.ndarray, ny: int, nx: int, n_keep: int) -> np.ndarray:
    """Place the first ``n_keep`` acquired lines. Every other row stays zero."""
    if lines.shape != (order.size, nx):
        raise ValueError(f"expected lines {(order.size, nx)}, got {lines.shape}")
    if n_keep < 0 or n_keep > order.size:
        raise ValueError(f"n_keep {n_keep} is outside 0..{order.size}")
    kspace = np.zeros((ny, nx), dtype=np.complex64)
    for index in range(int(n_keep)):
        kspace[int(order[index])] = lines[index]
    return kspace


def acquisition_k_errors(
    seq: pp.Sequence,
    *,
    nx: int,
    ny: int,
    fov_x: float,
    fov_y: float,
    order: np.ndarray,
    n_dummy: int,
) -> dict[str, float]:
    """Max |ADC k − FFT bin| over the imaging lines, in cycles/m."""
    k = np.asarray(seq.calculate_kspace(output_as_dict=True)["k_traj_adc"], dtype=np.float64)
    n_lines = int(order.size)
    expected = (int(n_dummy) + n_lines) * int(nx)
    if k.shape[1] != expected:
        raise RuntimeError(f"expected {expected} ADC samples, got {k.shape[1]}")
    target_kx = np.fft.fftshift(np.fft.fftfreq(nx)) * nx / float(fov_x)
    offset = int(n_dummy) * int(nx)
    kx_err = 0.0
    ky_err = 0.0
    kz_max = 0.0
    for line, ky_index in enumerate(order):
        sl = k[:, offset + line * nx : offset + (line + 1) * nx]
        kx_err = max(kx_err, float(np.max(np.abs(sl[0] - target_kx))))
        target_ky = (float(ky_index) - ny / 2.0) / float(fov_y)
        ky_err = max(ky_err, float(np.max(np.abs(sl[1] - target_ky))))
        kz_max = max(kz_max, float(np.max(np.abs(sl[2]))))
    out = seq.calculate_kspace(output_as_dict=True)
    t_adc = np.asarray(out["t_adc"], dtype=np.float64)
    t_ex = np.asarray(out["t_excitation"], dtype=np.float64)
    nearest = int(np.argmin(np.abs(k[0, offset : offset + nx])))
    te = float(t_adc[offset + nearest] - t_ex[int(n_dummy)])
    return {
        "kx_err_per_m": kx_err,
        "ky_err_per_m": ky_err,
        "kz_max_abs_per_m": kz_max,
        "te_s": te,
    }


def log_kspace(kspace: np.ndarray, floor: float) -> np.ndarray:
    """``log10|K|`` with unacquired (and any smaller) samples held at ``floor``."""
    return np.log10(np.maximum(np.abs(kspace), float(floor)))


def kspace_floor(full: np.ndarray) -> float:
    """Smallest non-zero magnitude in the full acquisition. The window floor."""
    magnitudes = np.abs(np.asarray(full)).ravel()
    positive = magnitudes[magnitudes > 0]
    if positive.size == 0:
        raise RuntimeError("full k-space has no non-zero sample")
    return float(np.min(positive))


def _tissue_probes(t1: np.ndarray, t2: np.ndarray, labels: np.ndarray) -> dict:
    """One prepass probe per label that is actually on this grid."""
    probes = {}
    for name, value in (("GM", 1), ("WM", 2), ("CSF", 3)):
        selected = labels == value
        if not np.any(selected):
            continue
        probes[name] = {
            "T1": float(np.median(t1[selected])),
            "T2": float(np.median(t2[selected])),
            "T2dash": DEMO_T2DASH_S,
            "D": 0.0,
        }
    if not probes:
        raise RuntimeError("no GM, WM, or CSF voxels on this grid")
    return probes


def _voxel_grid(
    pd_yx: np.ndarray,
    t1_yx: np.ndarray,
    t2_yx: np.ndarray,
    *,
    voxel_m_y: float,
    voxel_m_x: float,
) -> mr0.VoxelGridPhantom:
    """Anterior-up maps in, x-fast ``VoxelGridPhantom`` out. B0 is 0.

    Axis 0 of the grid is x (columns) and axis 1 is y (rows), so the arrays
    are transposed. Diffusion is 0. MRzero clamps D to 1e-6 in its own units
    inside ``build``. T2' is 10 s. Voxels at or below the PD threshold are
    dropped by ``build``, not here.
    """
    pd_yx = np.asarray(pd_yx, dtype=np.float32)
    t1_yx = np.asarray(t1_yx, dtype=np.float32)
    t2_yx = np.asarray(t2_yx, dtype=np.float32)
    ny, nx = pd_yx.shape
    keep = pd_yx > DEMO_PD_THRESHOLD
    if np.any(keep) and (np.any(t1_yx[keep] <= 0) or np.any(t2_yx[keep] <= 0)):
        raise RuntimeError("a simulated voxel has T1 or T2 <= 0")
    pd_xyz = torch.from_numpy(np.ascontiguousarray(pd_yx.T)[:, :, None])
    t1_filled = np.where(keep, t1_yx, np.float32(1.0))
    t2_filled = np.where(keep, t2_yx, np.float32(0.1))
    t1_xyz = torch.from_numpy(np.ascontiguousarray(t1_filled.T)[:, :, None])
    t2_xyz = torch.from_numpy(np.ascontiguousarray(t2_filled.T)[:, :, None])
    affine = torch.tensor(
        [
            [voxel_m_x * 1000.0, 0.0, 0.0, 0.0],
            [0.0, voxel_m_y * 1000.0, 0.0, 0.0],
            [0.0, 0.0, voxel_m_x * 1000.0, 0.0],
        ],
        dtype=torch.float32,
    )
    affine = center_affine(affine, (nx, ny, 1))
    return mr0.VoxelGridPhantom(
        pd_xyz,
        t1_xyz,
        t2_xyz,
        torch.ones_like(pd_xyz) * DEMO_T2DASH_S,
        torch.zeros_like(pd_xyz),
        torch.zeros_like(pd_xyz),
        torch.ones(1, nx, ny, 1),
        torch.ones(1, nx, ny, 1),
        affine,
    )


def _import_sequence(seq_path: Path):
    return mr0.Sequence.import_file(
        str(seq_path),
        exact_trajectories=True,
        backend="pulseq_rs",
        samples_offres=1,
        samples_slicesel=1,
        samples_onres=1,
    )


def simulate_lines(
    seq_path: Path,
    pd_yx: np.ndarray,
    t1_yx: np.ndarray,
    t2_yx: np.ndarray,
    *,
    voxel_m_y: float,
    voxel_m_x: float,
    seed: int,
    compartments: list[dict] | None = None,
):
    """Import ``seq_path`` and build the point-isochromat ``SimData``.

    ``pd_yx`` is anterior-up, shape (ny, nx). Without ``compartments`` there
    is one isochromat per voxel above the PD threshold. With ``compartments``,
    each entry is one tissue map and ``TissueDict.build`` concatenates them.
    Isochromats from different maps that share a voxel index sit on the same
    center, and the phase graph sums their signals.

    B0 is 0. T2' is 10 s. Diffusion is set to 0 before ``build``.

    Returns ``(data, mrseq, phantom)``. ``phantom`` is ``None`` when several
    tissue maps were concatenated. The phase graph is executed separately
    so the caller can pass the tissue probes from the label map.
    """
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if compartments is None:
        pd_yx = np.asarray(pd_yx, dtype=np.float32)
        if not np.any(pd_yx > DEMO_PD_THRESHOLD):
            raise RuntimeError("no voxel is above the PD threshold")
        phantom = _voxel_grid(
            pd_yx, t1_yx, t2_yx, voxel_m_y=voxel_m_y, voxel_m_x=voxel_m_x
        )
        data = phantom.build(voxel_shape="point", PD_threshold=DEMO_PD_THRESHOLD)
    else:
        tissues = TissueDict()
        for item in compartments:
            pd_map = np.asarray(item["pd"], dtype=np.float32)
            if pd_map.shape != np.asarray(pd_yx).shape:
                raise RuntimeError(
                    f"compartment {item['name']} has shape {pd_map.shape}, expected {np.asarray(pd_yx).shape}"
                )
            t1_map = np.full(pd_map.shape, np.float32(item["t1"]), dtype=np.float32)
            t2_map = np.full(pd_map.shape, np.float32(item["t2"]), dtype=np.float32)
            tissues[str(item["name"])] = _voxel_grid(
                pd_map, t1_map, t2_map, voxel_m_y=voxel_m_y, voxel_m_x=voxel_m_x
            )
        if not any(np.any(np.asarray(item["pd"]) > DEMO_PD_THRESHOLD) for item in compartments):
            raise RuntimeError("no compartment is above the PD threshold")
        phantom = None
        data = tissues.build(PD_threshold=DEMO_PD_THRESHOLD, voxel_shape="point")
    mrseq = _import_sequence(seq_path)
    return data, mrseq, phantom


def execute_phase_graph(mrseq, data, probes: dict) -> tuple[np.ndarray, list[str], int]:
    """``compute_graph`` + ``execute_graph``. Returns signal, warnings, state count."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph = mr0.compute_graph(
            mrseq,
            data,
            max_state_count=MAX_STATE_COUNT,
            min_state_mag=MIN_STATE_MAG,
            tissues=probes,
        )
        notes = [str(item.message) for item in caught]
    n_states = int(sum(len(rep) for rep in graph[1:]))
    signal = mr0.execute_graph(
        graph,
        mrseq,
        data,
        min_emitted_signal=MIN_EMITTED_SIGNAL,
        min_latent_signal=MIN_LATENT_SIGNAL,
        print_progress=False,
    )
    array = signal.detach().cpu().numpy()
    return array, notes, n_states


def stride_brainweb(factor: int) -> dict:
    """Integer-stride copy of the 216×180 processed hero slice. No interpolation.

    ``processed_brainweb_phantom`` already dropped the empty trailing row and
    column of the 217×181 anterior-up stored slice. This function then keeps
    every ``factor``-th voxel of that even grid, starting at index 0.
    """
    factor = int(factor)
    if factor < 1:
        raise ValueError("factor must be >= 1")
    phantom, processing = processed_brainweb_phantom()
    ny, nx = int(phantom.ny), int(phantom.nx)
    if ny % factor != 0 or nx % factor != 0:
        raise ValueError(f"factor {factor} does not divide the processed grid {ny}×{nx}")
    sl = (slice(0, ny, factor), slice(0, nx, factor))
    pd = np.ascontiguousarray(phantom.PD[sl])
    t1 = np.ascontiguousarray(phantom.T1[sl])
    t2 = np.ascontiguousarray(phantom.T2[sl])
    labels = np.ascontiguousarray(phantom.labels[sl])
    mask = np.ascontiguousarray(phantom.mask[sl])
    arrays, _meta = load_brainweb_slice(hero_npz_path())
    stored_ny, stored_nx = processing["stored_shape_anterior_up"]
    if arrays["pd_wm"].shape != (stored_ny, stored_nx):
        raise RuntimeError(
            f"BrainWeb channels are {arrays['pd_wm'].shape}, expected the stored "
            f"{stored_ny}×{stored_nx} anterior-up slice"
        )
    crop = (slice(0, ny), slice(0, nx))
    compartments = partial_volume_compartments(
        np.ascontiguousarray(arrays["pd_wm"][crop][sl]),
        np.ascontiguousarray(arrays["pd_gm"][crop][sl]),
        np.ascontiguousarray(arrays["pd_csf"][crop][sl]),
    )
    summary = partial_volume_summary(compartments)
    out_ny, out_nx = pd.shape
    voxel_mm = float(processing["voxel_mm"]) * factor
    row_last = 0 if out_ny == 0 else (out_ny - 1) * factor
    col_last = 0 if out_nx == 0 else (out_nx - 1) * factor
    if factor == 1:
        stride = (
            f"Every voxel of the {ny}×{nx} processed grid is kept. "
            "There is no further stride. Nothing is averaged and nothing is interpolated. "
            f"The matrix is that {out_ny}×{out_nx} grid, voxel {voxel_mm:g} mm. "
            "It is not the native 0.5 mm volume."
        )
    else:
        stride = (
            f"Every {factor} voxels of the {ny}×{nx} processed grid, starting at index 0. "
            f"Kept rows are 0, {factor}, …, {row_last}. "
            f"Kept columns are 0, {factor}, …, {col_last}. "
            "The skipped voxels are not copied and are not averaged in. "
            "This is not an interpolation."
        )
    info = {
        "source_file": processing["source_file"],
        "source": processing["source"],
        "subject": 4,
        "slice_idx": 182,
        "plane": "axial",
        "axis": "z",
        "orientation": (
            "anterior-up, same loader as the qMRI hero. "
            "Rows are y, columns are x. "
            "VoxelGridPhantom axis 0 is x and axis 1 is y, so the arrays are transposed "
            "into the simulator and the IFFT image is shown as image[y, x]."
        ),
        "native_shape_xyz": processing["native_shape_xyz"],
        "native_voxel_mm": NATIVE_VOXEL_MM,
        "inplane_subsample": int(processing["inplane_subsample"]),
        "stored_shape_anterior_up": processing["stored_shape_anterior_up"],
        "processed_shape_216": processing["recon_shape"],
        "processed_voxel_mm": float(processing["voxel_mm"]),
        "further_downsample_factor": factor,
        "interpolation": "none",
        "averaging": "none",
        "stride": stride,
        "matrix_ny": int(out_ny),
        "matrix_nx": int(out_nx),
        "voxel_mm": voxel_mm,
        "fov_y_m": float(out_ny) * voxel_mm * 1e-3,
        "fov_x_m": float(out_nx) * voxel_mm * 1e-3,
        "metrics_grid": (
            f"The k-space and the IFFT are on this {out_ny}×{out_nx} grid "
            f"(voxel {voxel_mm:g} mm). They are not images of the native 0.5 mm volume "
            f"and not images of the {processing['stored_shape_anterior_up'][0]}×"
            f"{processing['stored_shape_anterior_up'][1]} stored slice. "
            "The qMRI hero figures stay on that stored slice."
        ),
        "partial_volume": summary,
    }
    return {
        "pd": pd,
        "t1": t1,
        "t2": t2,
        "labels": labels,
        "mask": mask,
        "compartments": compartments,
        "processing": info,
    }


def _signal_to_lines(signal: np.ndarray, n_dummy: int, n_lines: int, nx: int) -> np.ndarray:
    array = np.asarray(signal)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.shape[1] != 1:
        raise RuntimeError(f"expected one coil, got signal shape {array.shape}")
    flat = array.reshape(-1)
    expected = (int(n_dummy) + int(n_lines)) * int(nx)
    if flat.size != expected:
        raise RuntimeError(f"expected {expected} samples, got {flat.size}")
    lines = flat.reshape(int(n_dummy) + int(n_lines), int(nx))
    return np.ascontiguousarray(lines[int(n_dummy) :].astype(np.complex64))


def ernst_of_compartments(
    compartments: list[dict],
    shape: tuple[int, int],
    flip_deg: float,
    tr: float,
    te: float,
) -> np.ndarray:
    """Sum of analytic spoiled-GRE echoes, one term per tissue isochromat."""
    image = np.zeros(shape, dtype=np.float64)
    for item in compartments:
        pd = np.asarray(item["pd"], dtype=np.float64)
        selected = pd > DEMO_PD_THRESHOLD
        if not np.any(selected):
            continue
        image[selected] += spoiled_gre_ernst_echo(
            pd[selected], float(item["t1"]), float(item["t2"]), flip_deg, tr, te
        )
    return image


def run_encoded_gre(
    pd_yx: np.ndarray,
    t1_yx: np.ndarray,
    t2_yx: np.ndarray,
    labels_yx: np.ndarray,
    *,
    voxel_m_y: float,
    voxel_m_x: float,
    seq_path: Path,
    n_dummy: int = DEMO_N_DUMMY,
    seed: int = DEMO_SEED,
    flip_deg: float = DEMO_FLIP_DEG,
    tr: float = DEMO_TR_S,
    compartments: list[dict] | None = None,
) -> dict:
    """Write the centric GRE, simulate it, and reconstruct every prefix of lines."""
    ny, nx = pd_yx.shape
    fov_y = float(ny) * float(voxel_m_y)
    fov_x = float(nx) * float(voxel_m_x)
    order = centric_linear_indices(ny)
    seq = build_centric_spoiled_gre(
        nx, ny, fov_x, fov_y, order, n_dummy=n_dummy, tr=tr, flip_deg=flip_deg
    )
    seq_path = Path(seq_path)
    seq_path.parent.mkdir(parents=True, exist_ok=True)
    seq.write(str(seq_path))
    ok, errors = seq.check_timing()
    if not ok:
        raise RuntimeError(f"sequence timing errors: {errors[:4]}")
    # Waveforms come from the file that was written, not from the in-memory builder.
    reread = pp.Sequence(mrzero_system())
    reread.read(str(seq_path))
    grid = acquisition_k_errors(
        reread, nx=nx, ny=ny, fov_x=fov_x, fov_y=fov_y, order=order, n_dummy=n_dummy
    )
    bin_x = 1.0 / fov_x
    bin_y = 1.0 / fov_y
    if grid["kx_err_per_m"] > 1e-3 * bin_x or grid["ky_err_per_m"] > 1e-3 * bin_y:
        raise RuntimeError(
            "ADC samples are off the FFT grid: "
            f"kx {grid['kx_err_per_m']}, ky {grid['ky_err_per_m']}"
        )
    if grid["kz_max_abs_per_m"] > 1e-6:
        raise RuntimeError(f"Gz was played during the ADC (kz {grid['kz_max_abs_per_m']})")
    probes = _tissue_probes(t1_yx, t2_yx, labels_yx)
    if compartments is not None:
        # Every isochromat of a class carries that class's one T1 and T2.
        # The prepass has to include each of those, including a class that
        # loses the winner-take-all label on every voxel it still occupies.
        for item in compartments:
            if not np.any(np.asarray(item["pd"]) > DEMO_PD_THRESHOLD):
                continue
            probes[str(item["name"])] = {
                "T1": float(item["t1"]),
                "T2": float(item["t2"]),
                "T2dash": DEMO_T2DASH_S,
                "D": 0.0,
            }
    data, mrseq, _phantom = simulate_lines(
        seq_path,
        pd_yx,
        t1_yx,
        t2_yx,
        voxel_m_y=voxel_m_y,
        voxel_m_x=voxel_m_x,
        seed=seed,
        compartments=compartments,
    )
    # The probe set has to be the labels of this same array. ``simulate_lines``
    # builds the phantom; probes are computed here from those labels.
    signal, notes, n_states = execute_phase_graph(mrseq, data, probes)
    lines = _signal_to_lines(signal, n_dummy, order.size, nx)
    full = assemble_kspace(lines, order, ny, nx, order.size)
    image = cartesian_ifft(full)
    duration = float(reread.duration()[0])
    n_tr = int(n_dummy) + int(order.size)
    played_tr = duration / n_tr
    return {
        "lines": lines,
        "order": order,
        "offsets": ky_offsets(order, ny),
        "kspace": full,
        "image": image,
        "grid": grid,
        "played_tr_s": played_tr,
        "duration_s": duration,
        "n_tr": n_tr,
        "n_dummy": int(n_dummy),
        "n_voxels": int(data.PD.numel()),
        "n_states": n_states,
        "prepass_warnings": notes,
        "probes": probes,
        "nyquist_per_m": [float(v) for v in data.nyquist],
        "diffusion_clamp_note": (
            "Diffusion was set to 0 on the voxel grid. MRzeroCore clamps D to "
            "a minimum of 1e-6 in its 10^-3 mm^2/s units before the phase graph."
        ),
        "seq_path": str(seq_path),
        "seq_for_waveforms": reread,
        "fov_y_m": fov_y,
        "fov_x_m": fov_x,
        "voxel_m_y": float(voxel_m_y),
        "voxel_m_x": float(voxel_m_x),
        "flip_deg": float(flip_deg),
        "tr_requested_s": float(tr),
        "spoil_duration_s": spoiler_duration(
            DEMO_SPOIL_FOVS * float(nx) / fov_x, mrzero_system()
        ),
        "seed": int(seed),
        "labels": np.asarray(labels_yx),
        "pd": np.asarray(pd_yx, dtype=np.float32),
    }


def _kx0_index(nx: int) -> int:
    return int(np.argmin(np.abs(np.fft.fftshift(np.fft.fftfreq(int(nx))))))


def isocenter_steady_probe(
    pd_yx: np.ndarray,
    t1_yx: np.ndarray,
    t2_yx: np.ndarray,
    labels_yx: np.ndarray,
    *,
    voxel_m_y: float,
    voxel_m_x: float,
    n_dummy: int,
    n_lines: int,
    flip_deg: float,
    tr: float,
    seed: int,
    seq_path: Path,
) -> dict:
    """Echo of one point isochromat at the isocenter, ky = 0 on every TR.

    The crusher adds no phase at the origin, so this is the slow case: only
    T2 and quadratic RF spoiling eat the residual transverse magnetization.
    The reported window is the ``n_lines`` TRs that follow ``n_dummy``.
    """
    ny, nx = pd_yx.shape
    if voxel_m_y != voxel_m_x:
        raise ValueError("the steady-state probe expects square voxels")
    y, x = ny // 2, nx // 2
    order = np.full(int(n_dummy) + int(n_lines), ny // 2, dtype=np.int64)
    tissues = {}
    for name, value in (("GM", 1), ("WM", 2), ("CSF", 3)):
        selected = np.asarray(labels_yx) == value
        if not np.any(selected):
            continue
        pd_med = float(np.median(np.asarray(pd_yx)[selected]))
        t1_med = float(np.median(np.asarray(t1_yx)[selected]))
        t2_med = float(np.median(np.asarray(t2_yx)[selected]))
        grid_pd = np.zeros((ny, nx), dtype=np.float32)
        grid_t1 = np.ones((ny, nx), dtype=np.float32)
        grid_t2 = np.full((ny, nx), np.float32(0.1), dtype=np.float32)
        grid_labels = np.zeros((ny, nx), dtype=np.int32)
        grid_pd[y, x] = np.float32(pd_med)
        grid_t1[y, x] = np.float32(t1_med)
        grid_t2[y, x] = np.float32(t2_med)
        grid_labels[y, x] = value
        seq = build_centric_spoiled_gre(
            nx,
            ny,
            nx * float(voxel_m_x),
            ny * float(voxel_m_y),
            order,
            n_dummy=0,
            tr=tr,
            flip_deg=flip_deg,
        )
        seq_path = Path(seq_path)
        seq.write(str(seq_path))
        probes = _tissue_probes(grid_t1, grid_t2, grid_labels)
        data, mrseq, _phantom = simulate_lines(
            seq_path,
            grid_pd,
            grid_t1,
            grid_t2,
            voxel_m_y=voxel_m_y,
            voxel_m_x=voxel_m_x,
            seed=seed,
        )
        signal, notes, _n_states = execute_phase_graph(mrseq, data, probes)
        lines = _signal_to_lines(signal, 0, order.size, nx)
        echo = lines[:, _kx0_index(nx)]
        window = echo[int(n_dummy) : int(n_dummy) + int(n_lines)]
        magnitude = np.abs(window)
        phase = np.unwrap(np.angle(window))
        reread = pp.Sequence(mrzero_system())
        reread.read(str(seq_path))
        grid = acquisition_k_errors(
            reread,
            nx=nx,
            ny=ny,
            fov_x=nx * float(voxel_m_x),
            fov_y=ny * float(voxel_m_y),
            order=order,
            n_dummy=0,
        )
        bin_x = 1.0 / (nx * float(voxel_m_x))
        if grid["kx_err_per_m"] > 1e-3 * bin_x or grid["kz_max_abs_per_m"] > 1e-6:
            raise RuntimeError(f"isocenter probe is off the FFT grid: {grid}")
        played = float(reread.duration()[0]) / float(order.size)
        formula = spoiled_gre_ernst_echo(pd_med, t1_med, t2_med, flip_deg, played, grid["te_s"])
        mean = float(np.mean(magnitude))
        tissues[name] = {
            "PD": pd_med,
            "T1": t1_med,
            "T2": t2_med,
            "echo_mean": mean,
            "echo_ptp_over_mean": float(np.ptp(magnitude) / mean),
            "phase_ptp_deg": float(np.rad2deg(np.ptp(phase))),
            "ernst_formula": formula,
            "echo_over_ernst": float(mean / formula),
            "played_tr_s": played,
            "te_s": float(grid["te_s"]),
            "prepass_warnings": notes,
            "placement": (
                "One point isochromat at voxel index (ny/2, nx/2), which the "
                "centered affine puts at the isocenter. Every TR is ky = 0. "
                "PD, T1, and T2 are the medians of that winner-take-all label on "
                "the painted grid. The imaging object is the partial-volume "
                "isochromat list, not this one voxel. The probe checks that these "
                "three relaxations stay still across the imaging train."
            ),
        }
    if set(tissues) != {"GM", "WM", "CSF"}:
        raise RuntimeError(f"steady-state probe missing a tissue: {sorted(tissues)}")
    worst = max(tissues.values(), key=lambda item: item["echo_ptp_over_mean"])
    return {
        "tissues": tissues,
        "window": (
            f"The window is the {n_lines} TRs after {n_dummy} leading ky = 0 TRs. "
            "Those leading TRs are the dummy count used for imaging."
        ),
        "worst_echo_ptp_over_mean": float(worst["echo_ptp_over_mean"]),
        "worst_phase_ptp_deg": float(
            max(item["phase_ptp_deg"] for item in tissues.values())
        ),
    }


def ernst_comparison(pd_yx, t1_yx, t2_yx, labels_yx, image, flip_deg, tr, te, reference=None) -> dict:
    """Analytic spoiled GRE versus the simulated magnitude.

    ``reference``, when given, is the compartment sum already evaluated at
    this flip, TR, and TE. Otherwise the map is one Ernst factor per voxel
    from that voxel's painted T1, T2, and PD.
    """
    labels = np.asarray(labels_yx)
    brain = labels > 0
    if reference is None:
        pd_yx = np.asarray(pd_yx, dtype=np.float64)
        t1_yx = np.asarray(t1_yx, dtype=np.float64)
        t2_yx = np.asarray(t2_yx, dtype=np.float64)
        t1_safe = np.where(brain, np.maximum(t1_yx, 1e-6), 1.0)
        t2_safe = np.where(brain, np.maximum(t2_yx, 1e-6), 1.0)
        alpha = float(np.deg2rad(float(flip_deg)))
        e1 = np.exp(-float(tr) / t1_safe)
        mz = (1.0 - e1) / (1.0 - e1 * np.cos(alpha))
        ernst = pd_yx * np.sin(alpha) * mz * np.exp(-float(te) / t2_safe)
        ernst = np.where(brain, ernst, 0.0)
        expression = (
            "PD * sin(alpha) * (1-E1)/(1-E1*cos(alpha)) * exp(-TE/T2), "
            "E1 = exp(-played_TR/T1). Perfect spoiling is assumed. "
            "Background and unlabeled voxels are 0."
        )
    else:
        ernst = np.asarray(reference, dtype=np.float64)
        expression = (
            "Sum over WM, GM, and CSF compartments of "
            "PD_c * sin(alpha) * (1-E1_c)/(1-E1_c*cos(alpha)) * exp(-TE/T2_c), "
            "E1_c = exp(-played_TR/T1_c). Perfect spoiling is assumed. "
            "A channel at or below 0.01 does not contribute. "
            "This is not a winner-take-all T1."
        )
    magnitude = np.abs(image)
    mask = brain if np.any(ernst[brain]) else ernst > 0
    denom = float(np.linalg.norm(ernst[mask]))
    nrmse = float(np.linalg.norm(magnitude[mask] - ernst[mask]) / denom)
    return {
        "expression": expression,
        "nrmse_inside_brain_mask": nrmse,
        "tissue_mean_ernst": tissue_means(ernst, labels),
        "note": (
            "This map is a comparison only. The committed image is the "
            "phase-graph IFFT. It is not replaced by this expression, and "
            "the comparison is not a T1 or proton-density fit."
        ),
    }


def run_brainweb_kspace_process(
    *,
    factor: int = DEMO_FACTOR,
    n_dummy: int = DEMO_N_DUMMY,
    seed: int = DEMO_SEED,
    seq_path: Path,
) -> dict:
    """The committed demo: processed hero grid, one spatial simulation."""
    grid = stride_brainweb(factor)
    pd = np.array(grid["pd"], dtype=np.float32, copy=True)
    # The loader paints T1 only where a tissue fraction exceeds 0.01. A voxel
    # can still carry a tiny PD and no label. It is not given an invented T1.
    unlabeled = (grid["labels"] == 0) & (pd > DEMO_PD_THRESHOLD)
    n_unlabeled = int(np.count_nonzero(unlabeled))
    pd[grid["labels"] == 0] = 0.0
    compartments = grid["compartments"]
    result = run_encoded_gre(
        pd,
        grid["t1"],
        grid["t2"],
        grid["labels"],
        voxel_m_y=grid["processing"]["voxel_mm"] * 1e-3,
        voxel_m_x=grid["processing"]["voxel_mm"] * 1e-3,
        seq_path=seq_path,
        n_dummy=n_dummy,
        seed=seed,
        compartments=compartments,
    )
    result["processing"] = grid["processing"]
    result["processing"]["unlabeled_pd_voxels_not_simulated"] = n_unlabeled
    result["processing"]["unlabeled_pd_note"] = (
        f"{n_unlabeled} voxel(s) on this grid have proton density above "
        f"{DEMO_PD_THRESHOLD:g} and no GM/WM/CSF label. A channel at or below "
        "0.01 is not an isochromat. Those voxels are not given an invented T1. "
        "The qMRI hero still paints one T1 per winning label; this path does not."
    )
    result["compartments"] = compartments
    result["mask"] = grid["mask"]
    result["pd"] = pd
    probe_path = Path(seq_path).with_name(Path(seq_path).stem + "_probe.seq")
    try:
        probe = isocenter_steady_probe(
            pd,
            grid["t1"],
            grid["t2"],
            grid["labels"],
            voxel_m_y=result["voxel_m_y"],
            voxel_m_x=result["voxel_m_x"],
            n_dummy=int(n_dummy),
            n_lines=int(result["order"].size),
            flip_deg=result["flip_deg"],
            tr=result["tr_requested_s"],
            seed=seed,
            seq_path=probe_path,
        )
    finally:
        probe_path.unlink(missing_ok=True)
    for item in probe["tissues"].values():
        # The two sequences are the same blocks; subtraction noise is ~1e-16 s.
        tr_ok = abs(item["played_tr_s"] - result["played_tr_s"]) <= 1e-12
        te_ok = abs(item["te_s"] - result["grid"]["te_s"]) <= 1e-12
        if not tr_ok or not te_ok:
            raise RuntimeError(
                "isocenter probe timing does not match the imaging sequence: "
                f"TR {item['played_tr_s']} vs {result['played_tr_s']}, "
                f"TE {item['te_s']} vs {result['grid']['te_s']}"
            )
        if item["prepass_warnings"]:
            raise RuntimeError(f"isocenter probe prepass warnings: {item['prepass_warnings']}")
    result["steady_probe"] = probe
    reference = ernst_of_compartments(
        compartments,
        pd.shape,
        result["flip_deg"],
        result["played_tr_s"],
        result["grid"]["te_s"],
    )
    result["ernst_reference"] = reference
    result["ernst_comparison"] = ernst_comparison(
        pd,
        grid["t1"],
        grid["t2"],
        grid["labels"],
        result["image"],
        result["flip_deg"],
        result["played_tr_s"],
        result["grid"]["te_s"],
        reference=reference,
    )
    if probe["worst_echo_ptp_over_mean"] < 0.01 and probe["worst_phase_ptp_deg"] < 1.0:
        result["steady_clause"] = (
            "After these dummies, an isocenter point isochromat of GM, WM, or CSF "
            "changes by less than 1% in magnitude and less than 1 degree in phase "
            "across the imaging train. "
        )
    else:
        result["steady_clause"] = (
            "After these dummies the isocenter echo is not yet still: the largest "
            f"magnitude change across the imaging train is "
            f"{probe['worst_echo_ptp_over_mean']:.4g} of the mean and the largest "
            f"phase change is {probe['worst_phase_ptp_deg']:.4g} degrees. "
        )
    return result


def magnitude_sha256(image: np.ndarray) -> str:
    """SHA-256 of the magnitude array, little-endian float64, C order."""
    magnitude = np.ascontiguousarray(np.abs(image), dtype=np.float64)
    return hashlib.sha256(magnitude.tobytes()).hexdigest()


def _label_values(magnitude: np.ndarray, labels: np.ndarray, value: int) -> np.ndarray:
    selected = np.asarray(labels) == value
    if not np.any(selected):
        return np.asarray([], dtype=np.float64)
    return np.asarray(magnitude, dtype=np.float64)[selected]


def tissue_means(magnitude: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    means = {}
    for name, value in (("background", 0), ("GM", 1), ("WM", 2), ("CSF", 3)):
        values = _label_values(magnitude, labels, value)
        means[name] = float(np.mean(values)) if values.size else float("nan")
    return means


def tissue_spread(magnitude: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]:
    """Spread inside the winner-take-all label. The signal is the compartment sum."""
    spread = {}
    for name, value in (("background", 0), ("GM", 1), ("WM", 2), ("CSF", 3)):
        values = _label_values(magnitude, labels, value)
        if values.size == 0:
            spread[name] = {"std": float("nan"), "cv": float("nan"), "p05": float("nan"), "p95": float("nan")}
            continue
        mean = float(np.mean(values))
        std = float(np.std(values))
        spread[name] = {
            "std": std,
            "cv": float(std / mean) if mean else float("nan"),
            "p05": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95)),
        }
    return spread


def waveform_window(result: dict) -> tuple[float, float, list[str]]:
    """Last dummy TR plus the first three imaging TRs (ky = 0, +1, −1)."""
    played = float(result["played_tr_s"])
    n_dummy = int(result["n_dummy"])
    start = (n_dummy - 1) * played if n_dummy else 0.0
    stop = start + 4.0 * played
    labels = ["dummy ky = 0", "imaging ky = 0", "imaging ky = +1", "imaging ky = −1"]
    if n_dummy == 0:
        labels = ["imaging ky = 0", "imaging ky = +1", "imaging ky = −1", "next imaging TR"]
    return start, stop, labels


def load_waveforms(seq_path: Path) -> tuple[list, np.ndarray, float]:
    """``waveforms_and_times(append_RF=True)`` of the file that was simulated."""
    seq = pp.Sequence(mrzero_system())
    seq.read(str(seq_path))
    wave, _tfp_ex, _tfp_ref, t_adc, _fp_adc = seq.waveforms_and_times(append_RF=True)
    gamma = float(seq.system.gamma)
    return wave, np.asarray(t_adc, dtype=np.float64), gamma


def _clip_wave(
    channel: np.ndarray, start: float, stop: float, *, magnitude: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if channel.size == 0 or channel.shape[-1] == 0:
        return np.array([start, stop]), np.array([0.0, 0.0])
    time = np.real(np.asarray(channel[0])).astype(np.float64)
    value = np.asarray(channel[1])
    value = np.abs(value) if magnitude else np.real(value)
    value = np.asarray(value, dtype=np.float64)
    keep = (time >= start) & (time <= stop)
    if not np.any(keep):
        return np.array([start, stop]), np.array([0.0, 0.0])
    return time[keep], value[keep]


def plot_waveform_panel(ax, seq_path: Path, result: dict, loaded=None, title: str | None = None) -> None:
    """Four rows from the simulated file: RF, Gx, Gy, and a zero Gz."""
    if loaded is None:
        wave, t_adc, gamma = load_waveforms(Path(seq_path))
    else:
        wave, t_adc, gamma = loaded
    start, stop, labels = waveform_window(result)
    played = float(result["played_tr_s"])
    gx_t, gx = _clip_wave(np.asarray(wave[0]), start, stop)
    gy_t, gy = _clip_wave(np.asarray(wave[1]), start, stop)
    gz_channel = np.asarray(wave[2]) if len(wave) > 2 else np.zeros((2, 0))
    gz_played = gz_channel.size > 0 and gz_channel.shape[-1] > 0 and np.any(np.abs(gz_channel[1]) > 0)
    if gz_played:
        raise RuntimeError("Gz is present in the simulated waveform; this demo does not play Gz")
    rf_t, rf = _clip_wave(np.asarray(wave[3]), start, stop, magnitude=True)
    scale_g = 1e3 / gamma
    scale_rf = 1e6 / gamma
    times = [
        (rf_t - start) * 1e3,
        (gx_t - start) * 1e3,
        (gy_t - start) * 1e3,
        np.array([0.0, (stop - start) * 1e3]),
    ]
    values = [np.abs(rf) * scale_rf, gx * scale_g, gy * scale_g, np.array([0.0, 0.0])]
    names = ["RF (µT)", "Gx (mT/m)", "Gy (mT/m)", "Gz (mT/m), not played"]
    colors = ["#C44E52", "#4C72B0", "#55A868", "#777777"]
    for row, (name, time, value, color) in enumerate(zip(names, times, values, colors)):
        offset = (3 - row) * 1.35
        peak = float(np.max(np.abs(value))) if value.size else 1.0
        peak = max(peak, 1e-6)
        ax.plot(time, offset + value / peak, color=color, lw=0.9)
        ax.text(0.0, offset + 1.05, name, fontsize=7, color=color, va="bottom")
    for boundary in range(5):
        ax.axvline(boundary * played * 1e3, color="0.75", lw=0.4)
    for index, label in enumerate(labels):
        ax.text((index + 0.5) * played * 1e3, 5.55, label, ha="center", va="top", fontsize=6.5)
    adc = t_adc[(t_adc >= start) & (t_adc <= stop)]
    if adc.size:
        ax.plot((adc - start) * 1e3, np.full(adc.shape, 0.15), "|", color="0.2", ms=3)
    ax.set_xlim(0.0, (stop - start) * 1e3)
    ax.set_ylim(-0.3, 5.7)
    ax.set_yticks([])
    ax.set_xlabel("ms from the start of the last dummy TR", fontsize=7, labelpad=1)
    if title is None:
        title = (
            "pypulseq waveforms_and_times of the simulated .seq. "
            "Last dummy TR, then ky = 0, +1, −1. Gz is not played."
        )
    ax.set_title(title, fontsize=8)


def frame_caption(result: dict, n_keep: int) -> str:
    offsets = result["offsets"]
    offset = int(offsets[n_keep - 1]) if n_keep else 0
    return (
        f"imaging line {n_keep}/{offsets.size}   ky = {offset:+d}   "
        f"after {result['n_dummy']} dummy TRs (not shown)"
    )


GIF_WAVEFORM_TITLE = "simulated .seq. Gz is not played."


def gif_subtitle() -> str:
    """Short line on every GIF frame, so the loop is not read as a patient scan."""
    return (
        "Digital phantom, not in-vivo, not a patient. "
        "Gz is not played. No slice selection. Not MT or a quantitative fit."
    )


def honesty_note(result: dict) -> str:
    processing = result["processing"]
    ny = processing["matrix_ny"]
    nx = processing["matrix_nx"]
    factor = int(processing["further_downsample_factor"])
    if factor == 1:
        grid = (
            f"on this {ny}×{nx} processed grid (further downsample factor 1, "
            f"voxel {processing['voxel_mm']:g} mm, no interpolation; "
            f"not the native 0.5 mm volume and not the stored "
            f"{processing['stored_shape_anterior_up'][0]}×"
            f"{processing['stored_shape_anterior_up'][1]} slice)"
        )
    else:
        grid = (
            f"on this {ny}×{nx} grid: integer stride {factor} "
            f"of the {processing['processed_shape_216'][0]}×{processing['processed_shape_216'][1]} "
            f"processed slice (stored {processing['stored_shape_anterior_up'][0]}×"
            f"{processing['stored_shape_anterior_up'][1]} after in-plane subsample "
            f"{processing['inplane_subsample']}), voxel {processing['voxel_mm']:g} mm, "
            f"no interpolation"
        )
    return (
        f"Educational digital-phantom demo. BrainWeb subject 04, mid-axial z=182, "
        f"{grid}. Not in-vivo, not a patient, not a clinical diagnostic tool. "
        f"One MRzero-Core phase-graph simulation of point isochromats "
        f"(compute_graph + execute_graph). One isochromat per WM, GM, or CSF channel "
        f"above 0.01; a mixed voxel is their sum. A single-channel voxel keeps that "
        f"class's one T1 and T2. No within-class map was added. "
        f"Single contrast. Not MT, MTR, MTsat, or qMT, "
        f"and not a quantitative fit. Gz is not played. The RF is one instantaneous "
        f"rotation; there is no slice selection. "
        f"{result['n_dummy']} dummy TRs (ky = 0) are simulated and are not in the animation. "
        f"{result.get('steady_clause', '')}"
        f"Reconstruction is ifftshift(ifft2(fftshift(K))), no roll."
    )


def _style_image_axis(ax, title: str) -> None:
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def render_keyframe(path: Path, result: dict) -> dict[str, str]:
    """Still: waveform, and k-space plus image at four prefixes of the train."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ny = int(result["kspace"].shape[0])
    keeps = [1, max(2, ny // 8), ny // 2, ny]
    floor = kspace_floor(result["kspace"])
    full_log = log_kspace(result["kspace"], floor)
    vmin_k = float(np.min(full_log))
    vmax_k = float(np.max(full_log))
    magnitude = np.abs(result["image"])
    vmax_i = float(np.max(magnitude))
    note = honesty_note(result)
    fig = plt.figure(figsize=(12.8, 9.2))
    grid = fig.add_gridspec(3, 4, height_ratios=[1.25, 1.0, 1.05], hspace=0.38, wspace=0.12)
    ax_w = fig.add_subplot(grid[0, :])
    plot_waveform_panel(ax_w, Path(result["seq_path"]), result)
    for column, n_keep in enumerate(keeps):
        kspace = assemble_kspace(result["lines"], result["order"], ny, result["kspace"].shape[1], n_keep)
        image = cartesian_ifft(kspace)
        ax_k = fig.add_subplot(grid[1, column])
        ax_k.imshow(
            log_kspace(kspace, floor),
            cmap="gray",
            vmin=vmin_k,
            vmax=vmax_k,
            interpolation="nearest",
            origin="upper",
        )
        unit = "line" if n_keep == 1 else "lines"
        _style_image_axis(ax_k, f"log10|K|, {n_keep} {unit}")
        ax_i = fig.add_subplot(grid[2, column])
        ax_i.imshow(
            np.abs(image),
            cmap="gray",
            vmin=0.0,
            vmax=vmax_i,
            interpolation="nearest",
            origin="upper",
        )
        _style_image_axis(ax_i, f"{n_keep} {unit}")
    fig.suptitle(
        "Centric Cartesian spoiled GRE on the BrainWeb digital phantom. "
        "k-space fills in acquisition order; the image is the partial IFFT.",
        fontsize=10,
    )
    fig.text(
        0.01,
        0.005,
        textwrap.fill(note, width=148),
        fontsize=6.4,
        va="bottom",
        ha="left",
    )
    fig.subplots_adjust(left=0.03, right=0.99, top=0.91, bottom=0.20)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return {
        "suptitle": (
            "Centric Cartesian spoiled GRE on the BrainWeb digital phantom. "
            "k-space fills in acquisition order; the image is the partial IFFT."
        ),
        "waveform_title": (
            "pypulseq waveforms_and_times of the simulated .seq. "
            "Last dummy TR, then ky = 0, +1, −1. Gz is not played."
        ),
        "note": note,
        "gif_subtitle": gif_subtitle(),
        "gif_waveform_title": GIF_WAVEFORM_TITLE,
        "frames": [frame_caption(result, n) for n in keeps],
    }


def render_gif(path: Path, result: dict, *, duration_ms: int = 80) -> None:
    """Looping GIF. One frame per imaging line, in acquisition order.

    The waveform panel is the same excerpt in every frame. k-space and the
    image use fixed windows from the full acquisition. Pillow writes the file.
    """
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    ny, nx = result["kspace"].shape
    floor = kspace_floor(result["kspace"])
    full_log = log_kspace(result["kspace"], floor)
    vmin_k = float(np.min(full_log))
    vmax_k = float(np.max(full_log))
    vmax_i = float(np.max(np.abs(result["image"])))
    loaded = load_waveforms(Path(result["seq_path"]))
    frames: list[Image.Image] = []
    for n_keep in range(1, int(result["order"].size) + 1):
        kspace = assemble_kspace(result["lines"], result["order"], ny, nx, n_keep)
        image = cartesian_ifft(kspace)
        fig = plt.figure(figsize=(11.4, 4.5))
        grid = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.12)
        ax_w = fig.add_subplot(grid[0, 0])
        plot_waveform_panel(
            ax_w,
            Path(result["seq_path"]),
            result,
            loaded=loaded,
            title=GIF_WAVEFORM_TITLE,
        )
        ax_k = fig.add_subplot(grid[0, 1])
        ax_k.imshow(
            log_kspace(kspace, floor),
            cmap="gray",
            vmin=vmin_k,
            vmax=vmax_k,
            interpolation="nearest",
            origin="upper",
        )
        _style_image_axis(ax_k, "log10|K|, fixed window")
        ax_i = fig.add_subplot(grid[0, 2])
        ax_i.imshow(
            np.abs(image),
            cmap="gray",
            vmin=0.0,
            vmax=vmax_i,
            interpolation="nearest",
            origin="upper",
        )
        _style_image_axis(ax_i, "partial IFFT magnitude")
        fig.suptitle(frame_caption(result, n_keep), fontsize=9, y=0.98)
        fig.text(0.01, 0.012, gif_subtitle(), fontsize=7, va="bottom")
        fig.subplots_adjust(left=0.04, right=0.99, top=0.82, bottom=0.14, wspace=0.16)
        fig.canvas.draw()
        buffer = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buffer[:, :, :3].copy()))
        plt.close(fig)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=int(duration_ms),
        loop=0,
        optimize=False,
    )


def metrics_document(result: dict, captions: dict[str, str]) -> dict:
    """JSON record. Numbers are from this run. The JSON is not rounded."""
    processing = result["processing"]
    magnitude = np.abs(result["image"])
    floor = kspace_floor(result["kspace"])
    full_log = log_kspace(result["kspace"], floor)
    means = tissue_means(magnitude, result["labels"])
    return {
        "method": "centric_cartesian_spoiled_gre_mrzero_phase_graph",
        "scope": (
            "Educational digital-phantom demo. BrainWeb subject 04, mid-axial z=182, "
            "on the strided processed grid described below. Not a clinical diagnostic tool. "
            "Not in-vivo or scanner validation. Not a patient. Not a patient-specific digital twin. "
            "The circular WM/GM/CSF disk is not this object, and that disk is not a brain."
        ),
        "claim": (
            "One MRzero-Core spatial simulation (point isochromats, TissueDict.build, "
            "compute_graph + execute_graph) of the centric Cartesian spoiled GRE whose "
            ".seq was written for this run. One isochromat per BrainWeb WM, GM, or CSF "
            "channel above 0.01. A voxel with several channels is the sum of those "
            "isochromats. Partial images are the Cartesian IFFT of the first acquired lines. "
            "Not a reproduction of a paper. Not MT, MTR, MTsat, or qMT. Not a quantitative fit. "
            "Not a within-class T1 or T2 map."
        ),
        "not_done": [
            "slice selection",
            "a played Gz lobe",
            "multiple contrasts or a VFA/T2/MT fit",
            "in-vivo or scanner data",
            "radial, spiral, NUFFT, or CG-SENSE",
            "a within-class T1 or T2 map",
            "fat, skull, scalp, or vessels",
        ],
        "mrzero": {
            "package": "MRzeroCore",
            "version": version("MRzeroCore"),
            "license": "AGPL-3.0",
            "call": "compute_graph + execute_graph",
            "voxel_shape": "point",
            "backend": "pulseq_rs",
            "samples_onres": 1,
            "rf_model": (
                "One instantaneous rotation per TR. The pypulseq waveform shows the "
                "200 µs block that was written into the .seq. MRzero does not integrate "
                "that block as a finite RF and does not select a slice."
            ),
            "n_voxels": result["n_voxels"],
            "n_states": result["n_states"],
            "max_state_count": MAX_STATE_COUNT,
            "min_state_mag": MIN_STATE_MAG,
            "min_emitted_signal": MIN_EMITTED_SIGNAL,
            "min_latent_signal": MIN_LATENT_SIGNAL,
            "prepass_warnings": result["prepass_warnings"],
            "tissues": result["probes"],
            "T2dash_s": DEMO_T2DASH_S,
            "B0_Hz": 0.0,
            "nyquist_per_m": result["nyquist_per_m"],
            "nyquist_note": (
                "MRzero records 1/(2 * voxel size) as the phase-graph Nyquist "
                "frequency. States past that frequency are still kept. On a point "
                "isochromat the dephasing factor is 1 at every k, so a state "
                "outside the Cartesian grid still emits. The Gx spoiler is two "
                "readout widths, which is two cycles per voxel. A point isochromat "
                "has no width, so that lobe only adds a phase k·r. At the isocenter "
                "the phase is zero. Residual transverse magnetization then dies by "
                "T2 and by the quadratic RF spoil. CSF T2 is about 0.33 s, so that "
                "takes several hundred dummy TRs. The prepass did not drop those states."
            ),
            "diffusion": result["diffusion_clamp_note"],
            "noise": "none",
        },
        "processing": processing,
        "protocol": {
            "seed": result["seed"],
            "flip_deg": result["flip_deg"],
            "tr_requested_s": result["tr_requested_s"],
            "played_tr_s": result["played_tr_s"],
            "te_s": result["grid"]["te_s"],
            "matrix_ny": processing["matrix_ny"],
            "matrix_nx": processing["matrix_nx"],
            "fov_y_m": result["fov_y_m"],
            "fov_x_m": result["fov_x_m"],
            "voxel_mm": processing["voxel_mm"],
            "n_dummy": result["n_dummy"],
            "dummy_ky_offset": 0,
            "dummies_in_animation": False,
            "n_imaging_lines": int(result["order"].size),
            "ky_order": "centric: 0, +1, -1, +2, -2, ...",
            "ky_offsets": [int(v) for v in result["offsets"]],
            "rf_spoil_deg": DEMO_RF_SPOIL_DEG,
            "rf_spoil": (
                "Quadratic Pulseq increment. rf_inc grows by 117 degrees each TR; "
                "the RF phase grows by rf_inc. The ADC phase_offset equals that RF phase. "
                "MRzero stores the ADC phase as pi/2 minus the Pulseq phase, which cancels "
                "the -i in its excitation operator."
            ),
            "spoil_gx_fovs": DEMO_SPOIL_FOVS,
            "spoil_duration_s": result["spoil_duration_s"],
            "spoil": (
                "After the readout and phase-encode rewinds, an unbalanced Gx lobe of "
                "2 * nx / fov_x cycles/m is not rewound. Its duration is the longer of "
                "1.2 ms and the shortest trapezoid that can carry that area "
                "(JSON spoil_duration_s). Gz is not played."
            ),
            "gz": "not played",
            "slice_selection": "none",
            "readout_axis": "x (columns, left-right)",
            "phase_encode_axis": "y (rows, anterior-up)",
        },
        "trajectory": {
            "kx_err_per_m": result["grid"]["kx_err_per_m"],
            "ky_err_per_m": result["grid"]["ky_err_per_m"],
            "kz_max_abs_per_m": result["grid"]["kz_max_abs_per_m"],
            "grid": "fftshift(fftfreq(nx)) * nx / fov_x, and (ky_index - ny/2) / fov_y",
            "reconstruction": "ifftshift(ifft2(fftshift(K))), norm=backward, no roll",
        },
        "display": {
            "kspace": "log10|K|, grayscale, nearest-neighbour, fixed window from the full acquisition",
            "kspace_floor": floor,
            "kspace_log10_vmin": float(np.min(full_log)),
            "kspace_log10_vmax": float(np.max(full_log)),
            "image": "magnitude, grayscale, nearest-neighbour, fixed window 0 to the full-recon maximum",
            "image_vmin": 0.0,
            "image_vmax": float(np.max(magnitude)),
            "unacquired_lines": "zero in K, so they sit on the log floor",
        },
        "steady_state": {
            "note": (
                "Dummy TRs are the DC line, with an ADC, simulated and then discarded. "
                "They are not in the animation. The probe below is a separate "
                "one-voxel run with the same block timings and ky = 0 on every TR, "
                "so the crusher phase at the isocenter is zero. The window is the "
                "imaging-train length after those dummies. "
                "T2 decay during the readout stays in the signal. The IFFT does not remove it. "
                "The analytic Ernst expression assumes perfect spoiling. The ratio "
                "echo_over_ernst is the simulated mean divided by that expression. "
                "A ratio other than 1 is the phase-graph steady state, not a failed dummy count, "
                "when echo_ptp_over_mean and phase_ptp_deg are small."
            ),
            "probe": result["steady_probe"],
        },
        "ernst_comparison": result["ernst_comparison"],
        "tissue_mean_magnitude": means,
        "tissue_magnitude_spread": tissue_spread(magnitude, result["labels"]),
        "tissue_magnitude_spread_note": (
            "Means, standard deviations, and percentiles use the winner-take-all "
            "GM/WM/CSF label. The magnitude is the partial-volume sum, so a label "
            "is not one intensity where that voxel also holds another channel above 0.01. "
            "A voxel with only one such channel still has that class's single T1 and T2."
        ),
        "magnitude_sha256": magnitude_sha256(result["image"]),
        "kspace_magnitude_sha256": magnitude_sha256(result["kspace"]),
        "captions": captions,
        "repository_license": "MIT",
        "mrzero_license": "AGPL-3.0",
    }


def write_metrics(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n")
