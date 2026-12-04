"""Cartesian CG-SENSE on the circular disk, with a zero-filled Roemer baseline.

The iteration is the conjugate-gradient solution of the SENSE normal equations
(Pruessmann et al., MRM 2001) for a uniform Cartesian grid and known coil
maps. Samples already lie on the FFT grid, so there is no gridding step and
no density-compensation weight. The disk demo passes no Tikhonov term.
``cg_sense(..., tikhonov=λ)`` adds λI for the BrainWeb comparison. That
comparison is not this disk path.

This is not a reproduction of that paper, and it is not a reproduction of
Maier et al., MRM 2021, who revisited the same algorithm on radial in-vivo
challenge data.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Tuple

import numpy as np

from auto_qmri.phantom import BrainPhantom, build_brain_phantom
from auto_qmri.sequences.pypulseq_protocols import (
    adc_kspace_cycles,
    cartesian_spoiled_gre,
    echo_time_s,
)
from auto_qmri.twopool import spgr_steady_mz_map

# Documented demo protocol. The committed figure uses these values and seed 42.
DEMO_MATRIX = 64
DEMO_FOV_M = 0.192
DEMO_TR_S = 15e-3
DEMO_FLIP_DEG = 20.0
DEMO_ACCELERATION = 2
DEMO_N_COILS = 4
DEMO_KSPACE_SNR = 30.0
DEMO_SEED = 42
CG_MAX_ITER = 80
CG_TOL = 1e-8


def fft2c(image: np.ndarray) -> np.ndarray:
    """Orthonormal 2D FFT, DC at the centre of the array."""
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image), norm="ortho"))


def ifft2c(kspace: np.ndarray) -> np.ndarray:
    """Inverse of ``fft2c``."""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace), norm="ortho"))


def phase_encode_mask(
    n: int,
    acceleration: int,
    nx: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Regular ky undersampling that keeps the DC row of the shifted grid.

    The mask is True on sampled rows. ``ky_indices`` are those row numbers.
    ``nx`` defaults to ``n``. Rows are the phase-encode axis.
    """
    if acceleration < 1:
        raise ValueError("acceleration must be >= 1")
    ny = int(n)
    nx = ny if nx is None else int(nx)
    dc = ny // 2
    offset = dc % int(acceleration)
    keep = (np.arange(ny) % int(acceleration)) == offset
    mask = np.zeros((ny, nx), dtype=bool)
    mask[keep, :] = True
    return mask, np.flatnonzero(keep).astype(np.int64)


def synthetic_coil_maps(n: int, n_coils: int = 4, *, nx: int | None = None) -> np.ndarray:
    """Smooth complex sensitivities, peak-normalized per coil.

    Four coils sit on the left, right, top, and bottom of the field of view.
    Extra coils, if requested, reuse those centres. These maps are the known
    sensitivities passed to CG-SENSE. They are not estimated from k-space.
    Coordinates are normalized by each axis length, so a square call matches
    the circular-disk maps. ``nx`` defaults to ``n``.
    """
    if n_coils < 1:
        raise ValueError("n_coils must be >= 1")
    ny = int(n)
    nx = ny if nx is None else int(nx)
    yy, xx = np.mgrid[0:ny, 0:nx]
    y = (yy - (ny - 1) / 2.0) / ny
    x = (xx - (nx - 1) / 2.0) / nx
    centres = ((0.0, -0.42), (0.0, 0.42), (-0.42, 0.0), (0.42, 0.0))
    maps = []
    for c in range(n_coils):
        cy, cx = centres[c % len(centres)]
        mag = np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2.0 * 0.48**2))
        phase = np.exp(1j * (0.35 * c) * (x + 0.5 * y))
        coil = mag * phase
        peak = np.max(np.abs(coil))
        maps.append(coil / peak if peak > 0 else coil)
    return np.stack(maps).astype(np.complex128)


def ernst_weighted_image(
    phantom: BrainPhantom,
    flip_deg: float,
    tr: float,
    te: float,
) -> np.ndarray:
    """Analytic spoiled-GRE contrast: PD * sin(alpha) * Ernst(Mz) * exp(-TE/T2).

    Same Ernst factor as the analytic VFA path (``spgr_steady_mz_map``). The
    T2 weight is the echo attenuation at ``te``. Background stays zero. This
    is the image CG-SENSE is asked to recover. It is not a T1 or T2 fit.
    """
    alpha = np.deg2rad(float(flip_deg))
    mz = np.asarray(spgr_steady_mz_map(phantom.T1, tr, alpha), dtype=np.float64)
    t2 = np.maximum(np.asarray(phantom.T2, dtype=np.float64), 1e-6)
    image = np.asarray(phantom.PD, dtype=np.float64) * np.sin(alpha) * mz * np.exp(-float(te) / t2)
    return np.where(phantom.mask > 0, image, 0.0).astype(np.complex128)


def encode(image: np.ndarray, sensitivities: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Multi-coil Cartesian encoding. Unsampled ky rows are zero."""
    encoded = np.zeros((sensitivities.shape[0],) + image.shape, dtype=np.complex128)
    for c in range(sensitivities.shape[0]):
        kspace = fft2c(sensitivities[c] * image)
        encoded[c] = np.where(mask, kspace, 0.0)
    return encoded


def add_complex_noise(
    kspace: np.ndarray,
    snr: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Add circular complex Gaussian noise.

    ``snr`` is ``rms(|k|) / sigma`` with ``sigma**2 = E[|noise|^2]``, using the
    rms of the array that is passed in (the fully sampled multi-coil k-space
    in the demo). Real and imaginary parts share that variance.
    """
    if snr <= 0:
        raise ValueError("snr must be positive")
    rms = float(np.sqrt(np.mean(np.abs(kspace) ** 2)))
    sigma = rms / float(snr) if rms > 0 else 0.0
    noise = sigma * (
        rng.standard_normal(kspace.shape) + 1j * rng.standard_normal(kspace.shape)
    ) / np.sqrt(2.0)
    return kspace + noise, sigma


def adjoint(kspace: np.ndarray, sensitivities: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """E^H y. Missing lines in ``kspace`` are ignored even if they are nonzero."""
    image = np.zeros(sensitivities.shape[1:], dtype=np.complex128)
    for c in range(sensitivities.shape[0]):
        kept = np.where(mask, kspace[c], 0.0)
        image += np.conj(sensitivities[c]) * ifft2c(kept)
    return image


def apply_ehe(image: np.ndarray, sensitivities: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """E^H E x for uniform Cartesian sampling (no density weights)."""
    accumulated = np.zeros(image.shape, dtype=np.complex128)
    for c in range(sensitivities.shape[0]):
        kspace = fft2c(sensitivities[c] * image)
        kspace = np.where(mask, kspace, 0.0)
        accumulated += np.conj(sensitivities[c]) * ifft2c(kspace)
    return accumulated


def cg_sense(
    kspace: np.ndarray,
    sensitivities: np.ndarray,
    mask: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-8,
    tikhonov: float = 0.0,
    record_history: bool = False,
    reference: np.ndarray | None = None,
    reference_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Solve (E^H E + λ I) x = E^H y by conjugate gradients, starting at zero.

    ``tikhonov`` is λ. The default λ = 0 is E^H E x = E^H y, with the same
    arithmetic as before this argument existed. There is no preconditioner.
    ``tol`` is on the normal-equation residual relative to ``||E^H y||``.
    That residual is not the image error against the phantom.

    λ multiplies the identity in image space. It is the diagonal term in
    Maier et al., MRM 2021, Equation (3). Passing it is not a reproduction
    of that paper. ``record_history`` stores the relative residual after the
    zero start and after each update. A ``reference`` also stores magnitude
    NRMSE on ``reference_mask``. Those curves are evaluation. They do not
    change the updates.
    """
    lam = float(tikhonov)
    if lam < 0.0:
        raise ValueError("tikhonov must be >= 0")
    rhs = adjoint(kspace, sensitivities, mask)
    image = np.zeros(rhs.shape, dtype=np.complex128)
    residual = rhs.copy()
    direction = residual.copy()
    residual_norm_sq = float(np.vdot(residual, residual).real)
    rhs_norm = float(np.sqrt(max(residual_norm_sq, 0.0)))
    residual_history: list[float] = []
    nrmse_history: list[float] = []

    def _history(relative_residual: float) -> None:
        if not record_history:
            return
        residual_history.append(float(relative_residual))
        if reference is not None:
            if reference_mask is None:
                raise ValueError("reference_mask is required when reference is set")
            nrmse_history.append(nrmse_magnitude(image, reference, reference_mask))

    def _finish(iterations: int, relative_residual: float, hit: bool) -> Dict[str, object]:
        info: Dict[str, object] = {
            "iterations": iterations,
            "relative_residual": float(relative_residual),
            "hit_tolerance": bool(hit),
        }
        if record_history:
            info["relative_residual_history"] = residual_history
            if reference is not None:
                info["nrmse_magnitude_history"] = nrmse_history
        return info

    _history(1.0 if rhs_norm != 0.0 else 0.0)
    iterations = 0
    if rhs_norm == 0.0:
        return image, _finish(0, 0.0, True)
    for iterations in range(1, int(max_iter) + 1):
        applied = apply_ehe(direction, sensitivities, mask)
        # λ = 0 must not add a zero multiple. That keeps the disk path's
        # residual on the same operations as the unregularized solver.
        if lam != 0.0:
            applied = applied + lam * direction
        denom = float(np.vdot(direction, applied).real)
        if denom <= 0.0:
            break
        alpha = residual_norm_sq / denom
        image = image + alpha * direction
        residual = residual - alpha * applied
        next_norm_sq = float(np.vdot(residual, residual).real)
        relative = float(np.sqrt(max(next_norm_sq, 0.0)) / rhs_norm)
        _history(relative)
        if relative < tol:
            return image, _finish(iterations, relative, True)
        direction = residual + (next_norm_sq / residual_norm_sq) * direction
        residual_norm_sq = next_norm_sq
    relative = float(np.sqrt(max(residual_norm_sq, 0.0)) / rhs_norm)
    return image, _finish(iterations, relative, bool(relative < tol))


def sampled_data_residual(
    image: np.ndarray,
    kspace: np.ndarray,
    sensitivities: np.ndarray,
    mask: np.ndarray,
) -> float:
    """||E x - y|| on the Cartesian samples. Unsampled lines are zero in both."""
    predicted = encode(image, sensitivities, mask)
    measured = np.where(mask, kspace, 0.0)
    return float(np.linalg.norm(predicted - measured))


def roemer(coil_images: np.ndarray, sensitivities: np.ndarray) -> np.ndarray:
    """Roemer combination with the known sensitivities: sum(S* I) / sum(|S|^2)."""
    numerator = np.sum(np.conj(sensitivities) * coil_images, axis=0)
    denominator = np.sum(np.abs(sensitivities) ** 2, axis=0)
    return numerator / np.maximum(denominator, 1e-12)


def zero_filled_roemer(
    kspace: np.ndarray,
    sensitivities: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Inverse DFT of the zero-filled coil data, then Roemer combination.

    This is the Cartesian adjoint with a sum-|S|^2 intensity correction.
    It is the baseline next to CG-SENSE. It is not the gridded initial image
    from Pruessmann et al. 2001, because this sampling needs no gridding.
    """
    coils = np.stack([ifft2c(np.where(mask, kspace[c], 0.0)) for c in range(kspace.shape[0])])
    return roemer(coils, sensitivities)


def magnitude_sha256(image: np.ndarray) -> str:
    """SHA-256 of the magnitude image as contiguous float64 bytes.

    Reconstructed bytes follow NumPy's CPU kernels. x86-64-v3 and x86-64-v4
    differ in the last bits, so this digest is not a cross-runner identity.
    """
    values = np.ascontiguousarray(np.abs(image), dtype=np.float64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def nrmse_magnitude(estimate: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    """NRMSE of magnitudes on ``mask``. Zero reference norm returns NaN."""
    active = np.asarray(mask) > 0
    error = np.abs(estimate)[active] - np.abs(reference)[active]
    ref = np.abs(reference)[active]
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return float("nan")
    return float(np.linalg.norm(error) / denom)


def sequence_matches_grid(
    n: int,
    fov: float,
    ky_indices: np.ndarray,
    tr: float,
    flip_deg: float,
    *,
    ny: int | None = None,
    fov_y: float | None = None,
) -> Dict[str, object]:
    """Build the Pulseq GRE and measure how far ADC samples sit from the FFT grid.

    ``n`` and ``fov`` are the readout axis. ``ny`` and ``fov_y`` default to
    those values (square grid).
    """
    nx = int(n)
    ny = nx if ny is None else int(ny)
    fov_x = float(fov)
    fov_y = fov_x if fov_y is None else float(fov_y)
    seq = cartesian_spoiled_gre(
        nx, fov_x, ky_indices, tr=tr, flip_deg=flip_deg, ny=ny, fov_y=fov_y
    )
    k = adc_kspace_cycles(seq)
    n_lines = len(ky_indices)
    if k.shape[1] != nx * n_lines:
        raise RuntimeError(f"expected {nx * n_lines} ADC samples, got {k.shape[1]}")
    target_kx = np.fft.fftshift(np.fft.fftfreq(nx)) * nx / fov_x
    kx_err = 0.0
    ky_err = 0.0
    for line, ky_index in enumerate(ky_indices):
        sl = k[:, line * nx : (line + 1) * nx]
        kx_err = max(kx_err, float(np.max(np.abs(sl[0] - target_kx))))
        target_ky = (float(ky_index) - ny / 2.0) / fov_y
        ky_err = max(ky_err, float(np.max(np.abs(sl[1] - target_ky))))
    te = echo_time_s(seq, nx)
    duration = float(seq.duration()[0])
    return {
        "kx_err_per_m": kx_err,
        "ky_err_per_m": ky_err,
        "te_s": te,
        "duration_s": duration,
        "tr_s": duration / max(len(ky_indices), 1),
        "sequence": seq,
    }


def run_cartesian_cgsense(
    *,
    n: int = DEMO_MATRIX,
    fov: float = DEMO_FOV_M,
    tr: float = DEMO_TR_S,
    flip_deg: float = DEMO_FLIP_DEG,
    acceleration: int = DEMO_ACCELERATION,
    n_coils: int = DEMO_N_COILS,
    kspace_snr: float = DEMO_KSPACE_SNR,
    seed: int = DEMO_SEED,
    phantom: BrainPhantom | None = None,
) -> Dict[str, object]:
    """Simulate the Cartesian GRE and reconstruct it.

    The object is the circular WM/GM/CSF disk from ``build_brain_phantom``.
    That disk is not a brain. k-space is the orthonormal DFT of the
    Ernst-weighted image times synthetic coil maps, plus complex Gaussian
    noise. It is not an MRzero isochromat simulation.
    """
    disk = build_brain_phantom(n, n) if phantom is None else phantom
    if disk.ny != n or disk.nx != n:
        raise ValueError(f"phantom shape {(disk.ny, disk.nx)} does not match n={n}")
    mask, ky_indices = phase_encode_mask(n, acceleration)
    grid = sequence_matches_grid(n, fov, ky_indices, tr, flip_deg)
    image = ernst_weighted_image(disk, flip_deg, tr, float(grid["te_s"]))
    sensitivities = synthetic_coil_maps(n, n_coils)
    clean = encode(image, sensitivities, np.ones((n, n), dtype=bool))
    rng = np.random.default_rng(seed)
    noisy, sigma = add_complex_noise(clean, kspace_snr, rng)
    undersampled = np.where(mask[None, :, :], noisy, 0.0)
    full_mask = np.ones((n, n), dtype=bool)
    full = zero_filled_roemer(noisy, sensitivities, full_mask)
    zero_filled = zero_filled_roemer(undersampled, sensitivities, mask)
    reconstructed, cg_info = cg_sense(
        undersampled, sensitivities, mask, max_iter=CG_MAX_ITER, tol=CG_TOL
    )
    disk_mask = disk.mask
    nrmse = {
        "fully_sampled_roemer": nrmse_magnitude(full, image, disk_mask),
        "zero_filled_roemer": nrmse_magnitude(zero_filled, image, disk_mask),
        "cg_sense": nrmse_magnitude(reconstructed, image, disk_mask),
    }
    return {
        "phantom_mask": disk_mask,
        "image": image,
        "sensitivities": sensitivities,
        "ky_mask": mask,
        "ky_indices": ky_indices,
        "fully_sampled_roemer": full,
        "zero_filled_roemer": zero_filled,
        "cg_sense": reconstructed,
        "nrmse": nrmse,
        "cg": cg_info,
        "cg_settings": {"max_iter": CG_MAX_ITER, "tol": CG_TOL},
        "sigma": sigma,
        "te_s": float(grid["te_s"]),
        "tr_s": float(grid["tr_s"]),
        "kx_err_per_m": float(grid["kx_err_per_m"]),
        "ky_err_per_m": float(grid["ky_err_per_m"]),
        "sequence": grid["sequence"],
        "protocol": {
            "matrix": n,
            "fov_m": fov,
            "tr_s": tr,
            "flip_deg": flip_deg,
            "acceleration": acceleration,
            "n_coils": n_coils,
            "kspace_snr": kspace_snr,
            "seed": seed,
            "n_phase_encodes": int(ky_indices.size),
        },
    }


def metrics_document(result: dict) -> dict:
    """JSON-serializable record of one run.

    ``magnitude_sha256`` records the float64 magnitude bytes of this process.
    The object digest is stable. The reconstructed digests are not bit-identical
    across NumPy x86-64-v3 and x86-64-v4 kernels.
    """
    protocol = result["protocol"]
    nrmse = {key: float(value) for key, value in result["nrmse"].items()}
    return {
        "method": "cartesian_cg_sense",
        "scope": (
            "Educational digital-phantom demo on the circular WM/GM/CSF disk. "
            "The disk is not a brain. Not a clinical diagnostic tool. "
            "Not in-vivo or scanner validation. Not an MRzero isochromat simulation."
        ),
        "claim": (
            "Cartesian special case of conjugate-gradient SENSE with known "
            "sensitivities (Pruessmann et al., MRM 2001): uniform ky undersampling, "
            "FFT encoding, no gridding, no density compensation, no Tikhonov term. "
            "Not a reproduction of Pruessmann et al., MRM 2001. "
            "Not a reproduction of Maier et al., MRM 2021, whose challenge used "
            "radial in-vivo brain and heart data."
        ),
        "not_done": [
            "radial or spiral trajectories",
            "gridding and density compensation",
            "Tikhonov regularization",
            "sensitivity estimation (Walsh, ESPIRiT, JSENSE)",
            "the 1999 per-voxel Cartesian SENSE unfold",
            "MRzero isochromat imaging",
            "BrainWeb",
            "in-vivo or scanner data",
            "the Maier et al. 2021 challenge datasets and error tables",
        ],
        "phantom": "build_brain_phantom circular WM/GM/CSF disk, not a brain, not BrainWeb",
        "protocol": {
            "matrix": int(protocol["matrix"]),
            "fov_m": float(protocol["fov_m"]),
            "requested_tr_s": float(protocol["tr_s"]),
            "played_tr_s": float(result["tr_s"]),
            "te_s": float(result["te_s"]),
            "flip_deg": float(protocol["flip_deg"]),
            "acceleration": int(protocol["acceleration"]),
            "n_coils": int(protocol["n_coils"]),
            "n_phase_encodes": int(protocol["n_phase_encodes"]),
            "kspace_snr": float(protocol["kspace_snr"]),
            "seed": int(protocol["seed"]),
            "ky_indices": [int(k) for k in np.asarray(result["ky_indices"]).tolist()],
        },
        "trajectory": {
            "kx_err_per_m": float(result["kx_err_per_m"]),
            "ky_err_per_m": float(result["ky_err_per_m"]),
            "grid": "fftshift(fftfreq(n)) * n / fov",
        },
        "noise": {
            "distribution": "circular complex Gaussian, independent across coils and samples",
            "kspace_snr_definition": (
                "rms(|fully sampled multi-coil k-space|) / sigma, with sigma**2 = E[|noise|**2]"
            ),
            "sigma": float(result["sigma"]),
        },
        "cg": {
            "iterations": int(result["cg"]["iterations"]),
            "relative_residual": float(result["cg"]["relative_residual"]),
            "hit_tolerance": bool(result["cg"]["hit_tolerance"]),
            "max_iter": int(result["cg_settings"]["max_iter"]),
            "tol": float(result["cg_settings"]["tol"]),
            "preconditioner": None,
            "tikhonov": 0.0,
        },
        "nrmse_magnitude_inside_disk": nrmse,
        "nrmse_reference": "noiseless Ernst-weighted object magnitude, inside the disk mask",
        "magnitude_sha256": {
            "object": magnitude_sha256(result["image"]),
            "fully_sampled_roemer": magnitude_sha256(result["fully_sampled_roemer"]),
            "zero_filled_roemer": magnitude_sha256(result["zero_filled_roemer"]),
            "cg_sense": magnitude_sha256(result["cg_sense"]),
        },
    }
