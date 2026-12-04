"""Unofficial teaching reconstruction of one public RRSG radial brain file.

The file is ``rawdata_brain_radial_96proj_12ch.h5`` from Zenodo record
3975887 (DOI 10.5281/zenodo.3975887, CC-BY-4.0), released with Maier et al.,
MRM 2021 (DOI 10.1002/mrm.28569). It is an in-vivo acquisition. It has no
ground-truth image. This module does not report NRMSE and does not invent a
reference.

The BrainWeb digital phantom stays the official demo object. Nothing here is
official qMRI nmae, a clinical diagnostic tool, in-vivo validation of the
quantitative maps, or a patient-specific digital twin. It is not a
reproduction of Pruessmann et al., MRM 2001, of Maier et al., MRM 2021, or
of the ISMRM RRSG challenge.

Coil maps are estimated from a central disk of the acquired samples. They
are not the synthetic BrainWeb maps, and they are not the ``Coils`` dataset
stored in the file on a 680×680 grid.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy import ndimage

from auto_qmri.recon.cgsense import CG_MAX_ITER, CG_TOL, roemer
from auto_qmri.recon.radial import (
    FINUFFT_VERSION,
    NUFFT_EPS,
    RadialEncoder,
    cg_normal,
    gridding_roemer,
)

FREEZE_SHA256 = "1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9"

FILE_NAME = "rawdata_brain_radial_96proj_12ch.h5"
FILE_MD5 = "6d52f9fd01c0441f3e680811a6839824"
FILE_BYTES = 53762112
FILE_URL = (
    "https://zenodo.org/records/3975887/files/rawdata_brain_radial_96proj_12ch.h5"
)
DATASET_DOI = "10.5281/zenodo.3975887"
DATASET_URL = "https://zenodo.org/records/3975887"
DATASET_LICENSE = "CC-BY-4.0"
PAPER_DOI = "10.1002/mrm.28569"
LAYOUT_URL = "https://ismrm.github.io/rrsg/challenge_one/"

# Stored coordinates span ±150 cycles/FOV. An even matrix of 300 has Nyquist
# at 150. The file does not store a millimetre FOV.
MATRIX = 300
KMAX_PER_FOV = 150.0
N_READ = 512
N_SPOKES = 96
N_COILS = 12
# 512 samples, 511 gaps, from -150 to +150.
DELTA_K_PER_FOV = 300.0 / 511.0
DELTA_THETA = float(np.pi / N_SPOKES)

# Central disk used only to estimate coil shapes. A radius of 16 cycles/FOV
# left enclosed holes in the sum-of-squares support at the threshold below.
# Radius 8 did not. That check is not an error against a reference image.
COIL_K_CUT_PER_FOV = 8.0
SOS_PERCENTILE = 99.0
SOS_FRACTION = 0.15

# Fresh-run bands. The recorded digits are one run. They are not a
# cross-runner identity. Unregularized CG has not hit 1e-8, and finufft's
# reduction order can move the later iterates. Gridding is a single adjoint
# and stayed much tighter on the one-thread check below.
RESIDUAL_ABSOLUTE_TOL = 5e-4
HISTORY_ABSOLUTE_TOL = 5e-4
GRIDDING_PERCENTILE_RELATIVE_TOL = 1e-6
CG_PERCENTILE_RELATIVE_TOL = 5e-2

DATASET_CREATORS = (
    "Maier, Oliver",
    "Baete, Steven H.",
    "Fyrdahl, Alexander",
    "Hammernik, Kerstin",
    "Harrevelt, Seb",
    "Kasper, Lars",
    "Karakuzu, Agah",
    "Loecher, Michael",
    "Patzig, Franz",
    "Tian, Ye",
    "Wang, Ke",
    "Gallichan, Daniel",
    "Uecker, Martin",
    "Knoll, Florian",
)

MISMATCHES = (
    "This record is an unofficial second test object. It is not an official qMRI figure and not official nmae.",
    "This file has no ground-truth image. No NRMSE is reported. Nothing here is phantom-style accuracy.",
    "This is not a reproduction of Pruessmann et al., MRM 2001.",
    "This is not a reproduction of Maier et al., MRM 2021.",
    "This is not a reproduction of the ISMRM RRSG challenge and not a challenge submission.",
    "This is not in-vivo or scanner validation of the official quantitative maps.",
    "This is not a clinical diagnostic tool and not a patient-specific digital twin.",
    "The BrainWeb digital phantom remains the official demo object. This file does not replace it.",
    "Sensitivities are estimated from acquired samples inside a disk of radius 8 cycles/FOV. They are not the known synthetic BrainWeb coil maps.",
    "The HDF5 dataset Coils is shape (12, 680, 680). It is not used as the encoding map. The mask dataset on that same 680 grid is not used.",
    "The HDF5 dataset InScale is shape (1, 300, 300). It is not a reference reconstruction and not ground truth.",
    "h5py reads rawdata as (1, 512, 96, 12) and trajectory as (3, 512, 96). That matches the BART layout named on the RRSG challenge page. This reader does not reverse axes.",
    "Trajectory coordinates are the stored kx and ky in units of 1/FOV. kz is zero. The matrix is 300 because the stored coordinates span ±150. The file does not store a millimetre FOV.",
    "Samples at exactly ±150 sit on N/2 for this even matrix. The positive DFT bin of length 300 stops at 149. Those samples are not dropped or folded.",
    "Density compensation is a polar-cell ramp |ρ| Δk Δθ with Δk = 300/511 and Δθ = π/96, divided by one Cartesian cell of area 1. It is used for gridding and for the coil estimate only. It is not in the CG normal equation. It is not Maier et al.'s DCF.",
    "No sample lies at the origin, so the origin-disk weight used on the BrainWeb radial spokes is not used here.",
    "The CG normal equation has no Tikhonov term.",
    "The recorded image is iteration 80 because the relative residual did not fall below 1e-8. That iteration was not chosen by an image error. There is no reference image to score.",
    "The NUFFT is finufft. It is not the challenge repository's gridding kernel.",
    "No rotation or flip was applied to match a published figure.",
)

STOPPING_RULE = (
    "Stop when ||E^H y - E^H E x|| / ||E^H y|| falls below 1e-8, or at 80 iterations, "
    "whichever comes first. The normal equation has no Tikhonov term and no density weights. "
    "On this file the tolerance is not reached, so the recorded image is iteration 80. "
    "The residual need not be monotone: the NUFFT is not an exact symmetric positive-definite matrix. "
    "The iteration with the smallest relative residual is reported and is not the recorded image. "
    "That index uses only the normal residual. It is not an image error, and there is no reference image. "
    "Choosing this stopping rule is not a reproduction of Maier et al., MRM 2021."
)

CROSS_RUNNER_NOTE = (
    "The unrounded residual and magnitude percentiles are the recorded run. "
    "They are not a cross-runner identity. Iteration 80 has not hit the 1e-8 residual tolerance. "
    "A fresh run may differ from the recorded relative residual, from each residual-history entry, "
    "and from the recorded minimum residual by at most 5e-4 in absolute value. "
    "A fresh gridding magnitude percentile inside the estimated support may differ by at most 1e-6 relative. "
    "A fresh CG magnitude percentile inside the support (50, 99, and the maximum) may differ by at most 5e-2 relative. "
    "The recorded digits are not replaced by a fresh run. "
    "A fresh run is not required to place its residual minimum at the recorded iteration 75. "
    "On the recording host, finufft nthreads 1 produced an iteration-80 relative residual of "
    "6.387302447304308e-05, an absolute gap of 8.627690060581159e-05 from the recorded "
    "0.00015014992507885467, and placed the residual minimum at iteration 80. "
    "The recorded CG maximum inside the support is 0.0003624088314750092. "
    "That one-thread plan produced 0.0003669428867311283, a relative gap of 0.012510885117411167. "
    "Gridding percentiles on that plan stayed within 1e-10 relative. "
    "Those checks are not a second record."
)

FIGURE_SUPTITLE = (
    "Unofficial second test object. Public RRSG radial brain file "
    "(Zenodo 10.5281/zenodo.3975887, CC-BY-4.0). No ground truth. No NRMSE.\n"
    "Not a clinical diagnostic tool. Not in-vivo or scanner validation of the quantitative maps. "
    "Not a patient-specific digital twin.\n"
    "Not a reproduction of Pruessmann et al., MRM 2001, of Maier et al., MRM 2021, or of the RRSG challenge.\n"
    "Coils are estimated from the file. They are not the synthetic BrainWeb maps and not the stored 680×680 Coils dataset."
)


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def polar_cell_weights(
    kx: np.ndarray,
    ky: np.ndarray,
    *,
    delta_k: float = DELTA_K_PER_FOV,
    delta_theta: float = DELTA_THETA,
) -> np.ndarray:
    """``|ρ| Δk Δθ`` divided by one Cartesian cell of area 1, in cycles/FOV.

    ``ρ`` is the radius of each stored sample. A sample at the origin would
    get weight 0 from this expression. The brain file has no such sample, so
    the origin-disk weight from the BrainWeb radial path is not applied.
    The weights are not fit to an image. This is not Maier et al.'s DCF.
    """
    rho = np.hypot(np.asarray(kx, dtype=np.float64), np.asarray(ky, dtype=np.float64))
    weights = rho * float(delta_k) * float(delta_theta)
    return np.ascontiguousarray(weights, dtype=np.float64)


def pack_samples(
    rawdata: np.ndarray,
    trajectory: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return coil samples and spoke-major ``kx``, ``ky``.

    ``rawdata`` is ``(1, readout, spokes, coils)``. ``trajectory`` is
    ``(3, readout, spokes)`` in order kx, ky, kz. kz is not returned.
    Sample order is spoke-major, then readout, which matches a C-order
    ravel of the returned coordinate arrays.
    """
    raw = np.asarray(rawdata)
    traj = np.asarray(trajectory)
    if raw.ndim != 4 or raw.shape[0] != 1:
        raise ValueError(f"rawdata must have shape (1, readout, spokes, coils), got {raw.shape}")
    if traj.ndim != 3 or traj.shape[0] != 3:
        raise ValueError(f"trajectory must have shape (3, readout, spokes), got {traj.shape}")
    if traj.shape[1:] != raw.shape[1:3]:
        raise ValueError(
            f"trajectory readout/spokes {traj.shape[1:]} do not match rawdata {raw.shape[1:3]}"
        )
    # (coil, spoke, readout)
    ordered = np.transpose(raw[0], (2, 1, 0))
    samples = np.ascontiguousarray(ordered.reshape(ordered.shape[0], -1), dtype=np.complex128)
    kx = np.ascontiguousarray(np.asarray(traj[0], dtype=np.float64).T)
    ky = np.ascontiguousarray(np.asarray(traj[1], dtype=np.float64).T)
    return samples, kx, ky


def require_brain_layout(raw_shape: tuple, trajectory_shape: tuple) -> None:
    raw_expected = (1, N_READ, N_SPOKES, N_COILS)
    traj_expected = (3, N_READ, N_SPOKES)
    if tuple(raw_shape) != raw_expected or tuple(trajectory_shape) != traj_expected:
        raise ValueError(
            "layout is not the RRSG brain file: "
            f"rawdata {tuple(raw_shape)} trajectory {tuple(trajectory_shape)}, "
            f"expected {raw_expected} and {traj_expected}"
        )


def enclosed_hole_pixels(support: np.ndarray) -> int:
    """Pixels of ``~support`` that do not touch the border of the array."""
    labels, count = ndimage.label(~np.asarray(support, dtype=bool))
    if count == 0:
        return 0
    border = np.unique(
        np.concatenate(
            [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
        )
    )
    touching = {int(value) for value in border}
    holes = 0
    for label in range(1, int(count) + 1):
        if label not in touching:
            holes += int(np.sum(labels == label))
    return holes


def _h5py():
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading the RRSG brain HDF5 requires h5py. Install h5py==3.14.0."
        ) from exc
    return h5py


def load_rrsg_brain(path: Path, *, check_md5: bool = True) -> Dict[str, object]:
    """Read the brain file. Does not read ``Coils``, ``mask``, or ``InScale`` into arrays."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is not present. Fetch it with python scripts/fetch_rrsg_brain.py. "
            f"URL {FILE_URL}. md5 {FILE_MD5}. This loader does not download the file."
        )
    if check_md5:
        digest = file_md5(path)
        size = path.stat().st_size
        if digest != FILE_MD5 or size != FILE_BYTES:
            raise ValueError(
                f"{path.name} md5 {digest} size {size} does not match "
                f"{FILE_MD5} and {FILE_BYTES} bytes"
            )
    h5py = _h5py()
    with h5py.File(path, "r") as handle:
        raw = handle["rawdata"]
        traj = handle["trajectory"]
        require_brain_layout(tuple(raw.shape), tuple(traj.shape))
        if not np.issubdtype(raw.dtype, np.complexfloating):
            raise ValueError(f"rawdata dtype {raw.dtype} is not complex")
        raw_array = np.asarray(raw[()], dtype=np.complex128)
        traj_array = np.asarray(traj[()], dtype=np.float64)
        unused = {}
        for name in ("Coils", "mask", "InScale"):
            dataset = handle[name]
            unused[name] = {"shape": [int(v) for v in dataset.shape], "dtype": str(dataset.dtype)}
    samples, kx, ky = pack_samples(raw_array, traj_array)
    kz = traj_array[2]
    if float(np.max(np.abs(kz))) != 0.0:
        raise ValueError("trajectory kz is not identically zero")
    expected_unused = {
        "Coils": [12, 680, 680],
        "mask": [680, 680],
        "InScale": [1, 300, 300],
    }
    for name, shape in expected_unused.items():
        if unused[name]["shape"] != shape:
            raise ValueError(f"{name} shape {unused[name]['shape']} is not {shape}")
    return {
        "path": str(path),
        "samples": samples,
        "kx": kx,
        "ky": ky,
        "unused_datasets": unused,
    }


def trajectory_summary(kx: np.ndarray, ky: np.ndarray) -> Dict[str, float]:
    """Check the stored spokes against the 300/511 step and ``π/96`` angles."""
    kx = np.asarray(kx, dtype=np.float64)
    ky = np.asarray(ky, dtype=np.float64)
    dx = kx[:, -1] - kx[:, 0]
    dy = ky[:, -1] - ky[:, 0]
    norm = np.hypot(dx, dy)
    signed = (kx * (dx / norm)[:, None]) + (ky * (dy / norm)[:, None])
    steps = np.diff(signed, axis=1)
    step_error = float(np.max(np.abs(steps - DELTA_K_PER_FOV)))
    angles = np.mod(np.arctan2(dy, dx), np.pi)
    diffs = np.diff(np.sort(angles))
    angle_error = float(np.max(np.abs(diffs - DELTA_THETA)))
    rho = np.hypot(kx, ky)
    return {
        "k_abs_max": float(max(np.max(np.abs(kx)), np.max(np.abs(ky)))),
        "radius_min": float(np.min(rho)),
        "delta_k_step_abs_error": step_error,
        "angle_step_abs_error": angle_error,
        "signed_first": float(signed[0, 0]),
        "signed_last": float(signed[0, -1]),
    }


def estimate_sensitivities(
    samples: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    weights: np.ndarray,
    *,
    nthreads: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Low-resolution sum-of-squares coil estimate on the 300×300 grid.

    Only samples with ``|ρ| ≤ 8`` cycles/FOV are gridded, with the polar-cell
    weights. Each coil image is divided by the square root of the sum of
    squares where that root is at least 0.15 times its 99th percentile.
    Elsewhere the map is zero. This is not ESPIRiT, not NLINV, and not the
    challenge repository's coil estimator.
    """
    flat_kx = np.asarray(kx, dtype=np.float64).ravel()
    flat_ky = np.asarray(ky, dtype=np.float64).ravel()
    rho = np.hypot(flat_kx, flat_ky)
    selected = rho <= COIL_K_CUT_PER_FOV
    encoder = RadialEncoder(
        flat_kx[selected],
        flat_ky[selected],
        MATRIX,
        MATRIX,
        samples.shape[0],
        nthreads=nthreads,
    )
    coil_images = encoder.adjoint_coils(np.asarray(samples)[:, selected] * weights[selected])
    sos = np.sqrt(np.sum(np.abs(coil_images) ** 2, axis=0))
    percentile = float(np.percentile(sos, SOS_PERCENTILE))
    threshold = float(SOS_FRACTION * percentile)
    support = sos >= threshold
    holes = enclosed_hole_pixels(support)
    sensitivities = np.zeros_like(coil_images)
    sensitivities[:, support] = coil_images[:, support] / np.maximum(sos[support], 1e-12)
    info = {
        "source": (
            "estimated from acquired samples with radius at most 8 cycles/FOV, "
            "then sum-of-squares normalization"
        ),
        "known_synthetic_brainweb_maps": False,
        "hdf5_coils_dataset_used": False,
        "k_cut_per_fov": COIL_K_CUT_PER_FOV,
        "calibration_samples": int(np.sum(selected)),
        "sos_percentile": SOS_PERCENTILE,
        "sos_percentile_value": percentile,
        "threshold_fraction": SOS_FRACTION,
        "threshold": threshold,
        "support_pixels": int(np.sum(support)),
        "support_fraction": float(np.mean(support)),
        "enclosed_hole_pixels": int(holes),
        "sum_abs_squared_inside_mean": float(
            np.mean(np.sum(np.abs(sensitivities) ** 2, axis=0)[support])
        ),
    }
    return sensitivities, support, info


def _magnitude_stats(image: np.ndarray, support: np.ndarray) -> Dict[str, float]:
    magnitude = np.abs(np.asarray(image))[np.asarray(support)]
    return {
        "p50": float(np.percentile(magnitude, 50)),
        "p99": float(np.percentile(magnitude, 99)),
        "max": float(np.max(magnitude)),
    }


def run_rrsg_brain(
    path: Path,
    *,
    check_md5: bool = True,
    nthreads: int | None = None,
) -> Dict[str, object]:
    """Gridding baseline and unregularized radial CG on the brain file."""
    loaded = load_rrsg_brain(path, check_md5=check_md5)
    samples = np.asarray(loaded["samples"])
    kx = np.asarray(loaded["kx"])
    ky = np.asarray(loaded["ky"])
    summary = trajectory_summary(kx, ky)
    if abs(summary["k_abs_max"] - KMAX_PER_FOV) > 1e-3:
        raise ValueError(f"expected coordinates spanning ±{KMAX_PER_FOV}, got {summary['k_abs_max']}")
    if summary["radius_min"] <= 1e-3:
        raise ValueError("a sample lies at the origin; the weight formula does not cover that case")
    if summary["delta_k_step_abs_error"] > 1e-3 or summary["angle_step_abs_error"] > 1e-3:
        raise ValueError(f"trajectory does not match Δk=300/511 and Δθ=π/96: {summary}")
    weights = polar_cell_weights(kx.ravel(), ky.ravel())
    sensitivities, support, coil_info = estimate_sensitivities(
        samples, kx, ky, weights, nthreads=nthreads
    )
    encoder = RadialEncoder(
        kx.ravel(), ky.ravel(), MATRIX, MATRIX, samples.shape[0], nthreads=nthreads
    )
    gridding = gridding_roemer(samples, sensitivities, encoder, weights)
    gridding = np.where(support, gridding, 0.0)
    image, cg_info = cg_normal(
        samples,
        sensitivities,
        encoder,
        max_iter=CG_MAX_ITER,
        tol=CG_TOL,
        record_iteration=CG_MAX_ITER,
    )
    outside_max = float(np.max(np.abs(image[~support]))) if np.any(~support) else 0.0
    image = np.where(support, image, 0.0)
    predicted = encoder.encode(image, sensitivities)
    data_residual = float(np.linalg.norm(predicted - samples))
    constant = np.ones((MATRIX, MATRIX), dtype=np.complex128)
    constant_grid = gridding_roemer(encoder.encode(constant, sensitivities), sensitivities, encoder, weights)
    inside = constant_grid[support]
    history = [float(value) for value in cg_info["relative_residual_history"]]
    return {
        "loaded": loaded,
        "trajectory_summary": summary,
        "weights": weights,
        "sensitivities": sensitivities,
        "support": support,
        "coil_info": coil_info,
        "gridding": gridding,
        "reconstructed": image,
        "cg": cg_info,
        "residual_history": history,
        "residual_argmin_iteration": int(np.argmin(np.asarray(history, dtype=np.float64))),
        "data_residual": data_residual,
        "outside_support_max_abs_before_zero": outside_max,
        "constant_image_mean_real": float(np.mean(inside.real)),
        "constant_image_mean_imag": float(np.mean(inside.imag)),
        "gridding_stats": _magnitude_stats(gridding, support),
        "cg_stats": _magnitude_stats(image, support),
        "kx": kx,
        "ky": ky,
    }


def rrsg_brain_document(result: Dict[str, object]) -> Dict[str, object]:
    """JSON record. Magnitude percentiles are scale checks, not accuracy."""
    cg = result["cg"]
    summary = result["trajectory_summary"]
    coil = result["coil_info"]
    history = result["residual_history"]
    argmin = int(result["residual_argmin_iteration"])
    return {
        "claim": (
            "Unofficial teaching reconstruction of the public RRSG radial brain file. "
            "No ground truth. No NRMSE. Not official qMRI. Not a reproduction of "
            "Pruessmann et al., MRM 2001, of Maier et al., MRM 2021, or of the RRSG challenge."
        ),
        "ground_truth": False,
        "nrmse": None,
        "nrmse_reason": (
            "This in-vivo file has no ground-truth image. No phantom-style NRMSE is computed, "
            "and no reference reconstruction is treated as truth."
        ),
        "official_qmri_nmae": False,
        "replaces_brainweb_phantom": False,
        "freeze": {
            "document": "docs/partial-volume-freeze.md",
            "sha256": FREEZE_SHA256,
        },
        "attribution": {
            "dataset_doi": DATASET_DOI,
            "dataset_url": DATASET_URL,
            "license": DATASET_LICENSE,
            "paper": "Maier et al., Magnetic Resonance in Medicine, 2021, 85(4):1821–1839",
            "paper_doi": PAPER_DOI,
            "file_name": FILE_NAME,
            "file_url": FILE_URL,
            "md5": FILE_MD5,
            "bytes": FILE_BYTES,
            "creators": list(DATASET_CREATORS),
            "layout_page": LAYOUT_URL,
        },
        "mismatches": list(MISMATCHES),
        "stopping_rule": STOPPING_RULE,
        "cross_runner": CROSS_RUNNER_NOTE,
        "protocol": {
            "matrix": [MATRIX, MATRIX],
            "kmax_per_fov": KMAX_PER_FOV,
            "coordinate_unit": "1/FOV",
            "millimetre_fov_stored": False,
            "seed_used": False,
            "noise_added": False,
            "tikhonov": 0.0,
            "display_rotation_or_flip": False,
        },
        "trajectory": {
            "n_read": N_READ,
            "n_spokes": N_SPOKES,
            "n_coils": N_COILS,
            "samples_per_coil": N_READ * N_SPOKES,
            "h5_rawdata_shape": [1, N_READ, N_SPOKES, N_COILS],
            "h5_trajectory_shape": [3, N_READ, N_SPOKES],
            "delta_k_per_fov": DELTA_K_PER_FOV,
            "delta_theta_rad": DELTA_THETA,
            "k_abs_max": summary["k_abs_max"],
            "radius_min": summary["radius_min"],
            "delta_k_step_abs_error": summary["delta_k_step_abs_error"],
            "angle_step_abs_error": summary["angle_step_abs_error"],
        },
        "unused_datasets": result["loaded"]["unused_datasets"],
        "sensitivities": coil,
        "density_compensation": {
            "formula": "|rho| * (300/511) * (pi/96) / 1",
            "used_in_gridding": True,
            "used_in_coil_estimate": True,
            "used_in_cg": False,
            "maier_dcf": False,
            "origin_disk_weight": False,
            "divided_by_constant_image_mean": False,
            "constant_image_mean": {
                "real": result["constant_image_mean_real"],
                "imag": result["constant_image_mean_imag"],
            },
        },
        "nufft": {
            "library": "finufft",
            "version": FINUFFT_VERSION,
            "eps": NUFFT_EPS,
            "forward": "type 2, isign -1, divided by sqrt(300*300)",
            "adjoint": "type 1, isign +1, divided by sqrt(300*300)",
            "coordinate_scale": "2π * (cycles/FOV) / 300",
        },
        "cg": {
            "max_iter": int(cg["max_iter"]),
            "tol": float(cg["tol"]),
            "iterations_run": int(cg["iterations_run"]),
            "recorded_iteration": int(cg["recorded_iteration"]),
            "hit_tolerance": bool(cg["hit_tolerance"]),
            "relative_residual": float(cg["recorded_relative_residual"]),
            "final_relative_residual": float(cg["final_relative_residual"]),
            "residual_argmin_iteration": argmin,
            "residual_at_argmin": float(history[argmin]),
            "residual_argmin_is_recorded_image": False,
            "density_weights_in_normal_equation": False,
            "tikhonov": 0.0,
            "data_residual_recorded": float(result["data_residual"]),
            "outside_support_max_abs_before_zero": float(
                result["outside_support_max_abs_before_zero"]
            ),
            "relative_residual_history": history,
        },
        "magnitude_inside_support": {
            "role": "scale check only, not accuracy and not NRMSE",
            "gridding": result["gridding_stats"],
            "cg_recorded": result["cg_stats"],
        },
        "figure": {
            "suptitle": FIGURE_SUPTITLE,
            "display": (
                "Nearest-neighbor pixels. The upper window is the 99.5 percentile of magnitude "
                "inside the estimated support. That window is a display scale, not a quantitative unit "
                "and not a quantitative map."
            ),
        },
    }


def write_rrsg_brain_figure(out_path: Path, result: Dict[str, object], document: Dict[str, object]) -> None:
    """Four panels plus the residual curve. No error map, because there is no reference."""
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    support = np.asarray(result["support"])
    kx = np.asarray(result["kx"])
    ky = np.asarray(result["ky"])
    cg = document["cg"]

    def _window(image: np.ndarray) -> float:
        values = np.abs(image)[support]
        return float(np.percentile(values, 99.5))

    fig = plt.figure(figsize=(13.2, 8.6))
    grid = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.28)

    ax_t = fig.add_subplot(grid[0, 0])
    for spoke in range(kx.shape[0]):
        ax_t.plot(kx[spoke], ky[spoke], color="#4C72B0", lw=0.45, alpha=0.55)
    box = KMAX_PER_FOV
    ax_t.plot(
        [-box, box, box, -box, -box],
        [-box, -box, box, box, -box],
        color="#333333",
        ls="--",
        lw=1.0,
    )
    ax_t.set_aspect("equal")
    ax_t.set_xlabel("kx (1/FOV)")
    ax_t.set_ylabel("ky (1/FOV)")
    ax_t.set_title("Stored spokes. Dashed box is ±150.", fontsize=9)

    ax_s = fig.add_subplot(grid[0, 1])
    coil0 = np.abs(result["sensitivities"][0])
    ax_s.imshow(coil0, cmap="gray", vmin=0.0, vmax=float(np.percentile(coil0, 99.5)), interpolation="nearest")
    ax_s.set_title("Estimated coil 0 magnitude", fontsize=9)
    ax_s.set_xticks([])
    ax_s.set_yticks([])

    ax_note = fig.add_subplot(grid[0, 2])
    ax_note.axis("off")
    note = (
        f"300×300 from ±150 cycles/FOV\n"
        f"{N_SPOKES} spokes × {N_READ} samples\n"
        f"12 coils, file md5\n"
        f"{FILE_MD5[:16]}…\n"
        f"coil disk radius {COIL_K_CUT_PER_FOV:.0f}\n"
        f"support fraction {document['sensitivities']['support_fraction']:.3f}\n"
        f"enclosed holes {document['sensitivities']['enclosed_hole_pixels']}\n"
        f"CG iteration {cg['recorded_iteration']}\n"
        f"hit tolerance: {cg['hit_tolerance']}\n"
        f"residual {cg['relative_residual']:.3e}\n"
        f"smallest residual at {cg['residual_argmin_iteration']}\n"
        "(that index is not the image)\n"
        "DCF only on gridding and coils.\n"
        "No Tikhonov term. No NRMSE.\n"
        "Not ground truth.\n"
        "Not official qMRI nmae."
    )
    ax_note.text(0.0, 0.5, note, ha="left", va="center", fontsize=8, family="monospace")

    panels = (
        (result["gridding"], "Gridding + polar-cell ramp"),
        (result["reconstructed"], f"Radial CG, iteration {cg['recorded_iteration']}"),
    )
    for axis, (image, title) in zip(
        (fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])),
        panels,
    ):
        axis.imshow(
            np.abs(image),
            cmap="gray",
            vmin=0.0,
            vmax=_window(image),
            interpolation="nearest",
        )
        axis.set_title(title + "\nno ground truth", fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])

    ax_r = fig.add_subplot(grid[1, 2])
    history = np.asarray(cg["relative_residual_history"], dtype=np.float64)
    ax_r.semilogy(np.arange(history.size), history, color="#C44E52", lw=1.4)
    ax_r.axvline(cg["recorded_iteration"], color="#333333", ls="--", lw=0.8)
    ax_r.set_xlabel("iteration (0 is the zero image)")
    ax_r.set_ylabel("relative normal residual")
    ax_r.set_title("Residual, not an image error", fontsize=9)
    ax_r.grid(True, which="both", ls=":", lw=0.4)

    fig.suptitle(FIGURE_SUPTITLE, fontsize=8)
    fig.subplots_adjust(top=0.78)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
