"""Cartesian CG-SENSE on the official BrainWeb hero slice.

The object is subject 04, mid-axial z=182, loaded from the same npz the qMRI
hero uses. The stored slice is 217×181 after in-plane subsample 2. Both
lengths are odd, and the Cartesian FFT path needs even lengths, so the
trailing empty row and column are dropped. That is a copy, not an
interpolation, and there is no further downsample. Metrics are on that
processed grid.

This is a digital phantom. It is not in-vivo and it is not a patient. It is
not an MRzero isochromat simulation. It is not a reproduction of Pruessmann
et al., MRM 2001, or of Maier et al., MRM 2021.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from auto_qmri.brainweb_phantom import build_digital_brain_phantom
from auto_qmri.phantom import BrainPhantom
from auto_qmri.recon.cgsense import (
    CG_MAX_ITER,
    CG_TOL,
    DEMO_ACCELERATION,
    DEMO_FLIP_DEG,
    DEMO_KSPACE_SNR,
    DEMO_N_COILS,
    DEMO_SEED,
    DEMO_TR_S,
    add_complex_noise,
    cg_sense,
    encode,
    ernst_weighted_image,
    magnitude_sha256,
    nrmse_magnitude,
    phase_encode_mask,
    sequence_matches_grid,
    synthetic_coil_maps,
    zero_filled_roemer,
)

# data/brainweb/README.md: the MRzero subject-04 volume is 0.5 mm. The npz
# stores voxel counts, not spacing, so this constant is that documented spacing.
NATIVE_VOXEL_MM = 0.5
HERO_NPZ_NAME = "brainweb_subj04_slice182_sub2.npz"


def hero_npz_path() -> Path:
    """Official hero slice. Ignores AUTO_QMRI_BRAIN_NPZ so the demo stays fixed."""
    return Path(__file__).resolve().parents[2] / "data" / "brainweb" / HERO_NPZ_NAME


def _edge_is_empty(phantom: BrainPhantom, *, row: bool) -> bool:
    if row:
        mask = phantom.mask[-1]
        pd = phantom.PD[-1]
        labels = phantom.labels[-1]
    else:
        mask = phantom.mask[:, -1]
        pd = phantom.PD[:, -1]
        labels = phantom.labels[:, -1]
    return not np.any(mask > 0) and not np.any(pd != 0) and not np.any(labels != 0)


def processed_brainweb_phantom() -> tuple[BrainPhantom, dict]:
    """Load the hero slice and crop one empty trailing row and column if needed.

    ``build_digital_brain_phantom`` already flips the slice anterior-up, which
    is the qMRI hero orientation. This function does not resample that array.
    """
    loaded = build_digital_brain_phantom(hero_npz_path())
    meta = loaded.brainweb_meta
    if "subject 04" not in str(meta.source) or int(meta.slice_idx) != 182:
        raise RuntimeError(
            f"expected BrainWeb subject 04, z=182, got slice {meta.slice_idx} ({meta.source})"
        )
    if str(meta.plane) != "axial" or str(meta.axis) != "z":
        raise RuntimeError(f"expected an axial z slice, got plane={meta.plane} axis={meta.axis}")
    subsample = int(meta.subsample)
    if subsample < 1:
        raise RuntimeError(f"in-plane subsample must be >= 1, got {subsample}")
    stored_ny, stored_nx = int(loaded.ny), int(loaded.nx)
    drop_y = stored_ny % 2
    drop_x = stored_nx % 2
    if drop_y and not _edge_is_empty(loaded, row=True):
        raise RuntimeError("refusing to crop a trailing row that contains tissue or PD")
    if drop_x and not _edge_is_empty(loaded, row=False):
        raise RuntimeError("refusing to crop a trailing column that contains tissue or PD")
    ny = stored_ny - drop_y
    nx = stored_nx - drop_x
    sl = (slice(0, ny), slice(0, nx))

    def _cut(array: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(array[sl])

    cropped = BrainPhantom(
        ny=ny,
        nx=nx,
        mask=_cut(loaded.mask),
        labels=_cut(loaded.labels),
        T1=_cut(loaded.T1),
        T2=_cut(loaded.T2),
        PD=_cut(loaded.PD),
        F=_cut(loaded.F),
        kr=_cut(loaded.kr),
        R1r=_cut(loaded.R1r),
        MTV=_cut(loaded.MTV),
    )
    voxel_mm = float(NATIVE_VOXEL_MM) * float(subsample)
    native = [int(round(float(v))) for v in meta.original_size]
    processing = {
        "source_file": f"data/brainweb/{HERO_NPZ_NAME}",
        "source": str(meta.source),
        "subject": 4,
        "slice_idx": int(meta.slice_idx),
        "plane": str(meta.plane),
        "axis": str(meta.axis),
        "orientation": "anterior-up, same loader as the qMRI hero",
        "native_shape_xyz": native,
        "native_voxel_mm": NATIVE_VOXEL_MM,
        "native_voxel_mm_note": (
            "0.5 mm is the spacing documented in data/brainweb/README.md. "
            "The npz does not store a voxel-size field."
        ),
        "inplane_subsample": subsample,
        "stored_shape_anterior_up": [stored_ny, stored_nx],
        "recon_shape": [ny, nx],
        "rows_dropped": int(drop_y),
        "cols_dropped": int(drop_x),
        "crop": (
            "Dropped the trailing row and the trailing column of the anterior-up "
            f"stored slice ({stored_ny}×{stored_nx}). Both were empty background, "
            "so both Cartesian FFT lengths are even. "
            f"Kept voxels are stored rows 0 through {ny - 1} and columns 0 through {nx - 1}, "
            "copied with no interpolation."
        ),
        "further_downsample_factor": 1,
        "interpolation": "none",
        "voxel_mm": voxel_mm,
        "fov_y_m": ny * voxel_mm * 1e-3,
        "fov_x_m": nx * voxel_mm * 1e-3,
        "metrics_grid": (
            f"Magnitude NRMSE is inside the brain mask on this processed {ny}×{nx} grid. "
            "It is not a score on the native 0.5 mm volume and not a score on the "
            f"odd-sized {stored_ny}×{stored_nx} stored slice. "
            "The qMRI hero figures stay on that stored slice."
        ),
    }
    return cropped, processing


def run_brainweb_cartesian_cgsense(
    *,
    tr: float = DEMO_TR_S,
    flip_deg: float = DEMO_FLIP_DEG,
    acceleration: int = DEMO_ACCELERATION,
    n_coils: int = DEMO_N_COILS,
    kspace_snr: float = DEMO_KSPACE_SNR,
    seed: int = DEMO_SEED,
) -> dict:
    """Same Cartesian CG-SENSE path as the disk, on the processed hero slice.

    Waveform, encoding, noise, Roemer baseline, and unregularized CG all match
    that path. The field of view is the processed slice, not the disk's 192 mm.
    """
    phantom, processing = processed_brainweb_phantom()
    ny, nx = int(phantom.ny), int(phantom.nx)
    fov_y = float(processing["fov_y_m"])
    fov_x = float(processing["fov_x_m"])
    mask, ky_indices = phase_encode_mask(ny, acceleration, nx)
    grid = sequence_matches_grid(
        nx, fov_x, ky_indices, tr, flip_deg, ny=ny, fov_y=fov_y
    )
    # Gradient raster rounding leaves a few millionths of a bin. A tenth of a
    # bin would mean the waveform is not the FFT grid this recon uses.
    bin_x = 1.0 / fov_x
    bin_y = 1.0 / fov_y
    if float(grid["kx_err_per_m"]) > 1e-3 * bin_x or float(grid["ky_err_per_m"]) > 1e-3 * bin_y:
        raise RuntimeError(
            "ADC samples are off the FFT grid: "
            f"kx {grid['kx_err_per_m']}, ky {grid['ky_err_per_m']}"
        )
    image = ernst_weighted_image(phantom, flip_deg, tr, float(grid["te_s"]))
    sensitivities = synthetic_coil_maps(ny, n_coils, nx=nx)
    full_mask = np.ones((ny, nx), dtype=bool)
    clean = encode(image, sensitivities, full_mask)
    rng = np.random.default_rng(seed)
    noisy, sigma = add_complex_noise(clean, kspace_snr, rng)
    undersampled = np.where(mask[None, :, :], noisy, 0.0)
    full = zero_filled_roemer(noisy, sensitivities, full_mask)
    zero_filled = zero_filled_roemer(undersampled, sensitivities, mask)
    reconstructed, cg_info = cg_sense(
        undersampled, sensitivities, mask, max_iter=CG_MAX_ITER, tol=CG_TOL
    )
    brain_mask = phantom.mask
    nrmse = {
        "fully_sampled_roemer": nrmse_magnitude(full, image, brain_mask),
        "zero_filled_roemer": nrmse_magnitude(zero_filled, image, brain_mask),
        "cg_sense": nrmse_magnitude(reconstructed, image, brain_mask),
    }
    return {
        "processing": processing,
        "phantom_mask": brain_mask,
        "labels": phantom.labels,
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
            "matrix_ny": ny,
            "matrix_nx": nx,
            "fov_y_m": fov_y,
            "fov_x_m": fov_x,
            "tr_s": tr,
            "flip_deg": flip_deg,
            "acceleration": acceleration,
            "n_coils": n_coils,
            "kspace_snr": kspace_snr,
            "seed": seed,
            "n_phase_encodes": int(ky_indices.size),
        },
    }


def brainweb_figure_text(result: dict) -> dict:
    """Words drawn on the joint figure. Layout sizes are not part of this dict."""
    proc = result["processing"]
    protocol = result["protocol"]
    cg = result["cg"]
    ky = np.asarray(result["ky_indices"])
    picks = [0, len(ky) // 2, len(ky) // 4, len(ky) - 1]
    shown = [int(ky[i]) for i in picks]
    stored = proc["stored_shape_anterior_up"]
    recon = proc["recon_shape"]
    native = proc["native_shape_xyz"]
    te_ms = float(result["te_s"]) * 1e3
    tr_ms = float(result["tr_s"]) * 1e3
    shown_txt = ", ".join(str(k) for k in shown)
    return {
        "waveform_title": (
            f"Cartesian spoiled GRE, ky rows {shown_txt} (pypulseq). "
            f"The run plays all {ky.size} sampled rows (every second ky row, including DC). "
            "Not a scanner run."
        ),
        "schematic_title": (
            "Known-sensitivity Cartesian CG-SENSE on the processed BrainWeb slice. "
            "Not an MRzero isochromat simulation. Not radial. Not in-vivo. Not a patient."
        ),
        "schematic_texts": [
            "pypulseq\nCartesian spoiled GRE\nR = 2 ky lines",
            "Ernst-weighted BrainWeb\nslice × synthetic coils\northonormal DFT",
            "Zero-filled inverse DFT\n+ Roemer combination\n(baseline)",
            "CG-SENSE\nEᴴE x = Eᴴ y\nno Tikhonov, no gridding",
        ],
        "object_title": "Object (Ernst-weighted BrainWeb)",
        "note": (
            "3) Results on the processed grid\n"
            f"{recon[0]}×{recon[1]} copied from\n"
            f"stored {stored[0]}×{stored[1]}\n"
            f"subject 04, axial z={proc['slice_idx']}\n"
            f"in-plane subsample {proc['inplane_subsample']}\n"
            f"native {native[0]}×{native[1]}×{native[2]}\n"
            f"dropped {proc['rows_dropped']} empty row\n"
            f"and {proc['cols_dropped']} empty column\n"
            f"further downsample factor {proc['further_downsample_factor']}\n"
            "no interpolation\n"
            f"voxel {proc['voxel_mm']:.1f} mm\n"
            "NRMSE inside the brain mask\n"
            "on this processed grid\n"
            f"{protocol['n_coils']} coils, R = {protocol['acceleration']}\n"
            f"flip {protocol['flip_deg']:.0f}°\n"
            f"played TR {tr_ms:.2f} ms\n"
            f"echo {te_ms:.2f} ms\n"
            f"k-space SNR {protocol['kspace_snr']:.0f}\n"
            f"seed {protocol['seed']}\n"
            f"CG iterations {cg['iterations']}\n"
            f"residual {cg['relative_residual']:.1e}\n"
            "Not in-vivo. Not a patient.\n"
            "Not an MRzero isochromat simulation.\n"
            "Error maps use separate scales."
        ),
        "suptitle": (
            "Educational digital-phantom demo. BrainWeb subject 04, mid-axial z=182. "
            "Not in-vivo. Not a patient.\n"
            "Not a clinical diagnostic tool, and not in-vivo or scanner validation. "
            "Not an MRzero isochromat simulation.\n"
            f"Stored hero slice is {stored[0]}×{stored[1]} after in-plane subsample "
            f"{proc['inplane_subsample']} (native voxel {proc['native_voxel_mm']} mm, "
            f"so this grid is {proc['voxel_mm']:.1f} mm). "
            f"Recon matrix is {recon[0]}×{recon[1]}: the trailing empty row and column "
            "were dropped so both FFT lengths are even. "
            f"Further downsample factor {proc['further_downsample_factor']}. No interpolation. "
            "NRMSE is on this processed grid, not on the native volume.\n"
            "Cartesian CG-SENSE with known synthetic sensitivities (Pruessmann et al., MRM 2001). "
            "Not a reproduction of that paper or of Maier et al., MRM 2021."
        ),
    }


def brainweb_figure_captions(result: dict) -> dict:
    """Figure text plus layout. The layout is not written into the metrics JSON."""
    text = brainweb_figure_text(result)
    text.update(
        {
            "figsize": (14.8, 16.2),
            "note_fontsize": 7.0,
            "suptitle_fontsize": 8.5,
            "schematic_title_fontsize": 8,
            "height_ratios": (1.15, 0.7, 1.0, 1.7),
            "width_ratios": (1.35, 1.0, 1.0, 1.0),
            "top": 0.84,
        }
    )
    return text


def brainweb_metrics_document(result: dict) -> dict:
    """JSON-serializable record of one run on the processed grid.

    ``magnitude_sha256`` records the float64 magnitude bytes of this process.
    The object digest is stable. The reconstructed digests are not bit-identical
    across NumPy x86-64-v3 and x86-64-v4 kernels.
    """
    protocol = result["protocol"]
    processing = result["processing"]
    nrmse = {key: float(value) for key, value in result["nrmse"].items()}
    figure = brainweb_figure_text(result)
    return {
        "method": "cartesian_cg_sense",
        "scope": (
            "Educational digital-phantom demo on the official BrainWeb hero slice "
            "(subject 04, mid-axial z=182), after the even-length crop in processing. "
            "The slice is a digital phantom. It is not in-vivo and it is not a patient. "
            "Not a clinical diagnostic tool. Not scanner validation. "
            "Not an MRzero isochromat simulation."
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
            "NUFFT",
            "gridding and density compensation",
            "Tikhonov regularization",
            "sensitivity estimation (Walsh, ESPIRiT, JSENSE)",
            "the 1999 per-voxel Cartesian SENSE unfold",
            "MRzero isochromat imaging",
            "in-vivo or scanner data",
            "a patient-specific digital twin",
            "the Maier et al. 2021 challenge datasets and error tables",
            "editing the qMRI hero figures or the qMRI metrics.json",
        ],
        "phantom": (
            "BrainWeb subject 04, mid-axial z=182, build_digital_brain_phantom "
            "Ernst-weighted contrast. Not in-vivo. Not a patient. Not the circular disk."
        ),
        "processing": processing,
        "protocol": {
            "matrix_ny": int(protocol["matrix_ny"]),
            "matrix_nx": int(protocol["matrix_nx"]),
            "fov_y_m": float(protocol["fov_y_m"]),
            "fov_x_m": float(protocol["fov_x_m"]),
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
            "grid": "fftshift(fftfreq(n)) * n / fov on each axis",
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
        "nrmse_magnitude_inside_brain": nrmse,
        "nrmse_reference": processing["metrics_grid"],
        "magnitude_sha256": {
            "object": magnitude_sha256(result["image"]),
            "fully_sampled_roemer": magnitude_sha256(result["fully_sampled_roemer"]),
            "zero_filled_roemer": magnitude_sha256(result["zero_filled_roemer"]),
            "cg_sense": magnitude_sha256(result["cg_sense"]),
        },
        "figure_text": figure,
    }
