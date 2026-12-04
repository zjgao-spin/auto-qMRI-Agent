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

``run_brainweb_tikhonov_comparison`` keeps this acquisition and adds an
identity Tikhonov term on the same samples. That comparison is not a second
object and not a reproduction of Maier et al. either.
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
    sampled_data_residual,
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
        "undersampled_kspace": undersampled,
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


# Fixed grid for the BrainWeb identity-Tikhonov comparison. The chosen λ is
# the grid point with the lowest magnitude NRMSE. See
# ``brainweb_tikhonov_document``.
TIKHONOV_LAMBDA_GRID = (1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4, 8e-4, 9e-4, 1e-3)

TIKHONOV_STOPPING_RULE = (
    "Stop when the relative normal-equation residual "
    "||E^H y - (E^H E + λ I) x|| / ||E^H y|| falls below 1e-8, "
    "or at 80 iterations, whichever comes first. "
    "The unregularized path uses the same rule with λ = 0. "
    "This is the existing teaching tolerance on this Cartesian encoding. "
    "Choosing this stopping rule is not a reproduction of Maier et al., MRM 2021."
)

TIKHONOV_LAMBDA_RULE = (
    "Choose λ from the fixed grid 1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4, "
    "8e-4, 9e-4, 1e-3 by the smallest magnitude NRMSE inside the brain mask "
    "against the known Ernst-weighted object. If two grid points tie, keep "
    "the smaller λ. This uses the digital-phantom ground truth. Choosing λ "
    "this way is not a reproduction of Maier et al., MRM 2021, and it is not "
    "a rule for their no-ground-truth in-vivo challenge data."
)


def _cg_row(
    image: np.ndarray,
    info: dict,
    *,
    kspace: np.ndarray,
    sensitivities: np.ndarray,
    mask: np.ndarray,
    reference: np.ndarray,
    reference_mask: np.ndarray,
    lam: float,
) -> dict:
    row = {
        "tikhonov": float(lam),
        "iterations": int(info["iterations"]),
        "relative_residual": float(info["relative_residual"]),
        "hit_tolerance": bool(info["hit_tolerance"]),
        "nrmse_magnitude_inside_brain": nrmse_magnitude(image, reference, reference_mask),
        "data_residual": sampled_data_residual(image, kspace, sensitivities, mask),
    }
    if "relative_residual_history" in info:
        row["relative_residual_history"] = [float(v) for v in info["relative_residual_history"]]
    if "nrmse_magnitude_history" in info:
        row["nrmse_magnitude_history"] = [float(v) for v in info["nrmse_magnitude_history"]]
    return row


def run_brainweb_tikhonov_comparison(*, seed: int = DEMO_SEED) -> dict:
    """Compare λ = 0 and identity Tikhonov on one BrainWeb acquisition.

    The acquisition is ``run_brainweb_cartesian_cgsense``: winner-take-all
    Ernst image, R = 2, known synthetic sensitivities, orthonormal DFT,
    k-space SNR 30, and ``seed``. Tikhonov is solved on that same undersampled
    array. The circular disk is not this object.
    """
    base = run_brainweb_cartesian_cgsense(seed=seed)
    kspace = np.asarray(base["undersampled_kspace"])
    sensitivities = np.asarray(base["sensitivities"])
    mask = np.asarray(base["ky_mask"])
    reference = np.asarray(base["image"])
    reference_mask = np.asarray(base["phantom_mask"])
    unreg_image, unreg_info = cg_sense(
        kspace,
        sensitivities,
        mask,
        max_iter=CG_MAX_ITER,
        tol=CG_TOL,
        tikhonov=0.0,
        record_history=True,
        reference=reference,
        reference_mask=reference_mask,
    )
    if not np.array_equal(unreg_image, base["cg_sense"]):
        raise RuntimeError("λ = 0 replay does not match the unregularized BrainWeb path")
    sweep = []
    chosen_image = None
    chosen_info = None
    chosen_lambda = None
    sweep_best = float("inf")
    for lam in TIKHONOV_LAMBDA_GRID:
        image, info = cg_sense(
            kspace,
            sensitivities,
            mask,
            max_iter=CG_MAX_ITER,
            tol=CG_TOL,
            tikhonov=float(lam),
        )
        row = _cg_row(
            image,
            info,
            kspace=kspace,
            sensitivities=sensitivities,
            mask=mask,
            reference=reference,
            reference_mask=reference_mask,
            lam=float(lam),
        )
        sweep.append(row)
        if chosen_lambda is None or row["nrmse_magnitude_inside_brain"] < sweep_best:
            chosen_lambda = float(lam)
            chosen_image = image
            chosen_info = info
            sweep_best = row["nrmse_magnitude_inside_brain"]
    assert chosen_image is not None and chosen_info is not None and chosen_lambda is not None
    # Replay the chosen λ with histories. The updates match the sweep solve.
    replay, replay_info = cg_sense(
        kspace,
        sensitivities,
        mask,
        max_iter=CG_MAX_ITER,
        tol=CG_TOL,
        tikhonov=chosen_lambda,
        record_history=True,
        reference=reference,
        reference_mask=reference_mask,
    )
    if not np.array_equal(replay, chosen_image):
        raise RuntimeError("Tikhonov history replay does not match the selected solve")
    n_samples = int(sensitivities.shape[0] * np.count_nonzero(mask))
    n_pixels = int(reference.size)
    sigma = float(base["sigma"])
    expected = float(sigma * np.sqrt(n_samples - n_pixels))
    unreg_row = _cg_row(
        unreg_image,
        unreg_info,
        kspace=kspace,
        sensitivities=sensitivities,
        mask=mask,
        reference=reference,
        reference_mask=reference_mask,
        lam=0.0,
    )
    chosen_row = _cg_row(
        replay,
        replay_info,
        kspace=kspace,
        sensitivities=sensitivities,
        mask=mask,
        reference=reference,
        reference_mask=reference_mask,
        lam=chosen_lambda,
    )
    return {
        "base": base,
        "unregularized": unreg_row,
        "tikhonov": chosen_row,
        "lambda_grid": [float(v) for v in TIKHONOV_LAMBDA_GRID],
        "lambda_sweep": sweep,
        "noise_floor": {
            "sigma": sigma,
            "n_sampled_coil_samples": n_samples,
            "n_pixels": n_pixels,
            "expected_least_squares_data_residual": expected,
            "note": (
                "For white complex noise and a full-column-rank encoding, the "
                "expected least-squares data residual is σ √(N − n), with N the "
                "number of sampled coil samples and n the number of pixels. "
                "The unregularized residual is compared with that value below. "
                "The comparison explains why the NRMSE gap is small. It is not "
                "how λ was chosen."
            ),
        },
    }


def brainweb_tikhonov_document(comparison: dict) -> dict:
    """JSON record of the BrainWeb Tikhonov comparison.

    Recon NRMSE in this document is not official qMRI nmae. Official maps and
    scoring are not inputs to this function.
    """
    base = comparison["base"]
    processing = base["processing"]
    protocol = base["protocol"]
    unreg = comparison["unregularized"]
    tik = comparison["tikhonov"]
    freeze = "docs/partial-volume-freeze.md"
    return {
        "method": "cartesian_cg_sense_identity_tikhonov_comparison",
        "acceptance_object": (
            "BrainWeb subject 04, mid-axial z=182, processed 216×180 grid "
            "(stored slice 217×181; trailing empty row and column dropped). "
            "Same object as the unregularized BrainWeb CG-SENSE path."
        ),
        "scope": (
            "Educational digital-phantom comparison of unregularized Cartesian "
            "CG-SENSE and identity Tikhonov on one shared acquisition. "
            "Not a clinical diagnostic tool. Not scanner validation. "
            "Not an MRzero isochromat simulation."
        ),
        "freeze": {
            "note": freeze,
            "sha256": "1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9",
            "role": (
                "Later reconstruction increments cite this freeze first. "
                "Official quantitative maps, scoring rules, recovery gates, and "
                "official nmae stay on that note. This file does not change them."
            ),
        },
        "citation": {
            "tikhonov_normal_equation": (
                "Maier et al., MRM 2021, doi:10.1002/mrm.28569, Equation (3): "
                "(E^H E + λ I) x = E^H y. λ here is that diagonal weight."
            ),
            "doi": "10.1002/mrm.28569",
        },
        "mismatches": [
            "This comparison is still Cartesian, not radial.",
            "Sensitivities are known synthetic maps, not estimated.",
            "The object is a digital phantom with ground truth, not the no-ground-truth in-vivo challenge data in Maier et al., MRM 2021.",
            "Locked recon is still winner-take-all paint from build_digital_brain_phantom, not the official quantitative mixed-compartment non-exchange sum.",
            "No density-compensation weights are applied. Do not describe this Cartesian line mask as having reproduced Maier et al.'s DCF.",
            "This is not a reproduction of Pruessmann et al., MRM 2001.",
            "This is not a reproduction of Maier et al., MRM 2021.",
            "Choosing λ on the phantom NRMSE grid is not a reproduction of Maier et al., MRM 2021.",
            "Choosing the residual tolerance as the stopping rule is not a reproduction of Maier et al., MRM 2021.",
        ],
        "not_official_qmri_nmae": (
            "nrmse_magnitude_inside_brain is the magnitude error of this "
            "reconstructed image inside the brain mask, divided by the "
            "noiseless Ernst-weighted object magnitude. It is not official "
            "qMRI nmae. Official metrics.json, maps.png, and qmt_maps.png "
            "are not produced here."
        ),
        "forward_model": (
            "The frozen quantitative forward model is unchanged. This recon "
            "object remains the winner-take-all Ernst-weighted image from "
            "build_digital_brain_phantom. It is not the official "
            "mixed-compartment non-exchange sum."
        ),
        "r3_not_on_this_grid": (
            "R = 3 unregularized semi-convergence is documented only in the "
            "circular-disk section of docs/reconstruction.md. That disk record "
            "has not been measured on this BrainWeb 216×180 grid. This "
            "comparison is R = 2."
        ),
        "lambda_rule": TIKHONOV_LAMBDA_RULE,
        "stopping_rule": TIKHONOV_STOPPING_RULE,
        "lambda_grid": comparison["lambda_grid"],
        "lambda": float(tik["tikhonov"]),
        "processing": processing,
        "protocol": {
            "matrix_ny": int(protocol["matrix_ny"]),
            "matrix_nx": int(protocol["matrix_nx"]),
            "fov_y_m": float(protocol["fov_y_m"]),
            "fov_x_m": float(protocol["fov_x_m"]),
            "requested_tr_s": float(protocol["tr_s"]),
            "played_tr_s": float(base["tr_s"]),
            "te_s": float(base["te_s"]),
            "flip_deg": float(protocol["flip_deg"]),
            "acceleration": int(protocol["acceleration"]),
            "n_coils": int(protocol["n_coils"]),
            "n_phase_encodes": int(protocol["n_phase_encodes"]),
            "kspace_snr": float(protocol["kspace_snr"]),
            "seed": int(protocol["seed"]),
            "encoding": "orthonormal Cartesian DFT, same forward operator as the unregularized path",
            "sensitivities": "known synthetic coil maps, not estimated",
            "density_compensation": None,
            "preconditioner": None,
        },
        "noise_floor": comparison["noise_floor"],
        "unregularized": unreg,
        "tikhonov": tik,
        "lambda_sweep": comparison["lambda_sweep"],
        "nrmse_reference": (
            "Magnitude NRMSE inside the brain mask on the processed 216×180 "
            "grid, against the noiseless winner-take-all Ernst-weighted object. "
            "Separate from official qMRI nmae."
        ),
    }
