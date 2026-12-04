"""Radial sampling on the official BrainWeb hero slice.

The object, the coil maps, and the per-sample noise scale come from the
Cartesian BrainWeb path: subject 04, mid-axial z=182, processed 216×180
grid, winner-take-all Ernst image, known synthetic sensitivities, seed 42.
The samples lie on golden-angle spokes instead of R = 2 Cartesian lines.

This is an educational digital-phantom demo. It is not a clinical diagnostic
tool, not in-vivo or scanner validation, and not a patient-specific digital
twin. It is not an MRzero isochromat simulation. It is not a reproduction of
Pruessmann et al., MRM 2001, or of Maier et al., MRM 2021.

Unrounded radial CG scalars in the JSON are the recorded run. They are not
a cross-runner identity. ``CROSS_RUNNER_NOTE`` states the comparison bands.
"""

from __future__ import annotations

import numpy as np

from auto_qmri.recon.brainweb_cgsense import run_brainweb_cartesian_cgsense
from auto_qmri.recon.cgsense import (
    CG_MAX_ITER,
    CG_TOL,
    add_complex_noise,
    magnitude_sha256,
    nrmse_magnitude,
)
from auto_qmri.recon.radial import (
    FINUFFT_VERSION,
    NUFFT_EPS,
    RadialEncoder,
    analytical_radial_weights,
    cg_normal,
    golden_angle_trajectory,
    gridding_roemer,
    indices_for_preview,
    waveform_sample_error,
)
from auto_qmri.sequences.pypulseq_protocols import (
    adc_kspace_cycles,
    radial_echo_time_s,
    radial_spoiled_gre,
)

# Existing Cartesian records on this slice. They are cited, not recomputed
# as a new Cartesian experiment. The fully sampled and unregularized values
# are checked against the live Cartesian run below. Tikhonov is the stored
# identity-Tikhonov record (λ = 5e-4); this module does not rerun that grid.
CARTESIAN_FULLY_SAMPLED_ROEMER_NRMSE = 0.008464269998723996
CARTESIAN_CG_SENSE_NRMSE = 0.021831810735084306
CARTESIAN_TIKHONOV_NRMSE = 0.021778424124173714
CARTESIAN_TIKHONOV_LAMBDA = 5e-4

# Past the shared cap, so the JSON can show the image error turning up while
# the data residual is still falling. Not the recorded image.
DIAGNOSTIC_MAX_ITER = 200

# Bands for a fresh run against the recorded radial JSON. The unrounded digits
# stay the recorded run. They are not rewritten to whatever one process just
# computed. History is wider because the diagnostic tail moves more than the
# recorded iteration when finufft or the CG dot products change reduction order.
RADIAL_CG_HISTORY_ABSOLUTE_TOL = 2e-3
RADIAL_CG_RECORDED_ABSOLUTE_TOL = 1e-4

CROSS_RUNNER_NOTE = (
    "The unrounded radial CG magnitude NRMSE, its history, the relative-residual "
    "history, the recorded relative residual, the final relative residual, and the "
    "recorded data residual are the recorded run. They are not a cross-runner identity. "
    "finufft's default plan uses every available thread and FFTW_ESTIMATE. Those "
    "reductions, and NumPy's dot products in CG, are not associative. Iteration 80 "
    "has not hit the 1e-8 residual tolerance, so that iterate is not pinned to the "
    "tolerance. A fresh CG history entry may differ from these recorded digits by "
    "at most 2e-3 in absolute value. The recorded iteration-80 NRMSE, the recorded "
    "data residual, and the recorded and final relative residuals may differ by at "
    "most 1e-4. The recorded digits are not replaced by a fresh run. "
    "On one AVX-512 host, finufft nthreads 1 moved one NRMSE history entry by 6.99e-4 "
    "and the iteration-80 NRMSE by 2.51e-5, and OpenBLAS on one thread moved a history "
    "entry by 3.49e-4 and iteration 80 by 1.43e-5. One GitHub-hosted recompute of this "
    "tree moved iteration 80 from 0.058545119097041215 to 0.058530569689064726 and left "
    "the gridding NRMSE on the recorded digits. The bands above sit above those gaps. "
    "Gridding NRMSE is compared more tightly. Four-decimal prints in the documentation "
    "and the figure are the recorded run. A fresh run is not claimed to print the same "
    "four decimals. Reconstructed magnitude bytes are not a cross-runner identity. "
    "This recon NRMSE is not official qMRI nmae."
)

FREEZE_SHA256 = "1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9"

STOPPING_RULE = (
    "Stop when ||E^H y - E^H E x|| / ||E^H y|| falls below 1e-8, or at 80 "
    "iterations, whichever comes first. This is the same tolerance and "
    "iteration cap as the Cartesian BrainWeb path. The normal equation has "
    "no Tikhonov term and no density weights. On this radial operator the "
    "tolerance is not what selects the image when it has not been reached by "
    "iteration 80: the recorded image is then iteration 80. Magnitude NRMSE "
    "is not the stopping rule. The iteration with the smallest magnitude "
    "NRMSE uses the phantom ground truth. That iteration is not the recorded "
    "image. A continuation to 200 iterations on the same samples is a "
    "diagnostic. It is not the recorded image. Choosing this stopping rule "
    "is not a reproduction of Maier et al., MRM 2021."
)


def _constant_image_mean(
    encoder: RadialEncoder,
    sensitivities: np.ndarray,
    weights: np.ndarray,
) -> complex:
    """Roemer image of a constant 1, through these coils and weights.

    This is a check on the density weights. It is not used to rescale them
    and it is not the brain phantom.
    """
    constant = np.ones(encoder.ny * encoder.nx, dtype=np.complex128).reshape(encoder.ny, encoder.nx)
    samples = encoder.encode(constant, sensitivities)
    recon = gridding_roemer(samples, sensitivities, encoder, weights)
    return complex(np.mean(recon))


def run_brainweb_radial(*, seed: int = 42) -> dict:
    """Sample the Cartesian Ernst image on golden-angle spokes and reconstruct it.

    The spoke count makes the number of complex samples per coil equal the
    Cartesian R = 2 count (kept ky rows times nx). The readout length is the
    even image height, so the radial step is ``1/FOV_y``. That count is not
    chosen by the phantom NRMSE.

    ``sigma`` is the Cartesian fully sampled multi-coil value at k-space SNR
    30. The radial samples do not redefine it. ``seed`` draws the radial
    noise only.
    """
    if int(CG_MAX_ITER) != 80 or float(CG_TOL) != 1e-8:
        raise RuntimeError(
            f"Cartesian CG cap/tolerance changed ({CG_MAX_ITER}, {CG_TOL}); "
            "the radial stopping text is written for 80 and 1e-8"
        )
    cartesian = run_brainweb_cartesian_cgsense(seed=seed)
    image = np.asarray(cartesian["image"])
    sensitivities = np.asarray(cartesian["sensitivities"])
    brain_mask = np.asarray(cartesian["phantom_mask"])
    processing = cartesian["processing"]
    protocol = cartesian["protocol"]
    ny = int(protocol["matrix_ny"])
    nx = int(protocol["matrix_nx"])
    fov_y = float(protocol["fov_y_m"])
    fov_x = float(protocol["fov_x_m"])
    n_cartesian = int(protocol["n_phase_encodes"]) * nx
    if n_cartesian % ny != 0:
        raise RuntimeError(
            f"Cartesian sample count {n_cartesian} is not divisible by the readout length {ny}"
        )
    n_spokes = n_cartesian // ny
    voxel_m = float(processing["voxel_mm"]) * 1e-3
    kmax = 0.5 / voxel_m
    trajectory = golden_angle_trajectory(
        n_read=ny,
        n_spokes=n_spokes,
        kmax_per_m=kmax,
        fov_x_m=fov_x,
        fov_y_m=fov_y,
    )
    weights = analytical_radial_weights(trajectory, fov_x_m=fov_x, fov_y_m=fov_y)
    encoder = RadialEncoder(
        trajectory["kx_index"],
        trajectory["ky_index"],
        ny,
        nx,
        int(protocol["n_coils"]),
        eps=NUFFT_EPS,
    )
    clean = encoder.encode(image, sensitivities)
    sigma = float(cartesian["sigma"])
    # add_complex_noise sets sigma from the rms of the array it is given.
    # The snr below is radial_rms / Cartesian_sigma, so the draw uses the
    # Cartesian sigma. The radial rms is not the protocol SNR.
    noisy, sigma_drawn = add_complex_noise(
        clean,
        _snr_from_sigma(clean, sigma),
        np.random.default_rng(seed),
    )
    if abs(sigma_drawn - sigma) > 1e-12 * max(sigma, 1.0):
        raise RuntimeError(f"radial noise scale {sigma_drawn} did not match Cartesian sigma {sigma}")
    gridded = gridding_roemer(noisy, sensitivities, encoder, weights)
    recorded, cg_info = cg_normal(
        noisy,
        sensitivities,
        encoder,
        max_iter=DIAGNOSTIC_MAX_ITER,
        tol=CG_TOL,
        record_iteration=CG_MAX_ITER,
        reference=image,
        reference_mask=brain_mask,
    )
    live_full = float(cartesian["nrmse"]["fully_sampled_roemer"])
    live_cg = float(cartesian["nrmse"]["cg_sense"])
    if abs(live_full - CARTESIAN_FULLY_SAMPLED_ROEMER_NRMSE) > 1e-12:
        raise RuntimeError("live Cartesian fully sampled NRMSE does not match the stored record")
    if abs(live_cg - CARTESIAN_CG_SENSE_NRMSE) > 1e-12:
        raise RuntimeError("live Cartesian CG NRMSE does not match the stored record")

    angles = np.asarray(trajectory["theta_rad"])
    sequence = radial_spoiled_gre(
        angles,
        ny,
        kmax,
        tr=float(protocol["tr_s"]),
        flip_deg=float(protocol["flip_deg"]),
    )
    k_adc = adc_kspace_cycles(sequence)
    k_err = waveform_sample_error(k_adc, trajectory)
    bin_k = float(trajectory["delta_k_per_m"])
    if k_err["k_err_per_m"] > 1e-3 * bin_k:
        raise RuntimeError(
            "radial ADC samples are off the ideal spokes by "
            f"{k_err['k_err_per_m']} cycles/m (Δk {bin_k})"
        )
    n_trs = int(angles.size)
    duration = float(sequence.duration()[0])
    waveform_te = radial_echo_time_s(sequence, ny)
    preview = indices_for_preview(n_spokes)
    radial_rms = float(np.sqrt(np.mean(np.abs(clean) ** 2)))
    data_residual = float(np.linalg.norm(encoder.encode(recorded, sensitivities) - noisy))
    n_samples = int(sensitivities.shape[0] * encoder.n_samples)
    n_pixels = int(image.size)
    constant_mean = _constant_image_mean(encoder, sensitivities, weights)
    history = [float(v) for v in cg_info["nrmse_magnitude_history"]]
    recorded_iteration = int(cg_info["recorded_iteration"])
    if int(cg_info["iterations_run"]) != DIAGNOSTIC_MAX_ITER:
        raise RuntimeError(
            f"radial CG stopped at {cg_info['iterations_run']}, not {DIAGNOSTIC_MAX_ITER}"
        )
    if len(history) != DIAGNOSTIC_MAX_ITER + 1:
        raise RuntimeError(f"expected {DIAGNOSTIC_MAX_ITER + 1} NRMSE values, got {len(history)}")
    recorded_nrmse = nrmse_magnitude(recorded, image, brain_mask)
    if abs(history[recorded_iteration] - recorded_nrmse) > 1e-12:
        raise RuntimeError("recorded image NRMSE does not match the history at that iteration")
    return {
        "processing": processing,
        "phantom_mask": brain_mask,
        "image": image,
        "sensitivities": sensitivities,
        "trajectory": trajectory,
        "weights": weights,
        "gridding": gridded,
        "cg_sense": recorded,
        "cg": cg_info,
        "preview_spoke_indices": preview,
        "sequence_preview_angles": angles[preview],
        "k_err": k_err,
        "waveform_te_s": waveform_te,
        "waveform_tr_s": duration / n_trs,
        "waveform_duration_s": duration,
        "sigma": sigma,
        "radial_kspace_rms": radial_rms,
        "radial_rms_over_sigma": radial_rms / sigma if sigma else float("nan"),
        "data_residual": data_residual,
        "n_coil_samples": n_samples,
        "n_pixels": n_pixels,
        "expected_least_squares_expression": float(sigma * np.sqrt(n_samples - n_pixels)),
        "constant_image_mean": constant_mean,
        "nrmse": {
            "radial_gridding": nrmse_magnitude(gridded, image, brain_mask),
            "radial_cg_sense": recorded_nrmse,
        },
        "cartesian_nrmse": {
            "fully_sampled_roemer": CARTESIAN_FULLY_SAMPLED_ROEMER_NRMSE,
            "unregularized_cg_sense": CARTESIAN_CG_SENSE_NRMSE,
            "identity_tikhonov": CARTESIAN_TIKHONOV_NRMSE,
        },
        "protocol": protocol,
        "object_te_s": float(cartesian["te_s"]),
        "object_tr_s": float(cartesian["tr_s"]),
        "seed": int(seed),
    }


def _snr_from_sigma(clean: np.ndarray, sigma: float) -> float:
    rms = float(np.sqrt(np.mean(np.abs(clean) ** 2)))
    if sigma <= 0 or rms <= 0:
        raise RuntimeError("cannot match a nonpositive noise scale")
    return rms / float(sigma)


def _json_ready(value: complex) -> dict:
    return {"real": float(np.real(value)), "imag": float(np.imag(value))}


def brainweb_radial_document(result: dict) -> dict:
    """JSON-serializable record. Recon NRMSE here is not official qMRI nmae."""
    processing = result["processing"]
    protocol = result["protocol"]
    trajectory = result["trajectory"]
    cg = result["cg"]
    nrmse = {key: float(value) for key, value in result["nrmse"].items()}
    history = [float(v) for v in cg["nrmse_magnitude_history"]]
    residual_history = [float(v) for v in cg["relative_residual_history"]]
    argmin = int(cg["nrmse_argmin_iteration"])
    recorded_iteration = int(cg["recorded_iteration"])
    preview = [int(i) for i in result["preview_spoke_indices"]]
    angles = np.asarray(trajectory["theta_rad"], dtype=np.float64)
    return {
        "method": "radial_golden_angle_cg_sense",
        "acceptance_object": (
            "BrainWeb subject 04, mid-axial z=182, processed 216×180 grid "
            "(stored slice 217×181; trailing empty row and column dropped). "
            "Same Ernst-weighted object as the Cartesian BrainWeb CG-SENSE path."
        ),
        "scope": (
            "Educational digital-phantom demo of simulated radial sampling and "
            "reconstruction on that object. Not a clinical diagnostic tool. "
            "Not in-vivo or scanner validation. Not a patient-specific digital twin. "
            "Not an MRzero isochromat simulation."
        ),
        "freeze": {
            "note": "docs/partial-volume-freeze.md",
            "sha256": FREEZE_SHA256,
            "role": (
                "This reconstruction increment cites that freeze first. "
                "Official quantitative maps, scoring rules, recovery gates, and "
                "official nmae stay on that note. This file does not change them."
            ),
        },
        "mismatches": [
            "This radial record is not a reproduction of Pruessmann et al., MRM 2001.",
            "This radial record is not a reproduction of Maier et al., MRM 2021.",
            "Sensitivities are the known synthetic maps, not estimated from k-space.",
            "The object is the winner-take-all Ernst-weighted image from build_digital_brain_phantom, not the official mixed-compartment non-exchange sum.",
            "The object is a digital phantom with ground truth, not the no-ground-truth in-vivo challenge data in Maier et al., MRM 2021.",
            "Density compensation is an analytical polar-cell ramp divided by the Cartesian cell area. It is used only in the gridding baseline. It is not Maier et al.'s DCF.",
            "The CG normal equation does not include those density weights and does not include a Tikhonov term.",
            "The spoke count was set by matching the Cartesian R = 2 sample count. It was not chosen by the phantom NRMSE.",
            "The recorded image follows the residual rule at iteration 80 when that rule has not hit the tolerance. The earlier NRMSE minimum uses the phantom ground truth and is not that rule.",
            "This is not a clinical diagnostic tool, not in-vivo or scanner validation, and not a patient-specific digital twin.",
            "k-space is a finufft NUFFT of the coil images, not an MRzero isochromat simulation and not the Cartesian FFT.",
        ],
        "not_official_qmri_nmae": (
            "nrmse values are the magnitude error inside the brain mask on the "
            "216×180 grid, divided by the noiseless Ernst-weighted object "
            "magnitude. They are not official qMRI nmae. Official metrics.json, "
            "maps.png, and qmt_maps.png are not produced here."
        ),
        "forward_model": (
            "The frozen quantitative forward model is unchanged. This recon "
            "object remains the winner-take-all Ernst-weighted image from "
            "build_digital_brain_phantom. It is not the official "
            "mixed-compartment non-exchange sum. The echo time of that image "
            "is the Cartesian path's echo time. The radial waveform's own echo "
            "time is reported separately and was not used to rebuild the object."
        ),
        "stopping_rule": STOPPING_RULE,
        "trajectory": {
            "name": "golden-angle radial diameters",
            "angle_rule": trajectory["angle_rule"],
            "golden_angle_rad": float(trajectory["golden_angle_rad"]),
            "n_spokes": int(trajectory["n_spokes"]),
            "n_read": int(trajectory["n_read"]),
            "samples_per_coil": int(trajectory["n_spokes"]) * int(trajectory["n_read"]),
            "cartesian_r2_samples_per_coil": int(protocol["n_phase_encodes"]) * int(protocol["matrix_nx"]),
            "sample_count_rule": (
                "Readout length equals the even image height. "
                "Spoke count equals the Cartesian R = 2 sample count per coil "
                "divided by that length. Not chosen by the phantom NRMSE."
            ),
            "kmax_per_m": float(trajectory["kmax_per_m"]),
            "kmax_rule": (
                "kmax = 1 / (2 * voxel). Voxel size is 1.0 mm on this grid, "
                "so kmax is 500 cycles/m. Spokes cover that disk. Cartesian "
                "k-space corners near the square's corners lie outside the disk."
            ),
            "delta_k_per_m": float(trajectory["delta_k_per_m"]),
            "radius_rule": (
                "Sample i is at (i - n_read/2) * delta_k along the spoke. "
                "i = 0 is -kmax. i = n_read/2 is the origin. "
                "i = n_read-1 is one step short of +kmax."
            ),
            "preview_spoke_indices": preview,
            "preview_theta_rad": [float(angles[i]) for i in preview],
            "waveform": {
                "kx_err_per_m": float(result["k_err"]["kx_err_per_m"]),
                "ky_err_per_m": float(result["k_err"]["ky_err_per_m"]),
                "k_err_per_m": float(result["k_err"]["k_err_per_m"]),
                "note": (
                    "The pypulseq ADC samples are compared with the ideal spokes. "
                    "The gap is gradient-raster rounding. The NUFFT encodes the "
                    "ideal spokes. It does not encode the waveform samples."
                ),
            },
        },
        "density_compensation": {
            "used_in": "gridding baseline only",
            "used_in_cg": False,
            "formula": (
                "For |ρ| > 0, w = |ρ| * Δk * Δθ / (Δkx * Δky), with Δθ = π / n_spokes. "
                "The origin sample on each spoke uses w = π * (Δk/2)^2 / n_spokes / (Δkx * Δky). "
                "Δkx * Δky is one Cartesian cell."
            ),
            "fit_to_phantom_nrmse": False,
            "pipe_menon_iteration": False,
            "maier_dcf": False,
            "constant_image_mean": _json_ready(result["constant_image_mean"]),
            "constant_image_mean_note": (
                "Mean of the gridding Roemer image of a constant 1, using these "
                "coils and weights. Reported as a check. The weights were not "
                "divided by it."
            ),
        },
        "nufft": {
            "library": "finufft",
            "version": FINUFFT_VERSION,
            "eps": NUFFT_EPS,
            "forward": "type 2, nufft2d2, isign -1, plan reused across CG iterations",
            "adjoint": "type 1, nufft2d1, isign +1, plan reused across CG iterations",
            "scale": "1/sqrt(ny*nx), the orthonormal DFT scale",
            "coordinates": "2π * (cycles per FOV) / n on each axis",
            "internal_method": (
                "finufft grids the Fourier sum. This NUFFT is the forward model "
                "for both the simulated samples and the reconstruction. It is not "
                "a Cartesian FFT and not a dense DFT."
            ),
        },
        "processing": processing,
        "protocol": {
            "matrix_ny": int(protocol["matrix_ny"]),
            "matrix_nx": int(protocol["matrix_nx"]),
            "fov_y_m": float(protocol["fov_y_m"]),
            "fov_x_m": float(protocol["fov_x_m"]),
            "requested_tr_s": float(protocol["tr_s"]),
            "cartesian_played_tr_s": float(result["object_tr_s"]),
            "cartesian_te_s": float(result["object_te_s"]),
            "radial_waveform_played_tr_s": float(result["waveform_tr_s"]),
            "radial_waveform_te_s": float(result["waveform_te_s"]),
            "object_echo": (
                "Ernst weight uses cartesian_te_s from the Cartesian BrainWeb path. "
                "radial_waveform_te_s is the pypulseq echo of spoke 0 and was not "
                "used to rebuild the object."
            ),
            "flip_deg": float(protocol["flip_deg"]),
            "n_coils": int(protocol["n_coils"]),
            "kspace_snr_cartesian": float(protocol["kspace_snr"]),
            "seed": int(result["seed"]),
            "sensitivities": "known synthetic coil maps, not estimated",
            "preconditioner": None,
            "tikhonov": 0.0,
        },
        "noise": {
            "distribution": "circular complex Gaussian, independent across coils and samples",
            "sigma": float(result["sigma"]),
            "sigma_source": (
                "Cartesian fully sampled multi-coil k-space at k-space SNR 30: "
                "sigma = rms(|Cartesian k|) / 30. The radial samples do not recompute sigma."
            ),
            "radial_kspace_rms": float(result["radial_kspace_rms"]),
            "radial_rms_over_sigma": float(result["radial_rms_over_sigma"]),
            "radial_rms_over_sigma_note": (
                "This ratio is larger than 30 because the spokes oversample the "
                "center of k-space. It is not the protocol SNR."
            ),
        },
        "cg": {
            "recorded_iteration": recorded_iteration,
            "hit_tolerance": bool(cg["hit_tolerance"]),
            "relative_residual": float(cg["recorded_relative_residual"]),
            "tol": float(cg["tol"]),
            "recorded_cap": int(cg["record_iteration"]),
            "iterations_run": int(cg["iterations_run"]),
            "diagnostic_max_iter": DIAGNOSTIC_MAX_ITER,
            "final_relative_residual": float(cg["final_relative_residual"]),
            "preconditioner": None,
            "tikhonov": 0.0,
            "density_weights_in_normal_equation": False,
            "nrmse_argmin_iteration": argmin,
            "nrmse_at_argmin": float(history[argmin]),
            "nrmse_argmin_uses_phantom_ground_truth": True,
            "relative_residual_history": residual_history,
            "nrmse_magnitude_history": history,
            "data_residual_recorded": float(result["data_residual"]),
        },
        "noise_floor_expression": {
            "sigma": float(result["sigma"]),
            "n_sampled_coil_samples": int(result["n_coil_samples"]),
            "n_pixels": int(result["n_pixels"]),
            "expected_least_squares_data_residual": float(result["expected_least_squares_expression"]),
            "note": (
                "σ √(N − n) is the white-noise full-column-rank expression used "
                "on the Cartesian path, quoted here with this radial N and the "
                "shared sigma. This radial encoding was not shown to have full "
                "column rank, and the recorded iterate is not claimed to be the "
                "least-squares minimizer. The expression is not how the spoke "
                "count or the stopping rule was chosen."
            ),
        },
        "nrmse_magnitude_inside_brain": nrmse,
        "cartesian_records": {
            "source": (
                "Existing Cartesian records on this slice. Not recomputed as a "
                "new Cartesian result. Fully sampled Roemer and unregularized "
                "CG-SENSE are the BrainWeb CG-SENSE record. Identity Tikhonov "
                "is the stored λ = 5e-4 record."
            ),
            "fully_sampled_roemer": CARTESIAN_FULLY_SAMPLED_ROEMER_NRMSE,
            "unregularized_cg_sense": CARTESIAN_CG_SENSE_NRMSE,
            "identity_tikhonov": CARTESIAN_TIKHONOV_NRMSE,
            "tikhonov_lambda": CARTESIAN_TIKHONOV_LAMBDA,
        },
        "nrmse_reference": (
            "Magnitude NRMSE inside the brain mask on the processed 216×180 "
            "grid, against the noiseless winner-take-all Ernst-weighted object. "
            "Separate from official qMRI nmae."
        ),
        "magnitude_sha256": {
            "object": magnitude_sha256(result["image"]),
            "radial_gridding": magnitude_sha256(result["gridding"]),
            "radial_cg_sense": magnitude_sha256(result["cg_sense"]),
        },
        "magnitude_sha256_note": (
            "object matches the Cartesian BrainWeb Ernst image on this process. "
            "Reconstructed magnitude bytes follow the NUFFT and NumPy kernels "
            "and are not a cross-runner identity."
        ),
        "cross_runner": CROSS_RUNNER_NOTE,
    }
