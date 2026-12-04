"""Golden-angle radial encoding with a finufft NUFFT.

The Cartesian path is an orthonormal DFT on the FFT grid. These spokes are
not on that grid. ``finufft`` evaluates the same kind of Fourier sum by
gridding (a type-1 / type-2 NUFFT). Simulation and reconstruction share that
operator. It is not an exact dense DFT, and it is not the Cartesian FFT.

Density weights are a closed-form polar cell area. They are applied only by
the gridding baseline. The normal equation does not use them and has no
Tikhonov term. This is not a reproduction of Pruessmann et al., MRM 2001,
and it is not a reproduction of Maier et al., MRM 2021.
"""

from __future__ import annotations

from typing import Dict

import finufft
import numpy as np

from auto_qmri.recon.cgsense import nrmse_magnitude, roemer

# finufft 2.6 is the pinned build in requirements.txt. The calls below use
# that library's type-1 and type-2 plans.
FINUFFT_VERSION = str(getattr(finufft, "__version__", "unknown"))
NUFFT_EPS = 1e-9

# Spoke increment π/φ, with φ the golden ratio. Modulo π below.
GOLDEN_ANGLE_RAD = float(np.pi * (np.sqrt(5.0) - 1.0) / 2.0)


def golden_angle_trajectory(
    *,
    n_read: int,
    n_spokes: int,
    kmax_per_m: float,
    fov_x_m: float,
    fov_y_m: float,
) -> Dict[str, object]:
    """Diameters at the golden angle, folded into ``[0, π)``.

    Sample ``i`` on a spoke lies at radius ``(i - n_read/2) * Δk`` cycles/m,
    with ``Δk = 2 kmax / n_read``. Index  ``n_read/2`` is the origin. The
    first sample is ``-kmax``. The last sample is one step short of ``+kmax``,
    the same one-sided end as an even-length FFT axis.

    ``kx_index`` and ``ky_index`` are cycles per FOV, the coordinates of the
    orthonormal DFT. ``kx_per_m`` and ``ky_per_m`` are cycles per metre.
    """
    n_read = int(n_read)
    n_spokes = int(n_spokes)
    if n_read < 2 or n_read % 2 != 0:
        raise ValueError(f"n_read must be an even integer >= 2, got {n_read}")
    if n_spokes < 1:
        raise ValueError("n_spokes must be >= 1")
    kmax = float(kmax_per_m)
    fov_x = float(fov_x_m)
    fov_y = float(fov_y_m)
    if kmax <= 0 or fov_x <= 0 or fov_y <= 0:
        raise ValueError("kmax and both fields of view must be positive")
    dk = (2.0 * kmax) / n_read
    radius = (np.arange(n_read, dtype=np.float64) - (n_read / 2.0)) * dk
    theta = np.mod(np.arange(n_spokes, dtype=np.float64) * GOLDEN_ANGLE_RAD, np.pi)
    kx_per_m = radius[None, :] * np.cos(theta)[:, None]
    ky_per_m = radius[None, :] * np.sin(theta)[:, None]
    return {
        "n_read": n_read,
        "n_spokes": n_spokes,
        "kmax_per_m": kmax,
        "delta_k_per_m": float(dk),
        "radius_per_m": radius,
        "theta_rad": theta,
        "kx_per_m": np.ascontiguousarray(kx_per_m),
        "ky_per_m": np.ascontiguousarray(ky_per_m),
        "kx_index": np.ascontiguousarray(kx_per_m * fov_x),
        "ky_index": np.ascontiguousarray(ky_per_m * fov_y),
        "golden_angle_rad": GOLDEN_ANGLE_RAD,
        "angle_rule": (
            "theta_s = mod(s * pi * (sqrt(5) - 1) / 2, pi). "
            "Spoke 0 is angle 0, along +kx. "
            "Folding into [0, pi) gives each readout a distinct orientation."
        ),
    }


def analytical_radial_weights(trajectory: dict, *, fov_x_m: float, fov_y_m: float) -> np.ndarray:
    """Closed-form polar cell area, divided by one Cartesian k-space cell.

    Off the origin the cell is ``|ρ| Δk Δθ``, with ``Δθ = π / n_spokes``
    because the spokes cover half a turn. Each spoke has one sample at
    ``ρ = 0``. Those samples share the disk of radius ``Δk/2``:
    ``π (Δk/2)^2 / n_spokes``. Dividing by ``Δkx Δky`` puts a weight of 1 on
    the area of one Cartesian sample. The array is raveled spoke-major, one
    weight per sample, and it is real and nonnegative.

    Nothing here is fit to an image. This is not an iterative Pipe–Menon
    density compensation, and it is not Maier et al.'s DCF.
    """
    radius = np.asarray(trajectory["radius_per_m"], dtype=np.float64)
    n_spokes = int(trajectory["n_spokes"])
    dk = float(trajectory["delta_k_per_m"])
    dtheta = np.pi / n_spokes
    cell = (1.0 / float(fov_x_m)) * (1.0 / float(fov_y_m))
    weights = np.abs(radius) * dk * dtheta / cell
    center = np.flatnonzero(radius == 0.0)
    if center.size != 1:
        raise RuntimeError(f"expected one radial sample at the origin, found {center.size}")
    weights = weights.copy()
    weights[int(center[0])] = (np.pi * (dk / 2.0) ** 2 / n_spokes) / cell
    tiled = np.broadcast_to(weights, (n_spokes, weights.size)).ravel()
    return np.ascontiguousarray(tiled, dtype=np.float64)


class RadialEncoder:
    """Multi-coil type-2 forward and type-1 adjoint, scaled like ``fft2c``.

    ``finufft`` mode ``(k1, k2)`` on an array of shape ``(ny, nx)`` runs over
    ``-ny/2 .. ny/2-1`` and ``-nx/2 .. nx/2-1``. Passing the image unshifted
    matches ``fft2c`` when the samples sit on those nodes. Coordinates are
    ``2π * index / n`` on each axis. ``isign`` is −1 on the forward plan and
    +1 on the adjoint plan, and both results are divided by ``sqrt(ny nx)``.
    """

    def __init__(
        self,
        kx_index: np.ndarray,
        ky_index: np.ndarray,
        ny: int,
        nx: int,
        n_coils: int,
        *,
        eps: float = NUFFT_EPS,
        nthreads: int | None = None,
    ) -> None:
        self.ny = int(ny)
        self.nx = int(nx)
        self.n_coils = int(n_coils)
        self.eps = float(eps)
        self.nthreads = None if nthreads is None else int(nthreads)
        self.scale = 1.0 / np.sqrt(float(self.ny * self.nx))
        kx = np.ascontiguousarray(np.asarray(kx_index, dtype=np.float64).ravel())
        ky = np.ascontiguousarray(np.asarray(ky_index, dtype=np.float64).ravel())
        if kx.shape != ky.shape:
            raise ValueError("kx_index and ky_index must have the same shape")
        self.n_samples = int(kx.size)
        # First finufft coordinate multiplies the row mode (ky).
        x = ky * (2.0 * np.pi / self.ny)
        y = kx * (2.0 * np.pi / self.nx)
        forward_kwargs = {
            "n_trans": self.n_coils,
            "eps": self.eps,
            "isign": -1,
            "dtype": "complex128",
        }
        adjoint_kwargs = {
            "n_trans": self.n_coils,
            "eps": self.eps,
            "isign": +1,
            "dtype": "complex128",
        }
        if self.nthreads is not None:
            forward_kwargs["nthreads"] = self.nthreads
            adjoint_kwargs["nthreads"] = self.nthreads
        self._forward = finufft.Plan(2, (self.ny, self.nx), **forward_kwargs)
        self._adjoint = finufft.Plan(1, (self.ny, self.nx), **adjoint_kwargs)
        self._forward.setpts(x, y)
        self._adjoint.setpts(x, y)

    def encode(self, image: np.ndarray, sensitivities: np.ndarray) -> np.ndarray:
        """Coil images to samples, shape ``(n_coils, n_samples)``."""
        coils = np.ascontiguousarray(sensitivities * np.asarray(image), dtype=np.complex128)
        if coils.shape != (self.n_coils, self.ny, self.nx):
            raise ValueError(
                f"expected coil images {(self.n_coils, self.ny, self.nx)}, got {coils.shape}"
            )
        return np.ascontiguousarray(self._forward.execute(coils) * self.scale)

    def adjoint_coils(self, samples: np.ndarray) -> np.ndarray:
        """Samples to coil images, before the sensitivity adjoint."""
        data = np.ascontiguousarray(samples, dtype=np.complex128)
        if data.shape != (self.n_coils, self.n_samples):
            raise ValueError(
                f"expected samples {(self.n_coils, self.n_samples)}, got {data.shape}"
            )
        images = self._adjoint.execute(data) * self.scale
        return np.ascontiguousarray(images)

    def adjoint(self, samples: np.ndarray, sensitivities: np.ndarray) -> np.ndarray:
        """Eᴴ y, with the known sensitivities. No density weights."""
        images = self.adjoint_coils(samples)
        return np.sum(np.conj(sensitivities) * images, axis=0)

    def apply_ehe(self, image: np.ndarray, sensitivities: np.ndarray) -> np.ndarray:
        """Eᴴ E x. Samples are not reweighted."""
        return self.adjoint(self.encode(image, sensitivities), sensitivities)


def gridding_roemer(
    samples: np.ndarray,
    sensitivities: np.ndarray,
    encoder: RadialEncoder,
    weights: np.ndarray,
) -> np.ndarray:
    """One density-compensated adjoint, then Roemer combination.

    ``weights`` multiply the samples. They do not enter CG. The Roemer step
    is ``sum(S* I) / sum(|S|^2)`` with the known maps, the same combination
    as the Cartesian baseline.
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.shape != (encoder.n_samples,):
        raise ValueError(f"expected {encoder.n_samples} weights, got {w.shape}")
    coils = encoder.adjoint_coils(np.asarray(samples) * w)
    return roemer(coils, sensitivities)


def cg_normal(
    samples: np.ndarray,
    sensitivities: np.ndarray,
    encoder: RadialEncoder,
    *,
    max_iter: int,
    tol: float,
    record_iteration: int,
    reference: np.ndarray | None = None,
    reference_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, Dict[str, object]]:
    """Solve Eᴴ E x = Eᴴ y from a zero start. No Tikhonov term and no DCF.

    The loop always runs ``max_iter`` iterations. ``record_iteration`` is the
    image kept when the relative residual has not yet fallen below ``tol``.
    If an earlier iteration does fall below ``tol``, that earlier image is
    kept instead. Later iterations stay in the history so a past-the-cap
    curve can be shown. They are not the kept image once the rule has fired.

    The residual is ``||Eᴴ y - Eᴴ E x|| / ||Eᴴ y||``. It is not the image
    error. A ``reference`` stores magnitude NRMSE on ``reference_mask`` after
    the zero start and after each update. Those values do not change the step.
    """
    if int(record_iteration) < 1 or int(record_iteration) > int(max_iter):
        raise ValueError("record_iteration must lie between 1 and max_iter")
    rhs = encoder.adjoint(samples, sensitivities)
    image = np.zeros(rhs.shape, dtype=np.complex128)
    residual = rhs.copy()
    direction = residual.copy()
    residual_norm_sq = float(np.vdot(residual, residual).real)
    rhs_norm = float(np.sqrt(max(residual_norm_sq, 0.0)))
    residual_history = [1.0 if rhs_norm != 0.0 else 0.0]
    nrmse_history: list[float] = []
    if reference is not None:
        if reference_mask is None:
            raise ValueError("reference_mask is required when reference is set")
        nrmse_history.append(nrmse_magnitude(image, reference, reference_mask))
    kept = image.copy()
    kept_iteration = 0
    kept_residual = residual_history[0]
    hit = rhs_norm == 0.0
    rule_fired = hit
    if hit:
        kept_iteration = 0
    iterations = 0
    for iterations in range(1, int(max_iter) + 1):
        applied = encoder.apply_ehe(direction, sensitivities)
        denom = float(np.vdot(direction, applied).real)
        if denom <= 0.0:
            break
        alpha = residual_norm_sq / denom
        image = image + alpha * direction
        residual = residual - alpha * applied
        next_norm_sq = float(np.vdot(residual, residual).real)
        relative = float(np.sqrt(max(next_norm_sq, 0.0)) / rhs_norm) if rhs_norm else 0.0
        residual_history.append(relative)
        if reference is not None:
            nrmse_history.append(nrmse_magnitude(image, reference, reference_mask))
        if not rule_fired and (relative < float(tol) or iterations == int(record_iteration)):
            kept = image.copy()
            kept_iteration = iterations
            kept_residual = relative
            hit = bool(relative < float(tol))
            rule_fired = True
        direction = residual + (next_norm_sq / residual_norm_sq) * direction
        residual_norm_sq = next_norm_sq
    info: Dict[str, object] = {
        "iterations_run": int(iterations),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "record_iteration": int(record_iteration),
        "recorded_iteration": int(kept_iteration),
        "recorded_relative_residual": float(kept_residual),
        "hit_tolerance": bool(hit),
        "relative_residual_history": residual_history,
        "final_relative_residual": float(residual_history[-1]),
    }
    if reference is not None:
        info["nrmse_magnitude_history"] = nrmse_history
        info["nrmse_argmin_iteration"] = int(np.argmin(np.asarray(nrmse_history, dtype=np.float64)))
    return kept, info


def waveform_sample_error(
    k_traj_adc: np.ndarray,
    trajectory: dict,
) -> Dict[str, float]:
    """Max |ADC k − ideal spoke| in cycles/m, over every sample of every spoke.

    ``k_traj_adc`` is pypulseq's ``(3, n_samples)`` array in spoke-major order,
    the same order as ``kx_per_m`` raveled C-order.
    """
    k = np.asarray(k_traj_adc, dtype=np.float64)
    ideal_x = np.asarray(trajectory["kx_per_m"], dtype=np.float64).ravel()
    ideal_y = np.asarray(trajectory["ky_per_m"], dtype=np.float64).ravel()
    if k.shape[1] != ideal_x.size:
        raise ValueError(
            f"ADC samples {k.shape[1]} do not match the ideal trajectory {ideal_x.size}"
        )
    err_x = np.abs(k[0] - ideal_x)
    err_y = np.abs(k[1] - ideal_y)
    return {
        "kx_err_per_m": float(np.max(err_x)),
        "ky_err_per_m": float(np.max(err_y)),
        "k_err_per_m": float(max(np.max(err_x), np.max(err_y))),
    }


def indices_for_preview(n_spokes: int) -> list[int]:
    """Four spokes: first, middle, quarter, and last. Same picks as the Cartesian figure."""
    n = int(n_spokes)
    if n < 1:
        raise ValueError("n_spokes must be >= 1")
    return [0, n // 2, n // 4, n - 1]
