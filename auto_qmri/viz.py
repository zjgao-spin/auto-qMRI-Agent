"""Demo figure generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _display_limits(ref: np.ndarray, mask: np.ndarray, title: str) -> tuple[float, float]:
    v = ref[mask > 0]
    if v.size == 0:
        return 0.0, 1.0
    if "MTsat" in title or "MTR" in title:
        vmax = float(np.percentile(v, 99))
        vmin = float(np.percentile(v, 1))
        if vmax <= vmin:
            vmax = max(vmax, vmin + 1e-6)
        return vmin, vmax
    vmax = float(np.percentile(v, 99))
    return 0.0, vmax


def save_map_comparison(
    out_path: Path,
    maps: list[tuple[np.ndarray, np.ndarray, str]],
    mask: np.ndarray,
    *,
    compare_mask: np.ndarray | None = None,
    compare_masks: list[np.ndarray] | None = None,
    error_clims: list[float | None] | None = None,
    figure_caption: str | None = None,
) -> None:
    """Each entry: (estimate, reference, title).

    ``compare_masks`` (per row) or ``compare_mask`` limits truth and error
    panels (mixed voxels blank). The fit panel uses the full brain ``mask``.
    """
    brain = mask > 0
    n = len(maps)
    if compare_masks is not None and len(compare_masks) != n:
        raise ValueError("compare_masks must match the number of map rows")
    if error_clims is not None and len(error_clims) != n:
        raise ValueError("error_clims must match the number of map rows")
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.8 * n), squeeze=False)
    for i, (est, ref, title) in enumerate(maps):
        if compare_masks is not None:
            row_compare = brain & np.asarray(compare_masks[i], dtype=bool)
        elif compare_mask is not None:
            row_compare = brain & np.asarray(compare_mask, dtype=bool)
        else:
            row_compare = brain
        lim_mask = row_compare
        vmin, vmax = _display_limits(ref, lim_mask, title)
        for j, (img, lbl) in enumerate([(ref, "truth"), (est, "fit"), (est - ref, "error")]):
            ax = axes[i, j]
            if j < 2:
                if j == 0:
                    show = np.where(row_compare, ref, np.nan)
                else:
                    show = np.where(brain, est, np.nan)
                im = ax.imshow(
                    show,
                    cmap="viridis",
                    vmin=vmin if "MTsat" in title or "MTR" in title else 0,
                    vmax=vmax,
                )
            else:
                err = np.where(row_compare, est - ref, np.nan)
                if error_clims is not None and error_clims[i] is not None:
                    lim = float(error_clims[i])
                else:
                    err_vals = err[np.isfinite(err)]
                    lim = float(np.nanmax(np.abs(err_vals))) if err_vals.size else 1e-12
                    lim = max(lim, 1e-12)
                im = ax.imshow(err, cmap="coolwarm", vmin=-lim, vmax=lim)
            ax.set_title(f"{title} {lbl}")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
    if figure_caption:
        fig.tight_layout(rect=(0, 0.05, 1, 0.98))
        fig.text(
            0.5,
            0.01,
            figure_caption,
            ha="center",
            va="bottom",
            fontsize=8,
            wrap=True,
        )
    else:
        fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_wta_boundary_diagnostic(
    out_path: Path,
    maps: list[tuple[np.ndarray, np.ndarray, str]],
    mixed_mask: np.ndarray,
    brain_mask: np.ndarray,
) -> None:
    """Fit minus WTA paint on mixed voxels only. Diagnostic, not official nmae."""
    mixed = (brain_mask > 0) & np.asarray(mixed_mask, dtype=bool)
    n = len(maps)
    fig, axes = plt.subplots(n, 1, figsize=(5, 2.4 * n), squeeze=False)
    for i, (est, wta, title) in enumerate(maps):
        ax = axes[i, 0]
        diag = np.where(mixed, est - wta, np.nan)
        lim = float(np.nanmax(np.abs(diag))) if np.any(mixed) else 1e-12
        lim = max(lim, 1e-12)
        im = ax.imshow(diag, cmap="coolwarm", vmin=-lim, vmax=lim)
        ax.set_title(f"{title} (mixed voxels vs WTA paint; diagnostic only)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Boundary diagnostic — not official recovery nmae", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_compartment_geometry(
    out_path: Path,
    single_mask: np.ndarray,
    mixed_mask: np.ndarray,
    brain_mask: np.ndarray,
) -> None:
    """1 = single-compartment, 2 = mixed, 0 = background (masked out)."""
    brain = brain_mask > 0
    single = np.asarray(single_mask, dtype=bool) & brain
    mixed = np.asarray(mixed_mask, dtype=bool) & brain
    geom = np.zeros(single.shape, dtype=np.float32)
    geom[single] = 1.0
    geom[mixed] = 2.0
    fig, ax = plt.subplots(figsize=(5, 4))
    show = np.where(brain, geom, np.nan)
    im = ax.imshow(show, cmap="viridis", vmin=0.5, vmax=2.5)
    ax.set_title("Compartments: 1 = single-channel, 2 = mixed")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, ticks=[1, 2])
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)