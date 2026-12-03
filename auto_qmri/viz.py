"""Demo figure generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator

# Mixed-voxel fill in truth/error panels only (#8E8E8E); not official nmae.
NOT_SCORED_GRAY = (142 / 255.0, 142 / 255.0, 142 / 255.0)
NOT_SCORED_GRAY_UINT8 = (142, 142, 142)
MAPS_FIGURE_CAPTION = (
    "Gray: not scored (mixed voxels). T1, T2, MTR, and MTsat truth and error are "
    "single-compartment only. PD and MTV use the full brain mask. The fit column is "
    "the full brain, including effective parameters at mixed voxels."
)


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


# Reserve inches for legend/caption so the 2.8*n-per-row grid keeps official geometry.
_LEGEND_RESERVE_IN = 0.48
_CAPTION_RESERVE_IN = 0.52
_OFFICIAL_MARGIN_TOP_FRAC = 1.0 - 0.9879308629918983
_OFFICIAL_MARGIN_BOTTOM_FRAC = 0.022982804232804237
_OFFICIAL_SUBPLOT_LEFT = 0.051913580246913595
_OFFICIAL_SUBPLOT_RIGHT = 0.966111111111111
_OFFICIAL_SUBPLOT_HSPACE = 0.18786330542621255
_OFFICIAL_SUBPLOT_WSPACE = 0.26730310262529866


def _grid_figure_height(n: int, *, legend: bool, caption: bool) -> float:
    grid_h = 2.8 * n
    extra = 0.0
    if legend:
        extra += _LEGEND_RESERVE_IN
    if caption:
        extra += _CAPTION_RESERVE_IN
    return grid_h + extra


def _apply_official_grid_margins(
    fig: plt.Figure,
    n: int,
    *,
    legend: bool,
    caption: bool,
) -> None:
    grid_h = 2.8 * n
    fig_h = _grid_figure_height(n, legend=legend, caption=caption)
    top_trim = grid_h * _OFFICIAL_MARGIN_TOP_FRAC + (_LEGEND_RESERVE_IN if legend else 0.0)
    bottom_trim = grid_h * _OFFICIAL_MARGIN_BOTTOM_FRAC + (_CAPTION_RESERVE_IN if caption else 0.0)
    if caption and not legend:
        # qMT on 849e244: caption only, tight_layout rect bottom=0.05 on grid height.
        bottom_trim = max(bottom_trim, 0.05 * grid_h)
    fig.subplots_adjust(
        left=_OFFICIAL_SUBPLOT_LEFT,
        right=_OFFICIAL_SUBPLOT_RIGHT,
        bottom=bottom_trim / fig_h,
        top=1.0 - top_trim / fig_h,
        hspace=_OFFICIAL_SUBPLOT_HSPACE,
        wspace=_OFFICIAL_SUBPLOT_WSPACE,
    )


def _format_tick(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    if abs(value) < 0.01 and abs(value - round(value, 3)) < 1e-6:
        return f"{value:.3f}"
    if abs(value) >= 1.0:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    if abs(value) >= 0.1:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _sequential_ticks(title: str, vmin: float, vmax: float) -> list[float] | None:
    if title.startswith("T1"):
        step = 0.5
        hi = max(float(vmax), 4.0)
        ticks = np.arange(0.0, hi + step * 0.25, step)
        return [float(t) for t in ticks]
    if title.startswith("T2"):
        step = 0.05
        ticks = np.arange(0.0, vmax + step * 0.25, step)
        return [float(t) for t in ticks]
    if "MTR" in title:
        vmax_tick = max(float(vmax), 35.0)
        ticks = np.arange(0.0, vmax_tick + 0.1, 5.0)
        return [float(t) for t in ticks]
    if "MTsat" in title:
        step = 0.25
        start = float(np.floor(vmin / step) * step)
        ticks = np.arange(start, float(vmax) + step * 0.25, step)
        return [float(t) for t in ticks]
    if title.startswith("qMT F"):
        step = 0.025
        ticks = np.arange(0.0, float(vmax) + step * 0.25, step)
        return [float(t) for t in ticks]
    if "qMT kr" in title:
        vmax_tick = max(float(vmax), 25.0)
        ticks = np.arange(0.0, vmax_tick + 0.1, 5.0)
        return [float(t) for t in ticks]
    if "Coil" in title:
        step = 0.2
        ticks = np.arange(0.0, float(vmax) + step * 0.25, step)
        return [float(t) for t in ticks]
    if title.startswith("PD"):
        step = 0.2
        ticks = np.arange(0.0, float(vmax) + step * 0.25, step)
        return [float(t) for t in ticks]
    if "MTV" in title:
        step = 0.1
        ticks = np.arange(0.0, float(vmax) + step * 0.25, step)
        return [float(t) for t in ticks]
    return None


def _error_ticks(title: str, lim: float) -> list[float]:
    if title.startswith("qMT F"):
        step = 0.02
        ticks = np.arange(-lim, lim + step * 0.25, step)
        return [float(t) for t in ticks]
    if "qMT kr" in title:
        return [-10.0, -5.0, 0.0, 5.0, 10.0]
    if title.startswith("T1"):
        step = 0.25
        ticks = np.arange(-lim, lim + step * 0.25, step)
        return [float(t) for t in ticks]
    if title.startswith("T2"):
        step = 0.01
        ticks = np.arange(-lim, lim + step * 0.25, step)
        return [float(t) for t in ticks]
    if "MTR" in title:
        step = 5.0
        ticks = np.arange(-lim, lim + step * 0.25, step)
        return [float(t) for t in ticks]
    if "MTsat" in title:
        step = 0.1
        ticks = np.arange(-lim, lim + step * 0.25, step)
        return [float(t) for t in ticks]
    if "Coil" in title:
        step = 0.1
        ticks = np.arange(-lim, lim + step * 0.25, step)
        return [float(t) for t in ticks]
    if title.startswith("PD") or "MTV" in title:
        step = 0.02
        ticks = np.arange(-lim, lim + step * 0.25, step)
        return [float(t) for t in ticks]
    return [float(-lim), 0.0, float(lim)]


def _style_colorbar(cbar, title: str, *, vmin: float, vmax: float, error: bool, err_lim: float | None) -> None:
    if error:
        lim = float(err_lim if err_lim is not None else 1.0)
        ticks = _error_ticks(title, lim)
        cbar.ax.yaxis.set_major_locator(FixedLocator(ticks))
    else:
        ticks = _sequential_ticks(title, vmin, vmax)
        if ticks is not None:
            cbar.ax.yaxis.set_major_locator(FixedLocator(ticks))
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: _format_tick(v)))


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
    panels paint brain-and-not-scored voxels #8E8E8E before scored colormap
    data. The fit panel uses the full brain ``mask``.
    """
    brain = mask > 0
    n = len(maps)
    if compare_masks is not None and len(compare_masks) != n:
        raise ValueError("compare_masks must match the number of map rows")
    if error_clims is not None and len(error_clims) != n:
        raise ValueError("error_clims must match the number of map rows")
    caption = figure_caption
    not_scored_cmap = ListedColormap([NOT_SCORED_GRAY])
    show_not_scored_legend = False
    for i, (est, ref, title) in enumerate(maps):
        if compare_masks is not None:
            row_compare = brain & np.asarray(compare_masks[i], dtype=bool)
        elif compare_mask is not None:
            row_compare = brain & np.asarray(compare_mask, dtype=bool)
        else:
            row_compare = brain
        if np.any(brain & ~row_compare):
            show_not_scored_legend = True
            break
    fig_h = _grid_figure_height(n, legend=show_not_scored_legend, caption=bool(caption))
    fig, axes = plt.subplots(n, 3, figsize=(9, fig_h), squeeze=False)
    for i, (est, ref, title) in enumerate(maps):
        if compare_masks is not None:
            row_compare = brain & np.asarray(compare_masks[i], dtype=bool)
        elif compare_mask is not None:
            row_compare = brain & np.asarray(compare_mask, dtype=bool)
        else:
            row_compare = brain
        not_scored = brain & ~row_compare
        lim_mask = row_compare
        vmin, vmax = _display_limits(ref, lim_mask, title)
        for j, (img, lbl) in enumerate([(ref, "truth"), (est, "fit"), (est - ref, "error")]):
            ax = axes[i, j]
            if j < 2:
                if j == 0:
                    if np.any(not_scored):
                        under = np.ma.masked_where(~not_scored, np.zeros(ref.shape))
                        ax.imshow(under, cmap=not_scored_cmap, vmin=0, vmax=1, interpolation="nearest")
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
                if np.any(not_scored):
                    under = np.ma.masked_where(~not_scored, np.zeros(ref.shape))
                    ax.imshow(under, cmap=not_scored_cmap, vmin=0, vmax=1, interpolation="nearest")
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
            row_vmin = vmin if "MTsat" in title or "MTR" in title else 0.0
            row_vmax = vmax
            err_lim = None
            if j == 2:
                if error_clims is not None and error_clims[i] is not None:
                    err_lim = float(error_clims[i])
                else:
                    err_vals = err[np.isfinite(err)]
                    err_lim = float(np.nanmax(np.abs(err_vals))) if err_vals.size else 1e-12
                    err_lim = max(err_lim, 1e-12)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046)
            _style_colorbar(
                cbar,
                title,
                vmin=row_vmin,
                vmax=row_vmax,
                error=j == 2,
                err_lim=err_lim,
            )
    if show_not_scored_legend:
        fig.legend(
            handles=[
                Patch(
                    facecolor=NOT_SCORED_GRAY,
                    edgecolor="0.45",
                    label="not scored (mixed voxels)",
                )
            ],
            loc="upper right",
            fontsize=7,
            framealpha=0.9,
        )
    _apply_official_grid_margins(fig, n, legend=show_not_scored_legend, caption=bool(caption))
    if caption:
        fig.text(
            0.5,
            (_CAPTION_RESERVE_IN * 0.18) / fig_h,
            caption,
            ha="center",
            va="bottom",
            fontsize=8,
            wrap=True,
        )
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