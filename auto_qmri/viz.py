"""Demo figure generation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator

# Mixed-voxel fill in truth/error panels only (#8E8E8E); not official nmae.
NOT_SCORED_GRAY = (142 / 255.0, 142 / 255.0, 142 / 255.0)
NOT_SCORED_GRAY_UINT8 = (142, 142, 142)
MAPS_FIGURE_CAPTION = (
    "Gray: not scored (mixed voxels). T1, T2, MTR, and MTsat truth and error are "
    "single-compartment only. PD and MTV use the full brain mask. The fit column is "
    "the full brain, including effective parameters at mixed voxels."
)
QMT_FIGURE_CAPTION = (
    "Official qMT nmae in metrics.json reports single-compartment white matter only "
    "(qMT_F_WM / qMT_kr_WM).\n"
    "Truth and error here use single-compartment voxels (including GM and CSF); "
    "mixed voxels are shown in gray and are not scored. CSF F and kr are weakly constrained.\n"
    "Error colorbars are scaled for WM/GM readability (F ±0.060; kr ±10 /s); "
    "CSF residuals may saturate."
)

_OFFICIAL_GRID_ROW_IN = 2.8
_LEGEND_RESERVE_IN = 0.48
_MAPS_CAPTION_RESERVE_IN = 0.52
_MAPS_COLORBAR_RESERVE_IN = 0.2
_OFFICIAL_MARGIN_TOP_FRAC = 1.0 - 0.9879308629918983
_OFFICIAL_MARGIN_BOTTOM_FRAC = 0.022982804232804237
_OFFICIAL_SUBPLOT_LEFT = 0.051913580246913595
_OFFICIAL_SUBPLOT_RIGHT = 0.94
_OFFICIAL_SUBPLOT_HSPACE = 0.18786330542621255
_OFFICIAL_SUBPLOT_WSPACE = 0.26730310262529866
_QMT_CAPTION_FRAC = 0.05
_QMT_MULTILINE_CAPTION_RESERVE_IN = 0.58
_QMT_CAPTION_LINE_STEP_IN = 0.155
_QMT_TOP_FRAC = 0.98
_OFFICIAL_SUBPLOT_RIGHT_QMT = 0.966111111111111
_COLORBAR_FRACTION = 0.042
_COLORBAR_PAD = 0.05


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


def _infer_layout_profile(
    n: int, maps: list[tuple[np.ndarray, np.ndarray, str]]
) -> Literal["maps", "qmt"]:
    if n == 3 and any("qMT F" in title for _, _, title in maps):
        return "qmt"
    return "maps"


def _figure_height(
    n: int,
    profile: Literal["maps", "qmt"],
    *,
    legend: bool,
    caption: bool,
) -> float:
    grid_h = _OFFICIAL_GRID_ROW_IN * n
    if profile == "qmt":
        grid_span = (_QMT_TOP_FRAC - _QMT_CAPTION_FRAC) * grid_h
        top_trim = (1.0 - _QMT_TOP_FRAC) * grid_h + (_LEGEND_RESERVE_IN if legend else 0.0)
        bottom_trim = (
            _QMT_MULTILINE_CAPTION_RESERVE_IN if caption else _QMT_CAPTION_FRAC * grid_h
        )
        return grid_span + top_trim + bottom_trim
    extra = 0.0
    if legend:
        extra += _LEGEND_RESERVE_IN
    if caption:
        extra += _MAPS_CAPTION_RESERVE_IN
    extra += _MAPS_COLORBAR_RESERVE_IN
    return grid_h + extra


def _apply_grid_margins(
    fig: plt.Figure,
    n: int,
    profile: Literal["maps", "qmt"],
    *,
    legend: bool,
    caption: bool,
) -> None:
    grid_h = _OFFICIAL_GRID_ROW_IN * n
    fig_h = _figure_height(n, profile, legend=legend, caption=caption)
    if profile == "qmt":
        fig_right = _OFFICIAL_SUBPLOT_RIGHT_QMT
        bottom_frac = (
            _QMT_MULTILINE_CAPTION_RESERVE_IN / fig_h
            if caption
            else _QMT_CAPTION_FRAC * grid_h / fig_h
        )
        top_trim = (1.0 - _QMT_TOP_FRAC) * grid_h + (_LEGEND_RESERVE_IN if legend else 0.0)
        top_frac = 1.0 - top_trim / fig_h
        fig.subplots_adjust(
            left=_OFFICIAL_SUBPLOT_LEFT,
            right=fig_right,
        )
        fig.tight_layout(rect=(0.0, bottom_frac, 1.0, top_frac))
        return
    else:
        fig_right = _OFFICIAL_SUBPLOT_RIGHT
        bottom_in = grid_h * _OFFICIAL_MARGIN_BOTTOM_FRAC
        top_in = grid_h * _OFFICIAL_MARGIN_TOP_FRAC
        if caption:
            bottom_in += _MAPS_CAPTION_RESERVE_IN
        if legend:
            top_in += _LEGEND_RESERVE_IN
        top_in += _MAPS_COLORBAR_RESERVE_IN
    fig.subplots_adjust(
        left=_OFFICIAL_SUBPLOT_LEFT,
        right=fig_right,
        bottom=bottom_in / fig_h,
        top=1.0 - top_in / fig_h,
        hspace=_OFFICIAL_SUBPLOT_HSPACE,
        wspace=_OFFICIAL_SUBPLOT_WSPACE,
    )


def _place_figure_caption(
    fig: plt.Figure,
    caption: str,
    profile: Literal["maps", "qmt"],
    fig_h: float,
) -> None:
    lines = [line.strip() for line in caption.strip().split("\n") if line.strip()]
    if not lines:
        return
    if profile == "qmt":
        step = _QMT_CAPTION_LINE_STEP_IN / fig_h
        margin = 0.004
        n = len(lines)
        for i, line in enumerate(lines):
            # Figure y=0 is bottom: lines[0] highest y (top of caption band).
            y = margin + (n - 1 - i) * step + step * 0.35
            fig.text(
                0.5,
                y,
                line,
                ha="center",
                va="bottom",
                fontsize=6.75,
            )
        return
    fig.text(
        0.5,
        (_MAPS_CAPTION_RESERVE_IN * 0.2) / fig_h,
        caption,
        ha="center",
        va="bottom",
        fontsize=8,
        wrap=True,
    )


def _minus(v: float) -> str:
    if v < 0:
        av = abs(v)
        if abs(av - round(av)) < 1e-6:
            return f"−{int(round(av))}"
        return f"−{av}"
    if abs(v) < 1e-12:
        return "0"
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return str(v)


def _fmt2(v: float) -> str:
    if v < 0:
        return f"−{abs(v):.2f}"
    return f"{v:.2f}"


def _sequential_tick_values(title: str, vmin: float, vmax: float) -> list[float]:
    if title.startswith("T1"):
        return [float(x) for x in np.arange(0.0, max(vmax, 4.0) + 0.01, 0.5)]
    if title.startswith("T2"):
        ticks = [float(x) for x in np.arange(0.0, float(vmax) + 0.001, 0.05)]
        return ticks
    if "MTR" in title:
        hi = max(float(vmax), 35.0)
        return [float(x) for x in np.arange(0.0, hi + 0.1, 5.0)]
    if "MTsat" in title:
        step = 0.25
        start = float(np.floor(float(vmin) / step) * step)
        return [float(x) for x in np.arange(start, float(vmax) + step * 0.1, step)]
    if title.startswith("qMT F"):
        step = 0.025
        return [float(x) for x in np.arange(0.0, float(vmax) + step * 0.1, step)]
    if "qMT kr" in title:
        hi = max(float(vmax), 25.0)
        return [float(x) for x in np.arange(0.0, hi + 0.1, 5.0)]
    if "Coil" in title:
        return [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    if title.startswith("PD"):
        return [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    if "MTV" in title:
        return [0.0, 0.1, 0.2, 0.3, 0.4]
    return []


def _sequential_tick_labels(title: str, ticks: list[float]) -> list[str]:
    if title.startswith("T1"):
        return [f"{v:.1f}" for v in ticks]
    if title.startswith("T2"):
        return [f"{v:.2f}" for v in ticks]
    if "MTR" in title:
        return [str(int(round(v))) for v in ticks]
    if "MTsat" in title:
        return [f"{v:.2f}" for v in ticks]
    if title.startswith("qMT F"):
        return [f"{v:.3f}" for v in ticks]
    if "qMT kr" in title:
        return [str(int(round(v))) for v in ticks]
    if "Coil" in title:
        return [f"{v:.1f}" for v in ticks]
    if title.startswith("PD"):
        return [f"{v:.1f}" for v in ticks]
    if "MTV" in title:
        return [f"{v:.1f}" for v in ticks]
    return [str(v) for v in ticks]


def _error_tick_values(title: str) -> list[float]:
    if title.startswith("T1"):
        return [-2.0, -1.0, 0.0, 1.0, 2.0]
    if title.startswith("T2"):
        return [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]
    if "MTR" in title:
        return [-1.0, -0.5, 0.0, 0.5, 1.0]
    if "MTsat" in title:
        return [-0.04, -0.02, 0.0, 0.02, 0.04]
    if title.startswith("qMT F"):
        return [-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06]
    if "qMT kr" in title:
        return [-10.0, -5.0, 0.0, 5.0, 10.0]
    if "Coil" in title:
        return [-0.4, -0.2, 0.0, 0.2, 0.4]
    if title.startswith("PD") or "MTV" in title:
        return [-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06]
    return [-1.0, 0.0, 1.0]


def _error_tick_labels(title: str, ticks: list[float]) -> list[str]:
    if title.startswith("T1"):
        labels = []
        for v in ticks:
            if v < 0:
                labels.append(f"−{int(abs(v))}")
            elif v == 0:
                labels.append("0")
            else:
                labels.append(str(int(v)))
        return labels
    if title.startswith("T2"):
        return [_fmt2(v) for v in ticks]
    if "MTR" in title:
        return [_fmt2(v) for v in ticks]
    if "MTsat" in title:
        return [_fmt2(v) for v in ticks]
    if title.startswith("qMT F") or title.startswith("PD") or "MTV" in title:
        return [_fmt2(v) for v in ticks]
    if "qMT kr" in title:
        return [_minus(v) for v in ticks]
    if "Coil" in title:
        return [f"{v:.1f}" for v in ticks]
    return [str(v) for v in ticks]


def _style_colorbar(cbar, title: str, *, vmin: float, vmax: float, error: bool, err_lim: float | None) -> None:
    del err_lim
    if error:
        ticks = _error_tick_values(title)
        labels = _error_tick_labels(title, ticks)
    else:
        ticks = _sequential_tick_values(title, vmin, vmax)
        labels = _sequential_tick_labels(title, ticks)
    cbar.ax.yaxis.set_major_locator(FixedLocator(ticks))
    cbar.ax.yaxis.set_major_formatter(FixedFormatter(labels))
    cbar.ax.tick_params(labelsize=8)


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
    profile = _infer_layout_profile(n, maps)
    not_scored_cmap = ListedColormap([NOT_SCORED_GRAY])
    show_not_scored_legend = False
    for i, (_est, _ref, _title) in enumerate(maps):
        if compare_masks is not None:
            row_compare = brain & np.asarray(compare_masks[i], dtype=bool)
        elif compare_mask is not None:
            row_compare = brain & np.asarray(compare_mask, dtype=bool)
        else:
            row_compare = brain
        if np.any(brain & ~row_compare):
            show_not_scored_legend = True
            break
    fig_h = _figure_height(n, profile, legend=show_not_scored_legend, caption=bool(caption))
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
            cbar = fig.colorbar(
                im,
                ax=ax,
                fraction=_COLORBAR_FRACTION,
                pad=_COLORBAR_PAD,
            )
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
    _apply_grid_margins(fig, n, profile, legend=show_not_scored_legend, caption=bool(caption))
    if caption:
        _place_figure_caption(fig, caption, profile, fig_h)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches=None)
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


# Backwards compat for tests importing _grid_figure_height
def _grid_figure_height(n: int, *, legend: bool, caption: bool) -> float:
    profile: Literal["maps", "qmt"] = "qmt" if n == 3 else "maps"
    return _figure_height(n, profile, legend=legend, caption=caption)


def _sequential_ticks(title: str, vmin: float, vmax: float) -> list[float] | None:
    ticks = _sequential_tick_values(title, vmin, vmax)
    return ticks or None