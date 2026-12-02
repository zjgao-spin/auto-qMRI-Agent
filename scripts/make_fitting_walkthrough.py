#!/usr/bin/env python3
"""Build a fitting walkthrough GIF from one real seed-42 BrainWeb run.

Frames are taken only from arrays of that run (contrast volumes and fitted
maps). Closed-form maps are shown as maps plus measured points and the model
curve at the fitted parameters. This script does not invent optimizer
iterates, does not photograph maps.png, and does not write the official
hero figures (demo_preview.gif, sequence_waveform.png, method_schematic.png,
demo_overview.png, metrics.json, or other already-committed official images).

Typical use, after a scratch demo run that did not replace official files:

  python scripts/run_demo.py --phantom brain --seed 42 --out /tmp/aqmri-fitting-src --qmt-step 1
  # contrast volumes must be saved from that same synthesize() call
  python scripts/make_fitting_walkthrough.py --scratch /tmp/aqmri-fitting-src

The script refuses to render unless stats in the scratch metrics.json match
the committed docs/demo_outputs/metrics.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Pillow is required to build the walkthrough: pip install pillow")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_qmri.brainweb_phantom import build_digital_brain_phantom
from auto_qmri.qmrlab.qmt_spgr import T2F_DEFAULT, T2R_DEFAULT
from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve
from auto_qmri.qmrlab.t2_relaxometry import fit_t2_mese
from auto_qmri.qmrlab.vfa_t1 import fit_vfa_t1

# ---------------------------------------------------------------------------
# Canvas and typography (English, DejaVu Sans, same family as the official
# preview GIF). Layout is constant across frames.
# ---------------------------------------------------------------------------
CANVAS_W = 1280
CANVAS_H = 920
MARGIN_X = 28
MARGIN_Y = 18
BG = (255, 255, 255)
INK = (22, 22, 22)
MUTED = (70, 70, 70)
RULE = (214, 214, 214)
N_COLORS = 256

# Tissue marker colours, chosen to remain visible on viridis maps.
TISSUE_LABEL = {"WM": 2, "GM": 1, "CSF": 3}
TISSUE_ORDER = ("WM", "GM", "CSF")
TISSUE_COLOR = {
    "WM": (200, 70, 30),
    "GM": (20, 130, 90),
    "CSF": (30, 80, 190),
}
TISSUE_COLOR_HEX = {"WM": "#C8461E", "GM": "#14825A", "CSF": "#1E50BE"}

OFFICIAL_HERO = (
    "demo_preview.gif",
    "sequence_waveform.png",
    "method_schematic.png",
    "demo_overview.png",
    "metrics.json",
)

FOOTER_COMMON = (
    "Educational digital phantom. BrainWeb subject 04, axial z = 182, seed 42. "
    "Not a clinical diagnostic tool. Not in-vivo or scanner validation. "
    "The circular WM/GM/CSF disk is not this object."
)
FOOTER_T1T2 = (
    "Bright ventricles are design contrast (CSF T1 = 4.0 s, T2 ≈ 0.33 s), "
    "the opposite of T1-weighted anatomy."
)
FOOTER_QMT = (
    "R1r is fixed equal to the VFA R1f. Residual white-matter kr bias is about +0.56 s⁻¹."
)
QMT_CSF_NOTE = (
    "At the CSF centroid voxel, fitted F is near the lower bound (0.0001), so kr is "
    "weakly constrained (fit 27.70 s⁻¹; design value 0). This point was not moved "
    "after residuals were inspected."
)

# Hundredths of a second would be the GIF unit; Pillow takes milliseconds.
DUR_MAP_MS = 2500
DUR_CURVE_MS = 3500
DUR_QMT_CURVE_MS = 4000
DUR_METRICS_MS = 4500
DUR_GRID_MS = 3000


def _font_path(bold: bool) -> Path:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu") / filename,
        Path("/usr/share/fonts/dejavu") / filename,
        Path("/usr/local/share/fonts/dejavu") / filename,
    ]
    try:
        import matplotlib
    except ImportError:
        matplotlib = None
    if matplotlib is not None:
        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / filename)
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit(
        f"Could not find {filename}. Install DejaVu Sans so the typography is deterministic."
    )


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    regular = str(_font_path(False))
    bold = str(_font_path(True))
    return {
        "title": ImageFont.truetype(bold, 22),
        "caption": ImageFont.truetype(regular, 16),
        "body": ImageFont.truetype(regular, 14),
        "small": ImageFont.truetype(regular, 12),
        "tiny": ImageFont.truetype(regular, 11),
        "chip": ImageFont.truetype(bold, 13),
        "footer": ImageFont.truetype(regular, 13),
        "table": ImageFont.truetype(regular, 15),
        "table_b": ImageFont.truetype(bold, 15),
        "metric": ImageFont.truetype(bold, 16),
    }


def _line_step(font: ImageFont.FreeTypeFont) -> int:
    ascent, descent = font.getmetrics()
    return ascent + descent + 4


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if font.getlength(trial) <= max_width:
            current = trial
            continue
        if not current:
            raise SystemExit(f"Word does not fit the canvas: {word}")
        lines.append(current)
        current = word
    if current:
        lines.append(current)
    return lines


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# README typography for the end-frame metrics (same rounding as the public README)
# ---------------------------------------------------------------------------
_SUPER = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")


def _fmt_nmae(value: float) -> str:
    return f"{value:.4f}"


def _fmt_r2(value: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "undefined"
    return f"{value:.4f}"


def _fmt_sci(value: float, sig: int = 2) -> str:
    sign = "+" if value >= 0 else "−"
    ax = abs(float(value))
    if ax == 0:
        return f"{sign}0"
    exp = int(math.floor(math.log10(ax)))
    mant = ax / (10 ** exp)
    mant = round(mant, sig - 1)
    if mant >= 10:
        mant /= 10
        exp += 1
    return f"{sign}{mant:.{sig - 1}f}×10{str(exp).translate(_SUPER)}"


def _fmt_fixed(value: float, decimals: int) -> str:
    sign = "+" if value >= 0 else "−"
    return f"{sign}{abs(value):.{decimals}f}"


def format_bias(key: str, value: float) -> str:
    if key == "T1":
        return _fmt_fixed(value, 5) + " s"
    if key == "T2":
        return _fmt_sci(value, 2) + " s"
    if key == "PD":
        return _fmt_fixed(value, 4)
    if key == "MTR":
        return _fmt_fixed(value, 5)
    if key == "MTsat":
        return _fmt_sci(value, 2)
    if key == "MTV":
        return _fmt_fixed(value, 4)
    if key == "qMT_F_WM":
        return _fmt_fixed(value, 4)
    if key == "qMT_kr_WM":
        return _fmt_fixed(value, 3) + " s⁻¹"
    return _fmt_fixed(value, 4)


ROW_LABELS = (
    ("T1", "T1"),
    ("T2", "T2"),
    ("PD", "PD"),
    ("MTR", "MTR"),
    ("MTsat", "MTsat"),
    ("MTV", "MTV"),
    ("qMT_F_WM", "qMT F (WM)"),
    ("qMT_kr_WM", "qMT kr (WM)"),
)

# Typography check against the committed README rounding for the seed-42 JSON.
EXPECTED_README_ROWS = {
    "T1": ("0.0090", "+0.00035 s", "0.9980"),
    "T2": ("0.0110", "+9.3×10⁻⁵ s", "0.9904"),
    "PD": ("0.0128", "+0.0070", "0.9932"),
    "MTR": ("0.0059", "−0.00088", "0.9975"),
    "MTsat": ("0.0077", "+1.9×10⁻⁵", "0.9996"),
    "MTV": ("0.0231", "−0.0071", "0.9886"),
    "qMT_F_WM": ("0.0233", "−0.0023", "undefined"),
    "qMT_kr_WM": ("0.0518", "+0.556 s⁻¹", "undefined"),
}


def metrics_rows(stats: dict) -> list[tuple[str, str, str, str]]:
    rows = []
    for key, label in ROW_LABELS:
        item = stats[key]
        rows.append(
            (
                label,
                _fmt_nmae(item["nmae"]),
                format_bias(key, item["bias"]),
                _fmt_r2(item["r2"]),
            )
        )
    return rows


def assert_readme_typography(stats: dict) -> None:
    rows = {key: (_fmt_nmae(stats[key]["nmae"]), format_bias(key, stats[key]["bias"]), _fmt_r2(stats[key]["r2"])) for key, _ in ROW_LABELS}
    if rows != EXPECTED_README_ROWS:
        raise SystemExit(f"Metrics typography does not match the README rounding:\n{rows}")



def _nan_eq(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def compare_stats(official: dict, scratch: dict) -> list[str]:
    diffs: list[str] = []
    for key, official_item in official["stats"].items():
        if key not in scratch["stats"]:
            diffs.append(f"missing stats key in scratch: {key}")
            continue
        scratch_item = scratch["stats"][key]
        for metric, official_value in official_item.items():
            scratch_value = scratch_item.get(metric)
            if not _nan_eq(official_value, scratch_value):
                diffs.append(f"stats.{key}.{metric}: official={official_value!r} scratch={scratch_value!r}")
    return diffs


def choose_voxels(labels: np.ndarray, mask: np.ndarray) -> dict[str, dict]:
    """Masked voxel of each tissue closest to that tissue's centroid.

    Coordinates are recorded once and never moved after residuals are seen.
    """
    out: dict[str, dict] = {}
    for name, lab in TISSUE_LABEL.items():
        sel = (labels == lab) & (mask > 0)
        if not np.any(sel):
            raise SystemExit(f"No masked voxels for tissue {name}")
        ys, xs = np.nonzero(sel)
        cy = float(ys.mean())
        cx = float(xs.mean())
        k = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        row, col = int(ys[k]), int(xs[k])
        out[name] = {
            "row": row,
            "col": col,
            "centroid_row": cy,
            "centroid_col": cx,
            "distance_to_centroid": float(np.hypot(row - cy, col - cx)),
        }
    return out


def window_from_finished(arr: np.ndarray, mask: np.ndarray, kind: str) -> tuple[float, float]:
    v = np.asarray(arr, dtype=np.float64)[mask > 0]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    if kind in {"MTR", "MTsat"}:
        vmin = float(np.percentile(v, 1))
        vmax = float(np.percentile(v, 99))
        if vmax <= vmin:
            vmax = vmin + 1e-6
        return vmin, vmax
    vmax = float(np.percentile(v, 99))
    if vmax <= 0:
        vmax = 1.0
    return 0.0, vmax


def window_from_stack(stack: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """One fixed window for a contrast family (all flip angles or all echoes)."""
    active = mask > 0
    if stack.ndim == 2:
        vals = stack[active]
    else:
        vals = stack[active, ...].reshape(-1)
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    vmax = float(np.percentile(vals, 99))
    if vmax <= 0:
        vmax = 1.0
    return 0.0, vmax


def spgr_curve(flip_deg: np.ndarray, tr: float, t1: float, m0: float) -> np.ndarray:
    fa = np.deg2rad(np.asarray(flip_deg, dtype=np.float64))
    t1 = max(float(t1), 1e-6)
    e = np.exp(-tr / t1)
    return m0 * np.sin(fa) * (1.0 - e) / (1.0 - e * np.cos(fa))


def t2_s0_from_echoes(echoes: np.ndarray, te: np.ndarray) -> tuple[float, float]:
    """Log-linear T2 and S0, the same closed-form fit as fit_t2_mese."""
    s = np.asarray(echoes, dtype=np.float64)
    te_v = np.asarray(te, dtype=np.float64)
    if np.any(s <= 0):
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(te_v, np.log(s), 1)
    if slope >= 0:
        return float("nan"), float("nan")
    return float(-1.0 / slope), float(np.exp(intercept))


def qmt_scaled_curve(
    data: np.ndarray,
    f: float,
    kr: float,
    r1f: float,
    angles: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    if not np.isfinite(f) or not np.isfinite(kr) or r1f <= 0:
        return np.full(np.asarray(data).shape, np.nan, dtype=np.float64)
    pred = spgr_srp_curve(
        float(f), float(kr), float(r1f), float(r1f), T2F_DEFAULT, T2R_DEFAULT, angles, offsets
    )
    data = np.asarray(data, dtype=np.float64)
    denom = float(np.dot(pred, pred))
    scale = float(np.dot(pred, data)) / max(denom, 1e-18)
    if not np.isfinite(scale) or scale <= 0:
        scale = 1e-6
    return scale * pred


def colorize(
    arr: np.ndarray,
    mask: np.ndarray,
    vmin: float,
    vmax: float,
    cmap_name: str = "viridis",
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import colormaps

    data = np.asarray(arr, dtype=np.float64)
    span = max(vmax - vmin, 1e-12)
    norm = np.clip((data - vmin) / span, 0.0, 1.0)
    rgb = (colormaps[cmap_name](norm)[..., :3] * 255.0).astype(np.uint8)
    rgb[mask <= 0] = 255
    rgb[~np.isfinite(data)] = 255
    return rgb


def colorize_error(err: np.ndarray, mask: np.ndarray, clim: float) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import colormaps

    data = np.asarray(err, dtype=np.float64)
    clim = max(float(clim), 1e-12)
    norm = np.clip((data + clim) / (2.0 * clim), 0.0, 1.0)
    rgb = (colormaps["coolwarm"](norm)[..., :3] * 255.0).astype(np.uint8)
    rgb[mask <= 0] = 255
    rgb[~np.isfinite(data)] = 255
    return rgb


def nearest_letterbox(
    rgb: np.ndarray, dest_w: int, dest_h: int
) -> tuple[Image.Image, float, int, int]:
    """Nearest-neighbour scale into a letterboxed slot. No smoothing."""
    ny, nx = rgb.shape[:2]
    scale = min(dest_w / nx, dest_h / ny)
    w = max(1, int(round(nx * scale)))
    h = max(1, int(round(ny * scale)))
    im = Image.fromarray(rgb, mode="RGB").resize((w, h), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (dest_w, dest_h), BG)
    ox = (dest_w - w) // 2
    oy = (dest_h - h) // 2
    canvas.paste(im, (ox, oy))
    return canvas, scale, ox, oy


def voxel_to_slot(row: int, col: int, scale: float, ox: int, oy: int) -> tuple[int, int]:
    return int(round(ox + (col + 0.5) * scale)), int(round(oy + (row + 0.5) * scale))


def draw_markers(
    image: Image.Image,
    voxels: dict[str, dict],
    scale: float,
    ox: int,
    oy: int,
    radius: int | None = None,
) -> None:
    draw = ImageDraw.Draw(image)
    if radius is None:
        radius = max(3, int(round(max(scale * 1.2, 3))))
    for name in TISSUE_ORDER:
        v = voxels[name]
        x, y = voxel_to_slot(v["row"], v["col"], scale, ox, oy)
        color = TISSUE_COLOR[name]
        # Hollow box plus a centre dot, so nearby centroid voxels stay distinct.
        draw.rectangle([x - radius, y - radius, x + radius, y + radius], outline=color, width=2)
        draw.ellipse([x - 1, y - 1, x + 1, y + 1], fill=color)


def draw_zoom_inset(
    image: Image.Image,
    rgb: np.ndarray,
    voxels: dict[str, dict],
    mask: np.ndarray,
    fonts: dict[str, ImageFont.FreeTypeFont],
    box: tuple[int, int, int, int],
) -> None:
    """Nearest-neighbour crop around the three centroid voxels (they sit close)."""
    rows = [voxels[n]["row"] for n in TISSUE_ORDER]
    cols = [voxels[n]["col"] for n in TISSUE_ORDER]
    margin = 16
    r0 = max(0, min(rows) - margin)
    r1 = min(rgb.shape[0], max(rows) + margin + 1)
    c0 = max(0, min(cols) - margin)
    c1 = min(rgb.shape[1], max(cols) + margin + 1)
    crop = rgb[r0:r1, c0:c1]
    x0, y0, x1, y1 = box
    slot_w, slot_h = x1 - x0, y1 - y0
    zoom, scale, ox, oy = nearest_letterbox(crop, slot_w, slot_h)
    # Markers in crop coordinates.
    crop_voxels = {
        n: {"row": voxels[n]["row"] - r0, "col": voxels[n]["col"] - c0} for n in TISSUE_ORDER
    }
    draw_markers(zoom, crop_voxels, scale, ox, oy, radius=max(4, int(round(scale * 1.4))))
    image.paste(zoom, (x0, y0))
    draw = ImageDraw.Draw(image)
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=INK, width=1)
    draw.text((x0 + 4, y0 + 3), "Zoom", font=fonts["tiny"], fill=INK)


def colorbar_strip(
    height: int,
    width: int,
    vmin: float,
    vmax: float,
    cmap_name: str,
    fonts: dict[str, ImageFont.FreeTypeFont],
    unit: str,
    diverging: bool = False,
) -> Image.Image:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import colormaps

    bar_w = max(8, width // 4)
    pad_l = 2
    grad = np.linspace(1.0, 0.0, height, dtype=np.float64)[:, None]
    if diverging:
        rgb = (colormaps["coolwarm"](grad)[..., :3] * 255.0).astype(np.uint8)
    else:
        rgb = (colormaps[cmap_name](grad)[..., :3] * 255.0).astype(np.uint8)
    rgb = np.repeat(rgb, bar_w, axis=1)
    strip = Image.new("RGB", (width, height), BG)
    strip.paste(Image.fromarray(rgb, mode="RGB"), (pad_l, 0))
    draw = ImageDraw.Draw(strip)
    tx = pad_l + bar_w + 4
    draw.text((tx, 0), _short_tick(vmax), font=fonts["tiny"], fill=INK, anchor="lt")
    draw.text((tx, height // 2), unit, font=fonts["tiny"], fill=MUTED, anchor="lm")
    draw.text((tx, height - 1), _short_tick(vmin), font=fonts["tiny"], fill=INK, anchor="lb")
    return strip


def _short_tick(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    if abs(value) >= 0.1:
        return f"{value:.2f}"
    return f"{value:.3f}"



def _mpl_setup() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#222222",
            "text.color": "#161616",
            "axes.labelcolor": "#161616",
            "xtick.color": "#161616",
            "ytick.color": "#161616",
        }
    )


def render_curve_stack(
    width: int,
    height: int,
    panels: list[dict],
) -> Image.Image:
    """Three stacked measured-point + fitted-curve plots, fixed size."""
    _mpl_setup()
    import matplotlib.pyplot as plt

    dpi = 100
    fig_w = width / dpi
    fig_h = height / dpi
    fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), dpi=dpi)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.96, bottom=0.08, hspace=0.45)
    for ax, panel in zip(axes, panels):
        color = panel["color"]
        title = panel["title"]
        ax.set_title(title, loc="left", pad=2)
        if panel.get("x_design") is not None and panel.get("y_design") is not None:
            ax.plot(
                panel["x_design"],
                panel["y_design"],
                linestyle="--",
                color="#888888",
                linewidth=1.0,
                label="design",
                zorder=2,
            )
        if panel.get("x_model") is not None and panel.get("y_model") is not None:
            ax.plot(
                panel["x_model"],
                panel["y_model"],
                color=color,
                linewidth=1.6,
                label="fit",
                zorder=3,
            )
        ax.plot(
            panel["x_meas"],
            panel["y_meas"],
            linestyle="none",
            marker=panel.get("marker", "o"),
            markersize=6,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.6,
            label=panel.get("meas_label", "measured"),
            zorder=4,
        )
        if panel.get("extra_lines"):
            for series in panel["extra_lines"]:
                ax.plot(
                    series["x"],
                    series["y"],
                    color=series.get("color", color),
                    linewidth=series.get("linewidth", 1.4),
                    linestyle=series.get("linestyle", "-"),
                    label=series.get("label"),
                    zorder=3,
                )
        if panel.get("extra_series"):
            for series in panel["extra_series"]:
                ax.plot(
                    series["x"],
                    series["y"],
                    linestyle="none",
                    marker=series.get("marker", "s"),
                    markersize=6,
                    markerfacecolor="white",
                    markeredgecolor=series.get("color", color),
                    markeredgewidth=1.4,
                    label=series.get("label"),
                    zorder=4,
                )
        if panel.get("x_highlight") is not None:
            ax.plot(
                panel["x_highlight"],
                panel["y_highlight"],
                linestyle="none",
                marker="o",
                markersize=9,
                markerfacecolor=color,
                markeredgecolor=color,
                zorder=5,
            )
        ax.set_xlim(panel["xlim"])
        ax.set_ylim(panel["ylim"])
        ax.set_ylabel(panel.get("ylabel", ""))
        ax.grid(True, color="#e6e6e6", linewidth=0.6)
        if panel is panels[-1]:
            ax.set_xlabel(panel.get("xlabel", ""))
        if panel.get("xscale"):
            ax.set_xscale(panel["xscale"])
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", frameon=False, borderpad=0.2)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    im = Image.fromarray(buf, mode="RGB")
    if im.size != (width, height):
        # Should already match; fall back to a box resize of the plot only.
        canvas = Image.new("RGB", (width, height), BG)
        canvas.paste(im, (0, 0))
        return canvas.crop((0, 0, width, height))
    return im


def paste_labeled_slice(
    dest: Image.Image,
    rgb: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    fonts: dict[str, ImageFont.FreeTypeFont],
    voxels: dict[str, dict] | None,
    colorbar: tuple | None = None,
    draw_inset: bool = False,
    mask: np.ndarray | None = None,
) -> None:
    """Place a nearest-neighbour slice with a colorbar only as tall as the image.

    ``colorbar`` is (vmin, vmax, unit, diverging, cmap_name), drawn at the
    final image height so tick labels are not scaled.
    """
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(dest)
    cap_h = _line_step(fonts["small"])
    draw.text((x0 + 2, y0), label, font=fonts["small"], fill=INK, anchor="lt")
    img_top = y0 + cap_h + 2
    img_box_w = x1 - x0
    img_box_h = y1 - img_top - 4
    if img_box_w < 8 or img_box_h < 8:
        return
    ny, nx = rgb.shape[:2]
    cb_w = 58 if colorbar is not None else 0
    gap = 4 if colorbar is not None else 0
    scale = min((img_box_w - cb_w - gap) / nx, img_box_h / ny)
    w = max(1, int(round(nx * scale)))
    h = max(1, int(round(ny * scale)))
    im = Image.fromarray(rgb, mode="RGB").resize((w, h), Image.Resampling.NEAREST)
    group_w = w + gap + cb_w
    ox = x0 + max(0, (img_box_w - group_w) // 2)
    oy = img_top + max(0, (img_box_h - h) // 2)
    dest.paste(im, (ox, oy))
    if voxels is not None:
        draw_markers(dest, voxels, scale, ox, oy)
    if colorbar is not None:
        vmin, vmax, unit, diverging, cmap_name = colorbar
        cb = colorbar_strip(h, cb_w, vmin, vmax, cmap_name, fonts, unit, diverging=diverging)
        dest.paste(cb, (ox + w + gap, oy))
    if draw_inset and voxels is not None and mask is not None:
        inset = min(max(96, w // 3), w - 8, h - 8)
        if inset >= 72:
            ix0 = ox + 4
            iy0 = oy + h - inset - 4
            draw_zoom_inset(dest, rgb, voxels, mask, fonts, (ix0, iy0, ix0 + inset, iy0 + inset))


def compose_canvas(
    fonts: dict[str, ImageFont.FreeTypeFont],
    title: str,
    caption: str,
    footer: str,
    left: Image.Image,
    right: Image.Image,
) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), BG)
    draw = ImageDraw.Draw(canvas)
    content_w = CANVAS_W - 2 * MARGIN_X
    y = MARGIN_Y
    title_lines = _wrap(title, fonts["title"], content_w)
    for line in title_lines:
        draw.text((MARGIN_X, y), line, font=fonts["title"], fill=INK, anchor="lt")
        y += _line_step(fonts["title"])
    y += 2
    cap_lines = _wrap(caption, fonts["caption"], content_w)
    for line in cap_lines:
        draw.text((MARGIN_X, y), line, font=fonts["caption"], fill=INK, anchor="lt")
        y += _line_step(fonts["caption"])
    y += 6
    draw.line([(MARGIN_X, y), (CANVAS_W - MARGIN_X, y)], fill=RULE, width=1)
    y += 8
    # Footer reserved at the bottom.
    footer_lines = _wrap(footer, fonts["footer"], content_w)
    footer_h = _line_step(fonts["footer"]) * len(footer_lines) + 8
    body_bottom = CANVAS_H - MARGIN_Y - footer_h
    body_h = body_bottom - y
    # Left ~54%, right the rest, gap 16.
    gap = 16
    left_w = int(content_w * 0.54)
    right_w = content_w - left_w - gap
    # Both panels are pre-rendered to the exact body size.
    if left.size != (left_w, body_h):
        slot = Image.new("RGB", (left_w, body_h), BG)
        slot.paste(left, (0, 0))
        left = slot.crop((0, 0, left_w, body_h))
    if right.size != (right_w, body_h):
        slot = Image.new("RGB", (right_w, body_h), BG)
        slot.paste(right, (0, 0))
        right = slot.crop((0, 0, right_w, body_h))
    canvas.paste(left, (MARGIN_X, y))
    canvas.paste(right, (MARGIN_X + left_w + gap, y))
    fy = body_bottom + 6
    draw.line([(MARGIN_X, body_bottom), (CANVAS_W - MARGIN_X, body_bottom)], fill=RULE, width=1)
    for line in footer_lines:
        draw.text((MARGIN_X, fy), line, font=fonts["footer"], fill=MUTED, anchor="lt")
        fy += _line_step(fonts["footer"])
    return canvas


def layout_sizes(fonts: dict[str, ImageFont.FreeTypeFont], title: str, caption: str, footer: str) -> tuple[int, int, int, int]:
    """Return (left_w, right_w, body_h, body_y) for the shared layout."""
    content_w = CANVAS_W - 2 * MARGIN_X
    y = MARGIN_Y
    y += _line_step(fonts["title"]) * len(_wrap(title, fonts["title"], content_w))
    y += 2
    y += _line_step(fonts["caption"]) * len(_wrap(caption, fonts["caption"], content_w))
    y += 6 + 1 + 8
    footer_lines = _wrap(footer, fonts["footer"], content_w)
    footer_h = _line_step(fonts["footer"]) * len(footer_lines) + 8
    body_bottom = CANVAS_H - MARGIN_Y - footer_h
    body_h = body_bottom - y
    gap = 16
    left_w = int(content_w * 0.54)
    right_w = content_w - left_w - gap
    return left_w, right_w, body_h, y


# Use a conservative header/footer reservation so every frame shares one body size
# even if titles wrap to a different number of lines.
def reserved_body(fonts: dict[str, ImageFont.FreeTypeFont]) -> tuple[int, int, int]:
    content_w = CANVAS_W - 2 * MARGIN_X
    # Budget: 2 title lines, 3 caption lines, 3 footer lines.
    header_h = (
        MARGIN_Y
        + _line_step(fonts["title"]) * 2
        + 2
        + _line_step(fonts["caption"]) * 3
        + 6
        + 1
        + 8
    )
    footer_h = _line_step(fonts["footer"]) * 3 + 14 + MARGIN_Y
    body_h = CANVAS_H - header_h - footer_h
    gap = 16
    left_w = int(content_w * 0.54)
    right_w = content_w - left_w - gap
    return left_w, right_w, body_h



def compose_fixed(
    fonts: dict[str, ImageFont.FreeTypeFont],
    title: str,
    caption: str,
    footer: str,
    left: Image.Image,
    right: Image.Image,
    left_w: int,
    right_w: int,
    body_h: int,
) -> Image.Image:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), BG)
    draw = ImageDraw.Draw(canvas)
    content_w = CANVAS_W - 2 * MARGIN_X
    y = MARGIN_Y
    for line in _wrap(title, fonts["title"], content_w)[:2]:
        draw.text((MARGIN_X, y), line, font=fonts["title"], fill=INK, anchor="lt")
        y += _line_step(fonts["title"])
    # Keep the caption start on a fixed row (always after two title slots).
    y = MARGIN_Y + _line_step(fonts["title"]) * 2 + 2
    for line in _wrap(caption, fonts["caption"], content_w)[:3]:
        draw.text((MARGIN_X, y), line, font=fonts["caption"], fill=INK, anchor="lt")
        y += _line_step(fonts["caption"])
    y = MARGIN_Y + _line_step(fonts["title"]) * 2 + 2 + _line_step(fonts["caption"]) * 3 + 6
    draw.line([(MARGIN_X, y), (CANVAS_W - MARGIN_X, y)], fill=RULE, width=1)
    y += 8
    if left.size != (left_w, body_h):
        slot = Image.new("RGB", (left_w, body_h), BG)
        slot.paste(left, (0, 0))
        left = slot.crop((0, 0, left_w, body_h))
    if right.size != (right_w, body_h):
        slot = Image.new("RGB", (right_w, body_h), BG)
        slot.paste(right, (0, 0))
        right = slot.crop((0, 0, right_w, body_h))
    canvas.paste(left, (MARGIN_X, y))
    canvas.paste(right, (MARGIN_X + left_w + 16, y))
    body_bottom = y + body_h
    draw.line([(MARGIN_X, body_bottom), (CANVAS_W - MARGIN_X, body_bottom)], fill=RULE, width=1)
    fy = body_bottom + 8
    for line in _wrap(footer, fonts["footer"], content_w)[:3]:
        draw.text((MARGIN_X, fy), line, font=fonts["footer"], fill=MUTED, anchor="lt")
        fy += _line_step(fonts["footer"])
    return canvas


def blank_panel(width: int, height: int) -> Image.Image:
    return Image.new("RGB", (width, height), BG)


def left_single(
    rgb: np.ndarray,
    label: str,
    unit: str,
    vmin: float,
    vmax: float,
    fonts: dict,
    voxels: dict,
    mask: np.ndarray,
    width: int,
    height: int,
    cmap: str = "viridis",
    diverging: bool = False,
    inset: bool = True,
) -> Image.Image:
    panel = blank_panel(width, height)
    cb = (vmin, vmax, unit, diverging, "coolwarm" if diverging else cmap)
    paste_labeled_slice(
        panel, rgb, (0, 0, width, height), label, fonts, voxels, cb, draw_inset=inset, mask=mask
    )
    return panel


def left_grid(
    items: list[tuple[np.ndarray, str, tuple[float, float], str, bool]],
    fonts: dict,
    voxels: dict,
    mask: np.ndarray,
    width: int,
    height: int,
    inset_on: int = 0,
) -> Image.Image:
    """items: (rgb or (arr,cmap,diverging), label, (vmin,vmax), unit, diverging) — we pass ready rgb."""
    panel = blank_panel(width, height)
    n = len(items)
    if n <= 3:
        cols, rows = n, 1
    elif n == 4:
        cols, rows = 2, 2
    else:
        cols, rows = 3, int(math.ceil(n / 3))
    gap = 6
    cell_w = (width - gap * (cols - 1)) // cols
    cell_h = (height - gap * (rows - 1)) // rows
    for i, item in enumerate(items):
        rgb, label, (vmin, vmax), unit, diverging = item
        r, c = divmod(i, cols) if rows > 1 else (0, i)
        if n <= 3:
            r, c = 0, i
        x0 = c * (cell_w + gap)
        y0 = r * (cell_h + gap)
        cb = (vmin, vmax, unit, diverging, "coolwarm" if diverging else "viridis")
        paste_labeled_slice(
            panel,
            rgb,
            (x0, y0, x0 + cell_w, y0 + cell_h),
            label,
            fonts,
            voxels,
            cb,
            draw_inset=(i == inset_on),
            mask=mask,
        )
    return panel



def load_run(scratch: Path, official_metrics: Path, phantom) -> dict:
    metrics_path = scratch / "metrics.json"
    maps_path = scratch / "fitted_maps.npz"
    contrasts_path = scratch / "contrasts.npz"
    for path in (metrics_path, maps_path, contrasts_path):
        if not path.is_file():
            raise SystemExit(
                f"Missing {path}. Run the seed-42 BrainWeb demo into --scratch and "
                "save contrast volumes from that same synthesize() call "
                "(VFA, MESE, PDw, T1w, MTon, MToff, qMTdata)."
            )
    official = load_json(official_metrics)
    scratch_metrics = load_json(metrics_path)
    diffs = compare_stats(official, scratch_metrics)
    if diffs:
        raise SystemExit(
            "Scratch metrics.stats do not match the committed official metrics.json. "
            "Not rendering.\n" + "\n".join(diffs)
        )
    assert_readme_typography(official["stats"])

    contrasts = np.load(contrasts_path)
    fitted = np.load(maps_path)
    mask = np.asarray(fitted["mask"])
    if mask.shape != (phantom.ny, phantom.nx):
        raise SystemExit(f"Mask shape {mask.shape} does not match phantom {(phantom.ny, phantom.nx)}")

    t1_chk, m0 = fit_vfa_t1(
        contrasts["VFA"], contrasts["VFA_FA"], float(contrasts["VFA_TR"]), mask=mask
    )
    t2_chk = fit_t2_mese(contrasts["MESE"], contrasts["MESE_TE"], mask=mask)
    if not np.allclose(t1_chk, fitted["T1"], equal_nan=True):
        raise SystemExit("Recomputed VFA T1 does not match fitted_maps.npz T1 from this run.")
    if not np.allclose(t2_chk, fitted["T2"], equal_nan=True):
        raise SystemExit("Recomputed MESE T2 does not match fitted_maps.npz T2 from this run.")

    s0 = np.zeros_like(fitted["T2"], dtype=np.float64)
    te = np.asarray(contrasts["MESE_TE"], dtype=np.float64)
    mese = contrasts["MESE"]
    ys, xs = np.nonzero(mask > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        _, s0_v = t2_s0_from_echoes(mese[y, x], te)
        s0[y, x] = s0_v

    voxels = choose_voxels(phantom.labels, mask)
    angles, offsets = default_qmt_protocol()
    return {
        "official": official,
        "scratch_metrics": scratch_metrics,
        "contrasts": contrasts,
        "fitted": fitted,
        "mask": mask,
        "m0": m0,
        "t2_s0": s0,
        "voxels": voxels,
        "angles": angles,
        "offsets": offsets,
        "phantom": phantom,
    }


def voxel_residuals(run: dict) -> dict[str, dict]:
    fitted = run["fitted"]
    contrasts = run["contrasts"]
    phantom = run["phantom"]
    m0 = run["m0"]
    out: dict[str, dict] = {}
    fa = np.asarray(contrasts["VFA_FA"], dtype=np.float64)
    tr = float(contrasts["VFA_TR"])
    te = np.asarray(contrasts["MESE_TE"], dtype=np.float64)
    for name, loc in run["voxels"].items():
        r, c = loc["row"], loc["col"]
        t1 = float(fitted["T1"][r, c])
        t2 = float(fitted["T2"][r, c])
        vfa_meas = np.asarray(contrasts["VFA"][r, c], dtype=np.float64)
        vfa_pred = spgr_curve(fa, tr, t1, float(m0[r, c]))
        mese_meas = np.asarray(contrasts["MESE"][r, c], dtype=np.float64)
        mese_pred = run["t2_s0"][r, c] * np.exp(-te / max(t2, 1e-6))
        qmt_meas = np.asarray(contrasts["qMTdata"][r, c], dtype=np.float64)
        r1f = 1.0 / max(t1, 1e-6)
        qmt_pred = qmt_scaled_curve(
            qmt_meas, float(fitted["qMT_F"][r, c]), float(fitted["qMT_kr"][r, c]), r1f, run["angles"], run["offsets"]
        )
        out[name] = {
            "row": r,
            "col": c,
            "design": {
                "T1": float(phantom.T1[r, c]),
                "T2": float(phantom.T2[r, c]),
                "F": float(phantom.F[r, c]),
                "kr": float(phantom.kr[r, c]),
            },
            "fit": {
                "T1": t1,
                "T2": t2,
                "M0": float(m0[r, c]),
                "PD": float(fitted["PD"][r, c]),
                "MTR": float(fitted["MTR"][r, c]),
                "MTsat": float(fitted["MTsat"][r, c]),
                "MTV": float(fitted["MTV"][r, c]),
                "F": float(fitted["qMT_F"][r, c]),
                "kr": float(fitted["qMT_kr"][r, c]),
            },
            "vfa_rmse": float(np.sqrt(np.mean((vfa_meas - vfa_pred) ** 2))),
            "mese_rmse": float(np.sqrt(np.mean((mese_meas - mese_pred) ** 2))),
            "qmt_rmse": float(np.sqrt(np.mean((qmt_meas - qmt_pred) ** 2))),
        }
    return out


def display_windows(run: dict) -> dict[str, list[float]]:
    fitted = run["fitted"]
    contrasts = run["contrasts"]
    mask = run["mask"]
    phantom = run["phantom"]
    windows = {
        "VFA": list(window_from_stack(contrasts["VFA"], mask)),
        "MESE": list(window_from_stack(contrasts["MESE"], mask)),
        "PDw": list(window_from_finished(contrasts["PDw"], mask, "PDw")),
        "T1w": list(window_from_finished(contrasts["T1w"], mask, "T1w")),
        "MTon": list(window_from_finished(contrasts["MTon"], mask, "MTon")),
        "MToff": list(window_from_finished(contrasts["MToff"], mask, "MToff")),
        "PD_outline": list(window_from_finished(phantom.PD, mask, "PD")),
        "T1": list(window_from_finished(fitted["T1"], mask, "T1")),
        "T2": list(window_from_finished(fitted["T2"], mask, "T2")),
        "PD": list(window_from_finished(fitted["PD"], mask, "PD")),
        "MTR": list(window_from_finished(fitted["MTR"], mask, "MTR")),
        "MTsat": list(window_from_finished(fitted["MTsat"], mask, "MTsat")),
        "MTV": list(window_from_finished(fitted["MTV"], mask, "MTV")),
        "qMT_F": list(window_from_finished(fitted["qMT_F"], mask, "qMT_F")),
        "qMT_kr": list(window_from_finished(fitted["qMT_kr"], mask, "qMT_kr")),
    }
    for key, ref in (
        ("T1_err", fitted["T1"] - phantom.T1),
        ("T2_err", fitted["T2"] - phantom.T2),
        ("F_err", fitted["qMT_F"] - phantom.F),
        ("kr_err", fitted["qMT_kr"] - phantom.kr),
    ):
        err = np.asarray(ref, dtype=np.float64)
        finite = np.isfinite(err) & (mask > 0)
        clim = float(np.nanmax(np.abs(err[finite]))) if np.any(finite) else 1.0
        windows[key] = [-clim, clim]
    return windows


def curve_ylim(values: list[np.ndarray], pad: float = 0.12) -> tuple[float, float]:
    arr = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in values])
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0
    lo, hi = float(np.min(arr)), float(np.max(arr))
    span = max(hi - lo, 1e-6)
    lo = min(0.0, lo - pad * span)
    hi = hi + pad * span
    return lo, hi



def vfa_stack(run: dict, width: int, height: int, show_model: bool, highlight_idx: int | None = None) -> Image.Image:
    contrasts = run["contrasts"]
    fitted = run["fitted"]
    fa = np.asarray(contrasts["VFA_FA"], dtype=np.float64)
    tr = float(contrasts["VFA_TR"])
    fa_line = np.linspace(1.0, 40.0, 200)
    values = []
    built = []
    for name in TISSUE_ORDER:
        loc = run["voxels"][name]
        r, c = loc["row"], loc["col"]
        meas = np.asarray(contrasts["VFA"][r, c], dtype=np.float64)
        model = spgr_curve(fa_line, tr, float(fitted["T1"][r, c]), float(run["m0"][r, c]))
        design = spgr_curve(fa_line, tr, float(run["phantom"].T1[r, c]), float(run["m0"][r, c]))
        values.extend([meas, model, design])
        built.append((name, r, c, meas, model, design))
    ylim = curve_ylim(values)
    panels = []
    for name, r, c, meas, model, design in built:
        panel = {
            "title": f"{name}  (row {r}, col {c})  T1 fit {float(run['fitted']['T1'][r, c]):.3f} s",
            "color": TISSUE_COLOR_HEX[name],
            "x_meas": fa,
            "y_meas": meas,
            "x_model": fa_line if show_model else None,
            "y_model": model if show_model else None,
            "x_design": fa_line if show_model else None,
            "y_design": design if show_model else None,
            "xlim": (0.0, 40.0),
            "ylim": ylim,
            "xlabel": "Flip angle (deg)",
            "ylabel": "Signal",
        }
        if highlight_idx is not None:
            panel["x_highlight"] = [fa[highlight_idx]]
            panel["y_highlight"] = [meas[highlight_idx]]
        panels.append(panel)
    return render_curve_stack(width, height, panels)


def mese_stack(run: dict, width: int, height: int, show_model: bool, highlight_idx: int | None = None) -> Image.Image:
    contrasts = run["contrasts"]
    fitted = run["fitted"]
    te = np.asarray(contrasts["MESE_TE"], dtype=np.float64) * 1000.0
    te_line = np.linspace(0.0, 90.0, 200)
    values = []
    built = []
    for name in TISSUE_ORDER:
        loc = run["voxels"][name]
        r, c = loc["row"], loc["col"]
        meas = np.asarray(contrasts["MESE"][r, c], dtype=np.float64)
        t2 = float(fitted["T2"][r, c])
        s0 = float(run["t2_s0"][r, c])
        model = s0 * np.exp(-(te_line / 1000.0) / max(t2, 1e-6))
        values.extend([meas, model])
        built.append((name, r, c, meas, model, t2))
    ylim = curve_ylim(values)
    panels = []
    for name, r, c, meas, model, t2 in built:
        panel = {
            "title": f"{name}  (row {r}, col {c})  T2 fit {t2*1000:.1f} ms",
            "color": TISSUE_COLOR_HEX[name],
            "x_meas": te,
            "y_meas": meas,
            "x_model": te_line if show_model else None,
            "y_model": model if show_model else None,
            "xlim": (0.0, 90.0),
            "ylim": ylim,
            "xlabel": "Echo time (ms)",
            "ylabel": "Signal",
        }
        if highlight_idx is not None:
            panel["x_highlight"] = [te[highlight_idx]]
            panel["y_highlight"] = [meas[highlight_idx]]
        panels.append(panel)
    return render_curve_stack(width, height, panels)


def qmt_stack(run: dict, width: int, height: int) -> Image.Image:
    contrasts = run["contrasts"]
    fitted = run["fitted"]
    angles = run["angles"]
    offsets = run["offsets"]
    markers = {142.0: "o", 426.0: "s", 1000.0: "^"}
    unique_ang = [142.0, 426.0, 1000.0]
    values = []
    built = []
    for name in TISSUE_ORDER:
        loc = run["voxels"][name]
        r, c = loc["row"], loc["col"]
        meas = np.asarray(contrasts["qMTdata"][r, c], dtype=np.float64)
        t1 = float(fitted["T1"][r, c])
        r1f = 1.0 / max(t1, 1e-6)
        f = float(fitted["qMT_F"][r, c])
        kr = float(fitted["qMT_kr"][r, c])
        pred = qmt_scaled_curve(meas, f, kr, r1f, angles, offsets)
        values.extend([meas, pred])
        built.append((name, r, c, meas, pred, f, kr))
    ylim = curve_ylim(values)
    panels = []
    for name, r, c, meas, pred, f, kr in built:
        extra = []
        extra_lines = []
        x_meas = y_meas = meas_marker = None
        x_model = y_model = None
        first_line = True
        for ang in unique_ang:
            sel = np.isclose(angles, ang)
            order = np.argsort(offsets[sel])
            xo = offsets[sel][order]
            yo_m = meas[sel][order]
            yo_p = pred[sel][order]
            if x_meas is None:
                x_meas, y_meas = xo, yo_m
                meas_marker = markers[ang]
            else:
                extra.append(
                    {
                        "x": xo,
                        "y": yo_m,
                        "marker": markers[ang],
                        "color": TISSUE_COLOR_HEX[name],
                        "label": f"{ang:.0f}°",
                    }
                )
            if first_line:
                x_model, y_model = xo, yo_p
                first_line = False
            else:
                extra_lines.append(
                    {
                        "x": xo,
                        "y": yo_p,
                        "color": TISSUE_COLOR_HEX[name],
                        "linewidth": 1.4,
                        "label": None,
                    }
                )
        # Label the first measured series with its flip angle as well.
        panel = {
            "title": f"{name}  (row {r}, col {c})  F fit {f:.4f},  kr fit {kr:.2f} s⁻¹",
            "color": TISSUE_COLOR_HEX[name],
            "x_meas": x_meas,
            "y_meas": y_meas,
            "marker": meas_marker,
            "x_model": x_model,
            "y_model": y_model,
            "extra_series": extra,
            "extra_lines": extra_lines,
            "xlim": (300.0, 25000.0),
            "ylim": ylim,
            "xscale": "log",
            "xlabel": "MT offset (Hz)",
            "ylabel": "Signal",
        }
        panel["meas_label"] = "142°"
        panel["extra_series"] = extra
        panels.append(panel)
    return render_curve_stack(width, height, panels)


def text_panel(
    width: int,
    height: int,
    fonts: dict[str, ImageFont.FreeTypeFont],
    lines: list[tuple[str, str, tuple[int, int, int]]],
) -> Image.Image:
    panel = blank_panel(width, height)
    draw = ImageDraw.Draw(panel)
    y = 8
    for style, text, color in lines:
        font = fonts[style]
        for line in _wrap(text, font, width - 16):
            draw.text((8, y), line, font=font, fill=color, anchor="lt")
            y += _line_step(font)
        y += 6
    return panel


def metrics_panel(width: int, height: int, fonts: dict, stats: dict) -> Image.Image:
    panel = blank_panel(width, height)
    draw = ImageDraw.Draw(panel)
    rows = metrics_rows(stats)
    title = "Seed-42 metrics (same rounding as the public README)"
    y = 8
    draw.text((8, y), title, font=fonts["chip"], fill=INK, anchor="lt")
    y += _line_step(fonts["chip"]) + 8
    note = (
        "MTsat R² is 0.9996 from JSON 0.999559, not 1.000. "
        "WM F and kr R² stay undefined. Internal consistency on this digital phantom."
    )
    for line in _wrap(note, fonts["body"], width - 16):
        draw.text((8, y), line, font=fonts["body"], fill=MUTED, anchor="lt")
        y += _line_step(fonts["body"])
    y += 10
    cols = ("Map", "nmae", "bias", "R²")
    col_w = []
    for i, col in enumerate(cols):
        widest = fonts["table_b"].getlength(col)
        for row in rows:
            widest = max(widest, fonts["table"].getlength(row[i]))
        col_w.append(int(widest) + 16)
    xs = [8]
    for w in col_w[:-1]:
        xs.append(xs[-1] + w)
    # Keep the last column inside the panel.
    max_r2 = xs[-1] + col_w[-1]
    if max_r2 > width - 8:
        overflow = max_r2 - (width - 8)
        # Tightens gaps slightly if needed.
        xs = [max(4, x - int(overflow * x / max(xs[-1], 1))) for x in xs]
    for x, col in zip(xs, cols):
        draw.text((x, y), col, font=fonts["table_b"], fill=INK, anchor="lt")
    y += _line_step(fonts["table_b"]) + 4
    draw.line([(8, y), (width - 8, y)], fill=RULE, width=1)
    y += 6
    for row in rows:
        for x, val in zip(xs, row):
            draw.text((x, y), val, font=fonts["table"], fill=INK, anchor="lt")
        y += _line_step(fonts["table"]) + 2
    y += 10
    extra = (
        "Closed-form maps (T1, T2, MTR, MTsat, PD, MTV) have no stepwise iterates. "
        "qMT curves use the Sled–Pike RP model at the fitted F and kr; residual traces "
        "were not recorded for this demo."
    )
    for line in _wrap(extra, fonts["body"], width - 16):
        draw.text((8, y), line, font=fonts["body"], fill=MUTED, anchor="lt")
        y += _line_step(fonts["body"])
    return panel



def arr_rgb(arr: np.ndarray, mask: np.ndarray, window: list[float], diverging: bool = False) -> np.ndarray:
    if diverging:
        return colorize_error(arr, mask, max(abs(window[0]), abs(window[1])))
    return colorize(arr, mask, window[0], window[1])


def build_frames(
    run: dict,
    fonts: dict[str, ImageFont.FreeTypeFont],
    windows: dict[str, list[float]],
    left_w: int,
    right_w: int,
    body_h: int,
) -> list[tuple[Image.Image, int, str]]:
    fitted = run["fitted"]
    contrasts = run["contrasts"]
    mask = run["mask"]
    phantom = run["phantom"]
    voxels = run["voxels"]
    frames: list[tuple[Image.Image, int, str]] = []

    def pack(title, caption, footer, left, right, duration, key):
        image = compose_fixed(fonts, title, caption, footer, left, right, left_w, right_w, body_h)
        frames.append((image, duration, key))

    def single(arr, key, label, unit, inset=True):
        rgb = arr_rgb(arr, mask, windows[key])
        return left_single(rgb, label, unit, windows[key][0], windows[key][1], fonts, voxels, mask, left_w, body_h, inset=inset)

    def triple(est, ref, key, unit, title_prefix):
        err = np.asarray(est, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
        items = [
            (arr_rgb(ref, mask, windows[key]), f"{title_prefix} reference", windows[key], unit, False),
            (arr_rgb(est, mask, windows[key]), f"{title_prefix} fit", windows[key], unit, False),
            (arr_rgb(err, mask, windows[key + "_err"], diverging=True), f"{title_prefix} error", windows[key + "_err"], unit, True),
        ]
        return left_grid(items, fonts, voxels, mask, left_w, body_h, inset_on=-1)

    # Shared right-side curve panels (fixed axes within a family).
    vfa_points = vfa_stack(run, right_w, body_h, show_model=False)
    vfa_model = vfa_stack(run, right_w, body_h, show_model=True)
    vfa_by_fa = [vfa_stack(run, right_w, body_h, show_model=False, highlight_idx=i) for i in range(3)]
    mese_points = mese_stack(run, right_w, body_h, show_model=False)
    mese_model = mese_stack(run, right_w, body_h, show_model=True)
    qmt_model = qmt_stack(run, right_w, body_h)
    voxel_lines = [
        ("chip", "Centroid voxels", INK),
        ("body", "Each tissue uses the masked voxel closest to that tissue's centroid on this slice.", MUTED),
    ]
    for name in TISSUE_ORDER:
        loc = voxels[name]
        voxel_lines.append(
            (
                "body",
                f"{name}: row {loc['row']}, col {loc['col']}",
                TISSUE_COLOR[name],
            )
        )
    voxel_panel = text_panel(right_w, body_h, fonts, voxel_lines)

    # 1. Title / PD outline
    pack(
        "Signal and model walkthrough",
        "BrainWeb subject 04, mid-axial z = 182, seed 42. Educational digital phantom, not an in-vivo scan.",
        FOOTER_COMMON,
        single(phantom.PD, "PD_outline", "Proton density (phantom outline)", "PD", inset=True),
        voxel_panel,
        DUR_MAP_MS,
        "title",
    )

    # 2. VFA contrasts, one window for all three flip angles
    fa = [5, 20, 35]
    vfa_items = []
    for i, ang in enumerate(fa):
        vfa_items.append(
            (
                arr_rgb(contrasts["VFA"][:, :, i], mask, windows["VFA"]),
                f"VFA  {ang}°  (TR 15 ms)",
                windows["VFA"],
                "a.u.",
                False,
            )
        )
    pack(
        "Variable flip-angle contrasts",
        "Real VFA volumes at 5°, 20° and 35° (TR 15 ms) from this seed-42 run. One display window for the family.",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        left_grid(vfa_items, fonts, voxels, mask, left_w, body_h, inset_on=-1),
        vfa_by_fa[1],
        DUR_GRID_MS,
        "vfa_contrasts",
    )

    # 3. VFA curves
    pack(
        "VFA signal and Ernst / SPGR model",
        "Measured points versus flip angle, and the spoiled-GRE curve at the fitted T1 and M0 from the closed-form DESPOT1 step. The dashed curve is the same M0 at the design T1, labeled design, not fit.",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        single(fitted["T1"], "T1", "Fitted T1 (shown for context)", "s"),
        vfa_model,
        DUR_CURVE_MS,
        "vfa_curves",
    )

    # 4. T1 map
    pack(
        "Fitted T1 map",
        "Closed-form DESPOT1 linear least squares. There is no stepwise iterate to play. Bright ventricles follow the design CSF T1 of 4.0 s.",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        single(fitted["T1"], "T1", "Fitted T1", "s"),
        vfa_model,
        DUR_MAP_MS,
        "t1_map",
    )
    pack(
        "T1: reference, fit, and error",
        "Design T1 | fitted T1 | fit minus design, on the same display window for the maps (error uses a symmetric window from the finished error array).",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        triple(fitted["T1"], phantom.T1, "T1", "s", "T1"),
        vfa_model,
        DUR_MAP_MS,
        "t1_triple",
    )

    # 5. MESE contrasts
    te_ms = [10, 20, 40, 80]
    mese_items = []
    for i, te in enumerate(te_ms):
        mese_items.append(
            (
                arr_rgb(contrasts["MESE"][:, :, i], mask, windows["MESE"]),
                f"MESE  TE {te} ms",
                windows["MESE"],
                "a.u.",
                False,
            )
        )
    pack(
        "Multi-echo spin-echo contrasts",
        "Real echoes at TE 10, 20, 40 and 80 ms from this seed-42 run. One display window for the family.",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        left_grid(mese_items, fonts, voxels, mask, left_w, body_h, inset_on=-1),
        mese_points,
        DUR_GRID_MS,
        "mese_contrasts",
    )

    # 6. T2 curves
    pack(
        "MESE signal and mono-exponential model",
        "Measured echo points and the mono-exponential at the fitted T2 (S0 from the same log-linear fit).",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        single(fitted["T2"], "T2", "Fitted T2 (shown for context)", "s"),
        mese_model,
        DUR_CURVE_MS,
        "t2_curves",
    )

    # 7. T2 map
    pack(
        "Fitted T2 map",
        "Closed-form log-linear fit. There is no stepwise iterate to play. Bright ventricles follow the design CSF T2 of about 0.33 s.",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        single(fitted["T2"], "T2", "Fitted T2", "s"),
        mese_model,
        DUR_MAP_MS,
        "t2_map",
    )
    pack(
        "T2: reference, fit, and error",
        "Design T2 | fitted T2 | fit minus design.",
        FOOTER_COMMON + " " + FOOTER_T1T2,
        triple(fitted["T2"], phantom.T2, "T2", "s", "T2"),
        mese_model,
        DUR_MAP_MS,
        "t2_triple",
    )

    # 8. MPM contrasts and closed-form MT
    mpm = []
    for key, label in (("PDw", "PDw"), ("T1w", "T1w"), ("MTon", "MT on"), ("MToff", "MT off")):
        mpm.append((arr_rgb(contrasts[key], mask, windows[key]), label, windows[key], "a.u.", False))
    pack(
        "MPM contrasts",
        "Real PDw, T1w, MT-on and MT-off volumes from this run. MTR and MTsat are evaluated from these volumes; there is no iterative intermediate.",
        FOOTER_COMMON,
        left_grid(mpm, fonts, voxels, mask, left_w, body_h, inset_on=-1),
        voxel_panel,
        DUR_GRID_MS,
        "mpm_contrasts",
    )
    mt_maps = [
        (arr_rgb(fitted["MTR"], mask, windows["MTR"]), "MTR", windows["MTR"], "%", False),
        (arr_rgb(fitted["MTsat"], mask, windows["MTsat"]), "MTsat", windows["MTsat"], "%", False),
    ]
    pack(
        "MTR and MTsat",
        "MTR is a closed-form ratio. MTsat uses the Helms formula. Both are evaluated from the MPM volumes; there is no iterative intermediate.",
        FOOTER_COMMON,
        left_grid(mt_maps, fonts, voxels, mask, left_w, body_h, inset_on=0),
        voxel_panel,
        DUR_MAP_MS,
        "mtr_mtsat",
    )

    # 9. PD and MTV
    pd_mtv = [
        (arr_rgb(fitted["PD"], mask, windows["PD"]), "PD (CSF = 1)", windows["PD"], "PD", False),
        (arr_rgb(fitted["MTV"], mask, windows["MTV"]), "MTV = 1 − PD", windows["MTV"], "MTV", False),
    ]
    pack(
        "PD and MTV",
        "CSF-calibrated PD and MTV = 1 − PD. This is the simplified Mezer step with a shared CSF median, not the spline pipeline.",
        FOOTER_COMMON,
        left_grid(pd_mtv, fonts, voxels, mask, left_w, body_h, inset_on=0),
        voxel_panel,
        DUR_MAP_MS,
        "pd_mtv",
    )

    # 10. qMT curves
    pack(
        "qMT preparations and Sled–Pike RP model",
        "Fifteen measured points and the Sled–Pike RP curve at the fitted F and kr, with R1r fixed equal to the VFA R1f. Marker shapes are the 142°, 426° and 1000° pulses; the axis is MT offset. This is not a played least_squares trace. "
        + QMT_CSF_NOTE,
        FOOTER_COMMON + " " + FOOTER_QMT,
        left_grid(
            [
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "Fitted F (context)", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["qMT_kr"], mask, windows["qMT_kr"]), "Fitted kr (context)", windows["qMT_kr"], "s⁻¹", False),
            ],
            fonts,
            voxels,
            mask,
            left_w,
            body_h,
            inset_on=0,
        ),
        qmt_model,
        DUR_QMT_CURVE_MS,
        "qmt_curves",
    )

    # 11. qMT maps and metrics hold
    pack(
        "Fitted qMT maps",
        "F and kr from the voxel-wise Sled–Pike RP fit (qmt-step 1, R1f from VFA, CSF not clamped). "
        + QMT_CSF_NOTE,
        FOOTER_COMMON + " " + FOOTER_QMT,
        left_grid(
            [
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "Fitted F", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["qMT_kr"], mask, windows["qMT_kr"]), "Fitted kr", windows["qMT_kr"], "s⁻¹", False),
            ],
            fonts,
            voxels,
            mask,
            left_w,
            body_h,
            inset_on=0,
        ),
        qmt_model,
        DUR_MAP_MS,
        "qmt_maps",
    )
    pack(
        "qMT: reference, fit, and error",
        "Design F and kr | fitted maps | fit minus design. White-matter kr keeps a small bias from fixing R1r equal to the VFA R1f. "
        + QMT_CSF_NOTE,
        FOOTER_COMMON + " " + FOOTER_QMT,
        left_grid(
            [
                (arr_rgb(phantom.F, mask, windows["qMT_F"]), "F reference", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "F fit", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["qMT_F"] - phantom.F, mask, windows["F_err"], diverging=True), "F error", windows["F_err"], "F", True),
                (arr_rgb(fitted["qMT_kr"] - phantom.kr, mask, windows["kr_err"], diverging=True), "kr error", windows["kr_err"], "s⁻¹", True),
            ],
            fonts,
            voxels,
            mask,
            left_w,
            body_h,
            inset_on=-1,
        ),
        qmt_model,
        DUR_MAP_MS,
        "qmt_triple",
    )
    pack(
        "Seed-42 metrics from this run",
        "Printed with the same rounding as the public README. MTsat R² is 0.9996 from JSON 0.999559, not 1.000. WM F and kr R² stay undefined.",
        FOOTER_COMMON + " " + FOOTER_QMT,
        left_grid(
            [
                (arr_rgb(fitted["T1"], mask, windows["T1"]), "T1", windows["T1"], "s", False),
                (arr_rgb(fitted["T2"], mask, windows["T2"]), "T2", windows["T2"], "s", False),
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "F", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["MTV"], mask, windows["MTV"]), "MTV", windows["MTV"], "MTV", False),
            ],
            fonts,
            voxels,
            mask,
            left_w,
            body_h,
            inset_on=-1,
        ),
        metrics_panel(right_w, body_h, fonts, run["official"]["stats"]),
        DUR_METRICS_MS,
        "metrics",
    )
    return frames



def quantize_frame(image: Image.Image) -> Image.Image:
    return image.quantize(
        colors=N_COLORS,
        method=Image.Quantize.MEDIANCUT,
        kmeans=0,
        dither=Image.Dither.FLOYDSTEINBERG,
    )


def write_gif(frames: list[Image.Image], durations: list[int], out_path: Path) -> None:
    sizes = {frame.size for frame in frames}
    if len(sizes) != 1:
        raise SystemExit(f"Frames differ in size: {sorted(sizes)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette_frames = [quantize_frame(frame) for frame in frames]
    palette_frames[0].save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=palette_frames[1:],
        duration=list(durations),
        loop=0,
        disposal=2,
        optimize=False,
    )


KEYFRAME_KEYS = (
    "title",
    "vfa_curves",
    "t1_map",
    "t2_curves",
    "t2_map",
    "mtr_mtsat",
    "pd_mtv",
    "qmt_curves",
    "qmt_maps",
    "metrics",
)


def write_keyframes(
    frames: list[tuple[Image.Image, int, str]],
    fonts: dict[str, ImageFont.FreeTypeFont],
    out_path: Path,
) -> None:
    by_key = {key: image for image, _dur, key in frames}
    chosen = [by_key[key] for key in KEYFRAME_KEYS if key in by_key]
    if not chosen:
        raise SystemExit("No keyframes were produced.")
    # Two rows of five, uniformly scaled with nearest neighbour.
    cols, rows = 5, 2
    cell_w, cell_h = 280, 200
    label_h = _line_step(fonts["small"]) + 4
    pad = 12
    width = pad * 2 + cols * cell_w + (cols - 1) * 8
    height = pad * 2 + rows * (cell_h + label_h) + (rows - 1) * 10 + 28
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), "Fitting walkthrough keyframes (same seed-42 BrainWeb run)", font=fonts["chip"], fill=INK, anchor="lt")
    labels = {
        "title": "Slice",
        "vfa_curves": "VFA curves",
        "t1_map": "T1 map",
        "t2_curves": "T2 curves",
        "t2_map": "T2 map",
        "mtr_mtsat": "MTR / MTsat",
        "pd_mtv": "PD / MTV",
        "qmt_curves": "qMT curves",
        "qmt_maps": "qMT maps",
        "metrics": "Metrics",
    }
    keys_present = [key for key in KEYFRAME_KEYS if key in by_key]
    for i, key in enumerate(keys_present):
        r, c = divmod(i, cols)
        x = pad + c * (cell_w + 8)
        y = 28 + pad + r * (cell_h + label_h + 10)
        src = by_key[key]
        fitted_im, _scale, ox, oy = nearest_letterbox(np.asarray(src), cell_w, cell_h)
        canvas.paste(fitted_im, (x, y))
        draw.rectangle([x, y, x + cell_w - 1, y + cell_h - 1], outline=RULE, width=1)
        draw.text((x, y + cell_h + 2), labels.get(key, key), font=fonts["small"], fill=INK, anchor="lt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def write_mp4(frames: list[Image.Image], durations: list[int], out_path: Path, tmp_dir: Path) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(frames):
        path = tmp_dir / f"frame_{i:03d}.png"
        frame.save(path, format="PNG")
        paths.append(path)
    list_path = tmp_dir / "concat.txt"
    # ffmpeg concat demuxer: last file must be repeated without a duration? 
    # Standard pattern: file, duration, file, duration, ... file (repeat last)
    lines = []
    for path, dur in zip(paths, durations):
        lines.append(f"file '{path}'")
        lines.append(f"duration {dur / 1000.0:.3f}")
    lines.append(f"file '{paths[-1]}'")
    list_path.write_text("\n".join(lines) + "\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-vsync",
        "vfr",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        str(out_path),
    ]
    # Even dimensions for yuv420p
    w, h = frames[0].size
    if w % 2 or h % 2:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-vsync",
            "vfr",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            str(out_path),
        ]
    subprocess.run(cmd, check=True)


def write_signals_and_fits(run: dict, path: Path) -> None:
    contrasts = run["contrasts"]
    fitted = run["fitted"]
    voxels = run["voxels"]
    np.savez_compressed(
        path,
        VFA=contrasts["VFA"],
        VFA_FA=contrasts["VFA_FA"],
        VFA_TR=contrasts["VFA_TR"],
        MESE=contrasts["MESE"],
        MESE_TE=contrasts["MESE_TE"],
        PDw=contrasts["PDw"],
        T1w=contrasts["T1w"],
        MTon=contrasts["MTon"],
        MToff=contrasts["MToff"],
        qMTdata=contrasts["qMTdata"],
        T1=fitted["T1"],
        T2=fitted["T2"],
        M0=run["m0"],
        PD=fitted["PD"],
        MTR=fitted["MTR"],
        MTsat=fitted["MTsat"],
        MTV=fitted["MTV"],
        qMT_F=fitted["qMT_F"],
        qMT_kr=fitted["qMT_kr"],
        mask=run["mask"],
        wm_row=np.int32(voxels["WM"]["row"]),
        wm_col=np.int32(voxels["WM"]["col"]),
        gm_row=np.int32(voxels["GM"]["row"]),
        gm_col=np.int32(voxels["GM"]["col"]),
        csf_row=np.int32(voxels["CSF"]["row"]),
        csf_col=np.int32(voxels["CSF"]["col"]),
    )


def official_paths_are_protected(docs: Path, before: dict[str, str] | None) -> None:
    for name in OFFICIAL_HERO:
        path = docs / name
        if not path.is_file():
            raise SystemExit(f"Official file missing: {path}")
        digest = _sha256(path)
        if before is not None and before.get(name) and before[name] != digest:
            raise SystemExit(f"Official file changed during rendering: {name}")


def write_meta(
    path: Path,
    run: dict,
    windows: dict[str, list[float]],
    residuals: dict,
    official_sha: dict[str, str],
    command: list[str],
    outputs: dict[str, str],
) -> None:
    voxels_public = {}
    for name in TISSUE_ORDER:
        loc = run["voxels"][name]
        voxels_public[name] = {
            "row": loc["row"],
            "col": loc["col"],
            "centroid_row": loc["centroid_row"],
            "centroid_col": loc["centroid_col"],
            "distance_to_centroid": loc["distance_to_centroid"],
        }
    payload = {
        "object": "BrainWeb subject 04, mid-axial z = 182, stored slice 217×181, in-plane subsample 2",
        "seed": 42,
        "phantom": "brain",
        "qmt_step": 1,
        "scratch_command": "python scripts/run_demo.py --phantom brain --seed 42 --out /tmp/aqmri-fitting-src --qmt-step 1",
        "metrics_stats_match_official": True,
        "voxels": voxels_public,
        "voxel_rule": "Masked voxel of each tissue closest to that tissue's centroid. Coordinates were not moved after residuals were inspected.",
        "display_windows": {key: [float(a), float(b)] for key, (a, b) in windows.items()},
        "window_rule": "One fixed window per map, taken from the finished array (1st–99th percentile for MTR/MTsat, 0-to-99th otherwise). Contrast families share one window. Frames are not autoscaled. Slices are nearest-neighbour, with no smoothing, denoising, or interpolation to look in-vivo.",
        "voxel_residuals": residuals,
        "residual_note": (
            "Residuals at the centroid voxels are recorded for reviewers. "
            "When CSF F is near zero, kr is weakly determined; that value was not hidden by moving the voxel."
        ),
        "official_sha256": official_sha,
        "outputs": outputs,
        "script": "scripts/make_fitting_walkthrough.py",
        "command_argv": command,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path("/tmp/aqmri-fitting-src"),
        help="Directory from the seed-42 BrainWeb run (metrics.json, fitted_maps.npz, contrasts.npz)",
    )
    parser.add_argument(
        "--official-metrics",
        type=Path,
        default=ROOT / "docs" / "demo_outputs" / "metrics.json",
        help="Committed official metrics.json used for the stats check",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "docs" / "demo_outputs",
        help="Directory for new walkthrough files only",
    )
    parser.add_argument("--no-mp4", action="store_true", help="Skip the optional mp4")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    docs = (ROOT / "docs" / "demo_outputs").resolve()
    out_dir = args.out_dir.resolve()
    official_before = {name: _sha256(docs / name) for name in OFFICIAL_HERO}
    official_paths_are_protected(docs, official_before)

    phantom = build_digital_brain_phantom()
    run = load_run(args.scratch, args.official_metrics, phantom)
    windows = display_windows(run)
    residuals = voxel_residuals(run)
    fonts = _load_fonts()
    left_w, right_w, body_h = reserved_body(fonts)
    if body_h < 400 or left_w < 400:
        raise SystemExit(f"Layout body is too small: left={left_w} right={right_w} body_h={body_h}")

    packed = build_frames(run, fonts, windows, left_w, right_w, body_h)
    images = [image for image, _d, _k in packed]
    durations = [dur for _i, dur, _k in packed]

    gif_path = out_dir / "fitting_walkthrough.gif"
    key_path = out_dir / "fitting_walkthrough_keyframes.png"
    meta_path = out_dir / "fitting_walkthrough_meta.json"
    mp4_path = out_dir / "fitting_walkthrough.mp4"

    # Never overwrite official hero files, even if --out-dir points at docs/demo_outputs.
    for path in (gif_path, key_path, meta_path, mp4_path):
        if path.name in OFFICIAL_HERO:
            raise SystemExit(f"Refusing to write official file name {path.name}")

    write_gif(images, durations, gif_path)
    write_keyframes(packed, fonts, key_path)
    outputs = {
        "fitting_walkthrough.gif": str(gif_path),
        "fitting_walkthrough_keyframes.png": str(key_path),
        "fitting_walkthrough_meta.json": str(meta_path),
    }
    signals_path = args.scratch / "signals_and_fits.npz"
    write_signals_and_fits(run, signals_path)
    outputs["signals_and_fits.npz"] = str(signals_path)

    if not args.no_mp4:
        tmp = args.scratch / "walkthrough_frames"
        try:
            write_mp4(images, durations, mp4_path, tmp)
            outputs["fitting_walkthrough.mp4"] = str(mp4_path)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            print(f"Optional mp4 was not written: {exc}")

    write_meta(
        meta_path,
        run,
        windows,
        residuals,
        official_before,
        sys.argv,
        {k: str(Path(v).name) if Path(v).parent == out_dir else v for k, v in outputs.items()},
    )

    official_paths_are_protected(docs, official_before)
    print(f"Wrote {gif_path} ({len(images)} frames, {gif_path.stat().st_size} bytes, Pillow {Image.__version__})")
    print(f"Wrote {key_path}")
    print(f"Wrote {meta_path}")
    if "fitting_walkthrough.mp4" in outputs:
        print(f"Wrote {mp4_path}")
    print("Official hero SHA-256 unchanged:")
    for name in OFFICIAL_HERO:
        print(f"  {name} {_sha256(docs / name)}")
    print("Centroid voxels (row, col):")
    for name in TISSUE_ORDER:
        loc = run["voxels"][name]
        print(f"  {name}: ({loc['row']}, {loc['col']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
