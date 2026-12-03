#!/usr/bin/env python3
"""Build a fitting walkthrough GIF from one real seed-42 BrainWeb run.

Frames are taken only from arrays of that run (contrast volumes and fitted
maps). Curves use the mean non-exchanging multi-compartment signal in three locked
tissue ROIs on winner-take-all labels, then
the same closed-form T1/T2/MTR/MTsat and Sled–Pike qMT fitters on each
mean curve. This script does not invent optimizer iterates, does not
photograph maps.png, and does not write the official hero figures
(demo_preview.gif, sequence_waveform.png, method_schematic.png,
demo_overview.png, or metrics.json).

Typical use, after a scratch demo run that did not replace official files:

  python scripts/run_demo.py --phantom brain --seed 42 --out /tmp/aqmri-fitting-src --qmt-step 1
  python scripts/make_fitting_walkthrough.py --scratch /tmp/aqmri-fitting-src --out-dir /tmp/walkthrough-out

--out-dir is required to be a directory other than docs/demo_outputs/.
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
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Pillow is required to build the walkthrough: pip install pillow")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_qmri.brainweb_phantom import (
    build_digital_brain_phantom,
    literature_maps_on_single_compartment,
    mixed_compartment_mask,
    single_compartment_mask,
)
from auto_qmri.viz import NOT_SCORED_GRAY_UINT8
from auto_qmri.qmrlab.mt_ratio import fit_mtr
from auto_qmri.qmrlab.mt_sat import fit_mtsat
from auto_qmri.qmrlab.qmt_spgr import T2F_DEFAULT, T2R_DEFAULT, _fit_voxel
from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve
from auto_qmri.qmrlab.t2_relaxometry import fit_t2_mese
from auto_qmri.qmrlab.vfa_t1 import fit_vfa_t1, fit_vfa_t1_vector
from auto_qmri.simulate_data import MPM_MT, MPM_PD, MPM_T1

# ---------------------------------------------------------------------------
# Canvas and typography (IBM Plex Sans). Units on the figure use /s, not s⁻¹,
# because IBM Plex Sans lacks the superscript minus. R² is used when present.
# ---------------------------------------------------------------------------
CANVAS_W = 1280
CANVAS_H = 1000
MARGIN_X = 36
MARGIN_Y = 22
BG = (255, 255, 255)
INK = (17, 17, 17)
MUTED = (80, 80, 80)
RULE = (210, 210, 210)
N_COLORS = 256
CAPTION_LEADING = 18
ROI_FILL_ALPHA = 0.28
TARGET_RADIUS = 4.0
TARGET_R2 = TARGET_RADIUS ** 2

TISSUE_LABEL = {"WM": 2, "GM": 1, "CSF": 3}
TISSUE_ORDER = ("WM", "GM", "CSF")
TISSUE_COLOR = {
    "WM": (200, 70, 30),
    "GM": (20, 130, 90),
    "CSF": (30, 80, 190),
}
TISSUE_COLOR_HEX = {"WM": "#C8461E", "GM": "#14825A", "CSF": "#1E50BE"}

# Locked geometry: centers (row, col) and voxel counts. Do not move or reshape.
EXPECTED_ROI = {
    "WM": {"center": (67, 111), "voxel_count": 49},
    "GM": {"center": (57, 45), "voxel_count": 49},
    "CSF": {"center": (91, 85), "voxel_count": 49},
}

OFFICIAL_HERO = (
    "demo_preview.gif",
    "sequence_waveform.png",
    "method_schematic.png",
    "demo_overview.png",
    "metrics.json",
)

FOOTER_RUNNING = (
    "BrainWeb subject 04, axial z = 182, seed 42  ·  educational digital phantom, not in-vivo"
)
FOOTER_FULL = (
    "Not a clinical diagnostic tool. Not in-vivo or scanner validation. "
    "The circular WM/GM/CSF disk is not this object."
)
def format_csf_honesty(f: float, kr: float) -> str:
    """Public CSF qMT honesty line (typography: kr in /s, not s⁻¹)."""
    f_txt = f"{f:.5f}" if abs(f) < 0.05 else f"{f:.4f}"
    tail = (
        "near the lower bound of 0.0001, so kr is weakly constrained"
        if f < 0.001
        else "so F and kr are weakly constrained"
    )
    return (
        f"At the CSF ROI (mean of 49 mask voxels, center row 91, col 85), fitted F is {f_txt}, "
        f"{tail} (fit {kr:.2f} /s; design kr 0 /s)."
    )


ROI_SIGNAL_CAPTION = (
    "Measured points are the mean signal in three locked tissue ROIs (white matter, gray matter, "
    "and CSF) on winner-take-all labels. They do not overlap. WM: 44 single\u2011compartment, "
    "5 mixed with GM. GM: 4 single\u2011compartment, 45 mixed with CSF. CSF: all 49 voxels "
    "single\u2011compartment. Curves use the non-exchanging multi-compartment signal sum from this "
    "run, not winner-take-all paint alone."
)

# Expected rounded ROI-mean fits (seed 42), for a sanity check after recomputing.
EXPECTED_ROI_FITS = {
    "WM": {"T1": 1.111, "T2": 0.0715, "F": 0.1478, "kr": 25.58},
    "GM": {"T1": 1.669, "T2": 0.100, "F": 0.0666, "kr": 17.18},
    "CSF": {"T1": 3.996, "T2": 0.333, "F": 0.00083, "kr": 0.16},
}

DUR_MAP_MS = 2500
DUR_CURVE_MS = 3500
DUR_QMT_CURVE_MS = 4000
DUR_METRICS_MS = 4500
DUR_GRID_MS = 3000

PLEX_VAR = Path(
    "/usr/share/fonts/truetype/sand-box/google/IBM Plex Sans/IBMPlexSans-VariableFont_wdth,wght.ttf"
)
PLEX_STATIC = {
    400: ROOT / "tools" / "fonts" / "IBMPlexSans-Regular.ttf",
    500: ROOT / "tools" / "fonts" / "IBMPlexSans-Medium.ttf",
    600: ROOT / "tools" / "fonts" / "IBMPlexSans-SemiBold.ttf",
}


def _plex_font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    static = PLEX_STATIC.get(weight)
    if static is not None and static.is_file():
        return ImageFont.truetype(str(static), size)
    if PLEX_VAR.is_file():
        font = ImageFont.truetype(str(PLEX_VAR), size)
        font.set_variation_by_axes([float(weight), 100.0])
        return font
    raise SystemExit(
        "Could not find IBM Plex Sans (Regular / Medium / SemiBold). "
        "Install IBM Plex Sans so the typography is deterministic."
    )


def _plex_path_for_mpl(weight: int = 400) -> Path:
    static = PLEX_STATIC.get(weight)
    if static is not None and static.is_file():
        return static
    if PLEX_VAR.is_file():
        return PLEX_VAR
    raise SystemExit("Could not find IBM Plex Sans for matplotlib.")


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "title": _plex_font(20, 600),
        "caption": _plex_font(13, 400),
        "body": _plex_font(12, 400),
        "small": _plex_font(11, 400),
        "tiny": _plex_font(12, 400),
        "chip": _plex_font(13, 500),
        "footer": _plex_font(11, 400),
        "table": _plex_font(13, 400),
        "table_b": _plex_font(13, 500),
        "medium": _plex_font(14, 500),
        "metric": _plex_font(16, 500),
    }


def _line_step(font: ImageFont.FreeTypeFont, role: str | None = None) -> int:
    if role == "caption":
        return CAPTION_LEADING
    ascent, descent = font.getmetrics()
    return ascent + descent + 4


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """Wrap text at word boundaries only. Blank lines become paragraph breaks."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if paragraph.strip() == "":
            if lines and lines[-1] != "":
                lines.append("")
            continue
        words = paragraph.split()
        current = ""
        for word in words:
            if font.getlength(word) > max_width:
                raise SystemExit(
                    f"Word {word!r} is wider than max_width {max_width}; "
                    "rephrase or use a wider panel instead of breaking mid-word."
                )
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
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _wrap_csf_honesty_panel(
    text: str, font: ImageFont.FreeTypeFont, max_width: int
) -> list[str]:
    """Wrap CSF honesty for the metrics panel; keep ``center row 91, col 85`` on one line."""
    anchor = "center row 91, col 85"
    if anchor not in text:
        return _wrap(text, font, max_width)
    before, after = text.split(anchor, 1)
    prefix = before.rstrip()
    suffix = anchor + after
    if font.getlength(suffix) <= max_width:
        lines = _wrap(prefix, font, max_width) if prefix else []
        lines.append(suffix)
        return lines
    lines = _wrap(prefix, font, max_width) if prefix else []
    lines.extend(_wrap(suffix, font, max_width))
    return lines


def _draw_wrapped_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    x: int,
    y: int,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    *,
    max_y: int,
) -> int:
    step = _line_step(font)
    for line in lines:
        if y + step > max_y:
            raise SystemExit(
                "Metrics panel text overflow; tighten spacing or raise the panel height."
            )
        draw.text((x, y), line, font=font, fill=fill, anchor="lt")
        y += step
    return y


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Official whole-slice metrics typography (same rounding as the public table;
# units on the figure use /s and ASCII scientific notation).
# ---------------------------------------------------------------------------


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
    return f"{sign}{mant:.{sig - 1}f}e{exp}"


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
        return _fmt_fixed(value, 3) + " /s"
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

EXPECTED_README_ROWS = {
    "T1": ("0.0109", "+0.00042 s", "0.9981"),
    "T2": ("0.0139", "+2.5e-4 s", "0.9856"),
    "PD": ("0.0161", "+0.0052", "0.9875"),
    "MTR": ("0.0054", "−0.00423", "0.9960"),
    "MTsat": ("0.0079", "−1.1e-4", "0.9997"),
    "MTV": ("0.0328", "−0.0117", "0.9842"),
    "qMT_F_WM": ("0.0242", "−0.0023", "undefined"),
    "qMT_kr_WM": ("0.0544", "+0.560 /s", "undefined"),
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
    rows = {
        key: (
            _fmt_nmae(stats[key]["nmae"]),
            format_bias(key, stats[key]["bias"]),
            _fmt_r2(stats[key]["r2"]),
        )
        for key, _ in ROW_LABELS
    }
    if rows != EXPECTED_README_ROWS:
        raise SystemExit(f"Metrics typography does not match the expected rounding:\n{rows}")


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
                diffs.append(
                    f"stats.{key}.{metric}: official={official_value!r} scratch={scratch_value!r}"
                )
    return diffs


def choose_rois(labels: np.ndarray, mask: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Distance-transform maximum on each tissue mask, then a radius-4 disk.

    Ties: lexicographic maximum of (distance, row, column). The disk is
    (dr)^2+(dc)^2 <= 16, then clipped to that tissue. Geometry is locked
    to EXPECTED_ROI; this function does not inspect residuals.
    """
    ny, nx = labels.shape
    if mask.shape != (ny, nx):
        raise SystemExit(f"mask shape {mask.shape} != labels {labels.shape}")
    mask_b = mask > 0
    rois: dict[str, np.ndarray] = {}
    records: dict[str, dict] = {}
    for name, lab in TISSUE_LABEL.items():
        sel = (labels == lab) & mask_b
        if not np.any(sel):
            raise SystemExit(f"No masked voxels for tissue {name}")
        dt = distance_transform_edt(sel)
        ys, xs = np.nonzero(sel)
        d = dt[ys, xs]
        order = np.lexsort((xs, ys, d))
        k = int(order[-1])
        row, col = int(ys[k]), int(xs[k])
        yy, xx = np.ogrid[:ny, :nx]
        disk = (yy - row) ** 2 + (xx - col) ** 2 <= TARGET_R2
        roi = disk & sel
        expected = EXPECTED_ROI[name]
        if (row, col) != expected["center"] or int(roi.sum()) != expected["voxel_count"]:
            raise SystemExit(
                f"ROI geometry for {name} is ({row}, {col}) n={int(roi.sum())}, "
                f"expected {expected['center']} n={expected['voxel_count']}"
            )
        if bool(np.any(roi & (labels != lab))):
            raise SystemExit(f"ROI {name} spills outside its tissue mask")
        rois[name] = roi
        records[name] = {
            "row": row,
            "col": col,
            "center_row": row,
            "center_col": col,
            "voxel_count": int(roi.sum()),
            "distance_transform_at_center": float(d[k]),
            "target_radius_voxels": TARGET_RADIUS,
            "disk_rule": "(row-center_row)^2 + (col-center_col)^2 <= 16, then AND with the tissue mask",
        }
    overlaps = {
        f"{a}-{b}": int(np.sum(rois[a] & rois[b]))
        for a, b in (("WM", "GM"), ("WM", "CSF"), ("GM", "CSF"))
    }
    if any(v > 0 for v in overlaps.values()):
        raise SystemExit(f"ROI overlap is not allowed: {overlaps}")
    for rec in records.values():
        rec["overlaps"] = overlaps
    return rois, records


def _mean_curve(volume: np.ndarray, roi: np.ndarray) -> np.ndarray | float:
    data = np.asarray(volume)
    if data.ndim == 2:
        return float(np.mean(data[roi]))
    return data[roi].mean(axis=0).astype(np.float64)


def roi_compartment_counts(
    roi: np.ndarray, compartments: list[dict]
) -> dict[str, int]:
    single = single_compartment_mask(compartments)
    mixed = mixed_compartment_mask(compartments)
    return {
        "single_compartment_voxels": int(np.count_nonzero(roi & single)),
        "mixed_voxels": int(np.count_nonzero(roi & mixed)),
    }


def fit_roi_mean_curves(
    contrasts,
    phantom,
    rois: dict[str, np.ndarray],
    records: dict[str, dict],
    *,
    verify_expected_fits: bool = True,
) -> dict[str, dict]:
    """Average each ROI's signals, then run the official closed-form / Sled–Pike fitters."""
    fa = np.asarray(contrasts["VFA_FA"], dtype=np.float64)
    tr = float(contrasts["VFA_TR"])
    te = np.asarray(contrasts["MESE_TE"], dtype=np.float64)
    angles, offsets = default_qmt_protocol()
    out: dict[str, dict] = {}
    for name in TISSUE_ORDER:
        roi = rois[name]
        rec = records[name]
        vfa = np.asarray(_mean_curve(contrasts["VFA"], roi), dtype=np.float64)
        mese = np.asarray(_mean_curve(contrasts["MESE"], roi), dtype=np.float64)
        pdw = float(_mean_curve(contrasts["PDw"], roi))
        t1w = float(_mean_curve(contrasts["T1w"], roi))
        mton = float(_mean_curve(contrasts["MTon"], roi))
        mtoff = float(_mean_curve(contrasts["MToff"], roi))
        qmt = np.asarray(_mean_curve(contrasts["qMTdata"], roi), dtype=np.float64)
        t1, m0 = fit_vfa_t1_vector(vfa, fa, tr)
        t2, s0 = t2_s0_from_echoes(mese, te)
        mtr = float(fit_mtr(np.array([[mton]]), np.array([[mtoff]]))[0, 0])
        mtsat_map, _r1 = fit_mtsat(
            np.array([[mton]]), np.array([[t1w]]), np.array([[pdw]]), MPM_MT, MPM_T1, MPM_PD
        )
        mtsat = float(mtsat_map[0, 0])
        r1f = 1.0 / max(float(t1), 1e-6)
        f_val, kr_val = _fit_voxel(qmt, r1f, angles, offsets)
        design = {
            "T1": float(np.mean(np.asarray(phantom.T1)[roi])),
            "T2": float(np.mean(np.asarray(phantom.T2)[roi])),
            "F": float(np.mean(np.asarray(phantom.F)[roi])),
            "kr": float(np.mean(np.asarray(phantom.kr)[roi])),
        }
        if verify_expected_fits:
            expected = EXPECTED_ROI_FITS[name]
            if name == "CSF":
                ok = (
                    round(t1, 3) == expected["T1"]
                    and round(t2, 3) == expected["T2"]
                    and abs(f_val - expected["F"]) < 5e-6
                    and round(kr_val, 2) == expected["kr"]
                )
            else:
                t2_ok = round(t2, 4) == expected["T2"] or round(t2, 3) == expected["T2"]
                ok = (
                    round(t1, 3) == expected["T1"]
                    and t2_ok
                    and abs(f_val - expected["F"]) < 5e-5
                    and round(kr_val, 2) == expected["kr"]
                )
            if not ok:
                raise SystemExit(
                    f"ROI-mean fits for {name} do not match the expected table: "
                    f"T1={t1:.6f} T2={t2:.6f} F={f_val:.8f} kr={kr_val:.6f}"
                )
        out[name] = {
            "center": (rec["center_row"], rec["center_col"]),
            "voxel_count": rec["voxel_count"],
            "mean_curves": {
                "VFA": vfa,
                "VFA_FA": fa,
                "VFA_TR": tr,
                "MESE": mese,
                "MESE_TE": te,
                "PDw": pdw,
                "T1w": t1w,
                "MTon": mton,
                "MToff": mtoff,
                "qMTdata": qmt,
            },
            "fits": {
                "T1": float(t1),
                "M0": float(m0),
                "T2": float(t2),
                "T2_S0": float(s0),
                "MTR": mtr,
                "MTsat": mtsat,
                "F": float(f_val),
                "kr": float(kr_val),
                "R1f": float(r1f),
            },
            "design": design,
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
    *,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import colormaps

    data = np.asarray(arr, dtype=np.float64)
    span = max(vmax - vmin, 1e-12)
    norm = np.clip((data - vmin) / span, 0.0, 1.0)
    rgb = (colormaps[cmap_name](norm)[..., :3] * 255.0).astype(np.uint8)
    brain = mask > 0
    if active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
        not_scored = brain & ~active
        rgb[not_scored] = NOT_SCORED_GRAY_UINT8
        rgb[~brain] = 255
        rgb[brain & ~not_scored & ~np.isfinite(data)] = 255
    else:
        rgb[~brain] = 255
        rgb[~np.isfinite(data)] = 255
    return rgb


def colorize_error(
    err: np.ndarray,
    mask: np.ndarray,
    clim: float,
    *,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import colormaps

    data = np.asarray(err, dtype=np.float64)
    clim = max(float(clim), 1e-12)
    norm = np.clip((data + clim) / (2.0 * clim), 0.0, 1.0)
    rgb = (colormaps["coolwarm"](norm)[..., :3] * 255.0).astype(np.uint8)
    brain = mask > 0
    if active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
        not_scored = brain & ~active
        rgb[not_scored] = NOT_SCORED_GRAY_UINT8
        rgb[~brain] = 255
        rgb[brain & ~not_scored & ~np.isfinite(data)] = 255
    else:
        rgb[~brain] = 255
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



def upsample_mask(mask: np.ndarray, scale: float, ox: int, oy: int, width: int, height: int) -> np.ndarray:
    ny, nx = mask.shape
    tw, th = int(round(nx * scale)), int(round(ny * scale))
    im = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize((tw, th), Image.Resampling.NEAREST)
    canvas = Image.new("L", (width, height), 0)
    canvas.paste(im, (ox, oy))
    return np.asarray(canvas) > 0


def overlay_rois(
    dest: Image.Image,
    roi_masks: dict[str, np.ndarray],
    scale: float,
    ox: int,
    oy: int,
    fill_alpha: float = ROI_FILL_ALPHA,
) -> None:
    """Colored stroke + light fill, with a white halo. Full-slice outlines, no zoom inset."""
    arr = np.asarray(dest).copy()
    h, w = arr.shape[:2]
    for name in TISSUE_ORDER:
        up = upsample_mask(roi_masks[name], scale, ox, oy, w, h)
        color = np.array(TISSUE_COLOR[name], dtype=np.float64)
        fill = arr[up].astype(np.float64)
        arr[up] = np.clip(fill * (1.0 - fill_alpha) + color * fill_alpha, 0, 255).astype(np.uint8)
        neigh = np.ones_like(up)
        neigh[1:, :] &= up[:-1, :]
        neigh[:-1, :] &= up[1:, :]
        neigh[:, 1:] &= up[:, :-1]
        neigh[:, :-1] &= up[:, 1:]
        border = up & ~neigh

        def dilate(b: np.ndarray) -> np.ndarray:
            o = b.copy()
            o[1:, :] |= b[:-1, :]
            o[:-1, :] |= b[1:, :]
            o[:, 1:] |= b[:, :-1]
            o[:, :-1] |= b[:, 1:]
            return o

        halo = dilate(dilate(border))
        outline = dilate(border)
        arr[halo] = np.array((255, 255, 255), dtype=np.uint8)
        arr[outline] = np.array(TISSUE_COLOR[name], dtype=np.uint8)
    dest.paste(Image.fromarray(arr, mode="RGB"))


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

    bar_w = 14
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
    draw.rectangle([pad_l, 0, pad_l + bar_w - 1, height - 1], outline=(200, 200, 200), width=1)
    tx = pad_l + bar_w + 6
    tick_font = fonts["tiny"]
    draw.text((tx, 0), _short_tick(vmax), font=tick_font, fill=INK, anchor="lt")
    draw.text((tx, height // 2), unit, font=tick_font, fill=MUTED, anchor="lm")
    draw.text((tx, height - 1), _short_tick(vmin), font=tick_font, fill=INK, anchor="lb")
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
    from matplotlib import font_manager

    plex = _plex_path_for_mpl(400)
    if plex.is_file():
        font_manager.fontManager.addfont(str(plex))
    plt.rcParams.update(
        {
            "font.family": "IBM Plex Sans",
            "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "mathtext.default": "regular",
        }
    )


def render_curve_stack(width: int, height: int, panels: list[dict]) -> Image.Image:
    """Three stacked measured-point + fitted-curve plots, typography only."""
    _mpl_setup()
    import matplotlib.pyplot as plt

    dpi = 100
    fig, axes = plt.subplots(len(panels), 1, figsize=(width / dpi, height / dpi), dpi=dpi)
    if len(panels) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.16, right=0.97, top=0.94, bottom=0.10, hspace=0.55)
    for ax, panel in zip(axes, panels):
        color = panel["color"]
        ax.set_title(panel["title"], loc="left", pad=6, fontsize=9)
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
        ax.plot(
            panel["x_meas"],
            panel["y_meas"],
            linestyle="none",
            marker=panel.get("marker", "o"),
            markersize=6,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.1,
            label=panel.get("meas_label", "measured"),
            zorder=4,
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
                    markeredgewidth=1.1,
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
        if panel is panels[-1]:
            ax.set_xlabel(panel.get("xlabel", ""))
        if panel.get("xscale"):
            ax.set_xscale(panel["xscale"])
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc="best", frameon=False, fontsize=6, borderpad=0.2, handletextpad=0.3)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    im = Image.fromarray(buf, mode="RGB")
    if im.size != (width, height):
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
    roi_masks: dict[str, np.ndarray] | None,
    colorbar: tuple | None = None,
    mask: np.ndarray | None = None,
) -> None:
    """Nearest-neighbour slice, full-slice ROI outlines, colorbar as tall as the image."""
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
    gap = 6 if colorbar is not None else 0
    scale = min((img_box_w - cb_w - gap) / nx, img_box_h / ny)
    w = max(1, int(round(nx * scale)))
    h = max(1, int(round(ny * scale)))
    scale = w / nx
    im = Image.fromarray(rgb, mode="RGB").resize((w, h), Image.Resampling.NEAREST)
    group_w = w + gap + cb_w
    ox = x0 + max(0, (img_box_w - group_w) // 2)
    oy = img_top + max(0, (img_box_h - h) // 2)
    dest.paste(im, (ox, oy))
    if roi_masks is not None:
        overlay_rois(dest, roi_masks, scale, ox, oy)
    if colorbar is not None:
        vmin, vmax, unit, diverging, cmap_name = colorbar
        cb = colorbar_strip(h, cb_w, vmin, vmax, cmap_name, fonts, unit, diverging=diverging)
        dest.paste(cb, (ox + w + gap, oy))


def reserved_body(fonts: dict[str, ImageFont.FreeTypeFont]) -> tuple[int, int, int]:
    """Shared body size: 1 title line, 4 caption lines, 1 running-footer line."""
    content_w = CANVAS_W - 2 * MARGIN_X
    header_h = (
        MARGIN_Y
        + _line_step(fonts["title"])
        + 8
        + CAPTION_LEADING * 4
        + 8
        + 1
        + 8
    )
    footer_h = 8 + 1 + 8 + _line_step(fonts["footer"]) + MARGIN_Y
    body_h = CANVAS_H - header_h - footer_h
    gap = 16
    left_w = int(content_w * 0.54)
    right_w = content_w - left_w - gap
    return left_w, right_w, body_h


def _fit_panel(im: Image.Image, tw: int, th: int) -> Image.Image:
    if im.size == (tw, th):
        return im
    out = Image.new("RGB", (tw, th), BG)
    scale = min(tw / im.size[0], th / im.size[1])
    nw, nh = max(1, int(round(im.size[0] * scale))), max(1, int(round(im.size[1] * scale)))
    resized = im.resize((nw, nh), Image.Resampling.NEAREST)
    out.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return out


def compose_frame(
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
    y += 8
    for line in _wrap(caption, fonts["caption"], content_w)[:6]:
        if line == "":
            y += 6
            continue
        draw.text((MARGIN_X, y), line, font=fonts["caption"], fill=INK, anchor="lt")
        y += CAPTION_LEADING
    y += 8
    draw.line([(MARGIN_X, y), (CANVAS_W - MARGIN_X, y)], fill=RULE, width=1)
    y += 8
    footer_lines = _wrap(footer, fonts["footer"], content_w)
    footer_h = 8 + 1 + 8 + _line_step(fonts["footer"]) * len(footer_lines) + MARGIN_Y
    body_bottom = CANVAS_H - footer_h
    actual_h = max(40, body_bottom - y)
    left_f = _fit_panel(left, left_w, actual_h)
    right_f = _fit_panel(right, right_w, actual_h)
    canvas.paste(left_f, (MARGIN_X, y))
    canvas.paste(right_f, (MARGIN_X + left_w + 16, y))
    fy = y + actual_h
    draw.line([(MARGIN_X, fy), (CANVAS_W - MARGIN_X, fy)], fill=RULE, width=1)
    fy += 8
    for line in footer_lines:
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
    roi_masks: dict[str, np.ndarray],
    mask: np.ndarray,
    width: int,
    height: int,
    cmap: str = "viridis",
    diverging: bool = False,
) -> Image.Image:
    panel = blank_panel(width, height)
    cb = (vmin, vmax, unit, diverging, "coolwarm" if diverging else cmap)
    paste_labeled_slice(panel, rgb, (0, 0, width, height), label, fonts, roi_masks, cb, mask=mask)
    return panel


def left_grid(
    items: list[tuple[np.ndarray, str, tuple[float, float], str, bool]],
    fonts: dict,
    roi_masks: dict[str, np.ndarray],
    mask: np.ndarray,
    width: int,
    height: int,
) -> Image.Image:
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
            panel, rgb, (x0, y0, x0 + cell_w, y0 + cell_h), label, fonts, roi_masks, cb, mask=mask
        )
    return panel


def load_run(
    scratch: Path,
    official_metrics: Path,
    phantom,
    *,
    isolated_candidate: bool = False,
) -> dict:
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
    if not isolated_candidate:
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

    roi_masks, roi_records = choose_rois(phantom.labels, mask)
    compartments = getattr(phantom, "brainweb_compartments", None)
    if compartments is not None:
        for name in TISSUE_ORDER:
            roi_records[name]["compartments"] = roi_compartment_counts(
                roi_masks[name], compartments
            )
    roi_fits = fit_roi_mean_curves(
        contrasts,
        phantom,
        roi_masks,
        roi_records,
        verify_expected_fits=not isolated_candidate,
    )
    csf = roi_fits["CSF"]["fits"]
    csf_honesty = format_csf_honesty(csf["F"], csf["kr"])
    literature = None
    sc_mask = None
    if compartments is not None:
        literature = literature_maps_on_single_compartment(compartments)
        sc_mask = single_compartment_mask(compartments)
    angles, offsets = default_qmt_protocol()
    return {
        "official": official,
        "isolated_candidate": isolated_candidate,
        "scratch_metrics": scratch_metrics,
        "csf_honesty": csf_honesty,
        "literature": literature,
        "sc_mask": sc_mask,
        "contrasts": contrasts,
        "fitted": fitted,
        "mask": mask,
        "m0": m0,
        "roi_masks": roi_masks,
        "roi_records": roi_records,
        "roi_fits": roi_fits,
        "angles": angles,
        "offsets": offsets,
        "phantom": phantom,
    }


def roi_residuals(run: dict) -> dict[str, dict]:
    """Residuals of the ROI-mean curves against the mean-curve fits. Geometry is not changed."""
    contrasts = run["contrasts"]
    fa = np.asarray(contrasts["VFA_FA"], dtype=np.float64)
    tr = float(contrasts["VFA_TR"])
    te = np.asarray(contrasts["MESE_TE"], dtype=np.float64)
    out: dict[str, dict] = {}
    for name in TISSUE_ORDER:
        item = run["roi_fits"][name]
        fits = item["fits"]
        meas_vfa = item["mean_curves"]["VFA"]
        pred_vfa = spgr_curve(fa, tr, fits["T1"], fits["M0"])
        meas_mese = item["mean_curves"]["MESE"]
        pred_mese = fits["T2_S0"] * np.exp(-te / max(fits["T2"], 1e-6))
        meas_qmt = item["mean_curves"]["qMTdata"]
        pred_qmt = qmt_scaled_curve(
            meas_qmt, fits["F"], fits["kr"], fits["R1f"], run["angles"], run["offsets"]
        )
        rec = run["roi_records"][name]
        out[name] = {
            "center_row": rec["center_row"],
            "center_col": rec["center_col"],
            "voxel_count": rec["voxel_count"],
            "design": item["design"],
            "fit": {
                "T1": fits["T1"],
                "T2": fits["T2"],
                "M0": fits["M0"],
                "MTR": fits["MTR"],
                "MTsat": fits["MTsat"],
                "F": fits["F"],
                "kr": fits["kr"],
            },
            "vfa_rmse": float(np.sqrt(np.mean((meas_vfa - pred_vfa) ** 2))),
            "mese_rmse": float(np.sqrt(np.mean((meas_mese - pred_mese) ** 2))),
            "qmt_rmse": float(np.sqrt(np.mean((meas_qmt - pred_qmt) ** 2))),
        }
    return out


def roi_title(name: str, item: dict, extra: str) -> str:
    r, c = item["center"]
    n = item["voxel_count"]
    return f"{name}  ROI mean  n = {n}  (row {r}, col {c})    {extra}"


def vfa_stack(run: dict, width: int, height: int, show_model: bool, highlight_idx: int | None = None) -> Image.Image:
    fa = np.asarray(run["contrasts"]["VFA_FA"], dtype=np.float64)
    tr = float(run["contrasts"]["VFA_TR"])
    fa_line = np.linspace(1.0, 40.0, 200)
    values = []
    built = []
    for name in TISSUE_ORDER:
        item = run["roi_fits"][name]
        meas = item["mean_curves"]["VFA"]
        model = spgr_curve(fa_line, tr, item["fits"]["T1"], item["fits"]["M0"])
        design = spgr_curve(fa_line, tr, item["design"]["T1"], item["fits"]["M0"])
        values.extend([meas, model, design])
        built.append((name, item, meas, model, design))
    ylim = curve_ylim(values)
    panels = []
    for name, item, meas, model, design in built:
        panel = {
            "title": roi_title(name, item, f"T1 fit {item['fits']['T1']:.3f} s"),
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
    te = np.asarray(run["contrasts"]["MESE_TE"], dtype=np.float64) * 1000.0
    te_line = np.linspace(0.0, 90.0, 200)
    values = []
    built = []
    for name in TISSUE_ORDER:
        item = run["roi_fits"][name]
        meas = item["mean_curves"]["MESE"]
        t2 = item["fits"]["T2"]
        s0 = item["fits"]["T2_S0"]
        model = s0 * np.exp(-(te_line / 1000.0) / max(t2, 1e-6))
        values.extend([meas, model])
        built.append((name, item, meas, model, t2))
    ylim = curve_ylim(values)
    panels = []
    for name, item, meas, model, t2 in built:
        panel = {
            "title": roi_title(name, item, f"T2 fit {t2*1000:.1f} ms"),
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
    angles = run["angles"]
    offsets = run["offsets"]
    markers = {142.0: "o", 426.0: "s", 1000.0: "^"}
    unique_ang = [142.0, 426.0, 1000.0]
    values = []
    built = []
    for name in TISSUE_ORDER:
        item = run["roi_fits"][name]
        meas = item["mean_curves"]["qMTdata"]
        f = item["fits"]["F"]
        kr = item["fits"]["kr"]
        pred = qmt_scaled_curve(meas, f, kr, item["fits"]["R1f"], angles, offsets)
        values.extend([meas, pred])
        built.append((name, item, meas, pred, f, kr))
    ylim = curve_ylim(values)
    panels = []
    for name, item, meas, pred, f, kr in built:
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
        panels.append(
            {
                "title": roi_title(
                    name, item, f"F {f:.5f},  kr {kr:.2f} /s" if name == "CSF" else f"F {f:.4f},  kr {kr:.2f} /s"
                ),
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
                "meas_label": "142°",
            }
        )
    return render_curve_stack(width, height, panels)


def legend_panel(width: int, height: int, fonts: dict, run: dict) -> Image.Image:
    """Title-frame right panel: centers, voxel counts, and that the ROIs do not overlap."""
    panel = blank_panel(width, height)
    draw = ImageDraw.Draw(panel)
    y = 8
    draw.text((8, y), "Locked tissue ROIs", font=fonts["chip"], fill=INK, anchor="lt")
    y += _line_step(fonts["chip"]) + 8
    intro = "WTA label disks; mean signals use the compartment-sum forward model."
    for line in _wrap(intro, fonts["body"], width - 16):
        draw.text((8, y), line, font=fonts["body"], fill=MUTED, anchor="lt")
        y += _line_step(fonts["body"])
    y += 10
    for name in TISSUE_ORDER:
        rec = run["roi_records"][name]
        swatch = tuple(int(0.28 * c + 0.72 * 255) for c in TISSUE_COLOR[name])
        draw.rectangle([8, y + 2, 22, y + 16], outline=TISSUE_COLOR[name], width=2, fill=swatch)
        comp = rec.get("compartments", {})
        sc = comp.get("single_compartment_voxels", "?")
        mx = comp.get("mixed_voxels", "?")
        text = (
            f"{name}:  n = {rec['voxel_count']}  sc {sc}  mix {mx}  "
            f"({rec['center_row']}, {rec['center_col']})"
        )
        draw.text((30, y), text, font=fonts["table"], fill=TISSUE_COLOR[name], anchor="lt")
        y += 24
    return panel


def metrics_panel(width: int, height: int, fonts: dict, run: dict) -> Image.Image:
    panel = blank_panel(width, height)
    draw = ImageDraw.Draw(panel)
    isolated = bool(run.get("isolated_candidate"))
    stats = run["scratch_metrics"]["stats"] if isolated else run["official"]["stats"]
    rows = metrics_rows(stats)
    text_w = width - 16
    csf_font = fonts["body"]
    csf_lines = _wrap_csf_honesty_panel(run["csf_honesty"], csf_font, text_w)
    csf_block = len(csf_lines) * _line_step(csf_font) + 8
    max_y = height - csf_block
    y = 8
    title = (
        "Whole-slice metrics (compartment-sum run, seed 42)"
        if isolated
        else "Official whole-slice hero metrics (seed 42)"
    )
    draw.text((8, y), title, font=fonts["medium"], fill=INK, anchor="lt")
    y += _line_step(fonts["medium"]) + 6
    note = (
        "Scratch metrics from this forward-model run; not the committed docs/demo_outputs/metrics.json."
        if isolated
        else (
            "MTsat R² is 0.9996 (JSON 0.999559), not 1.000. "
            "White-matter F and kr R² stay undefined. These are whole-slice figures, not ROI averages."
        )
    )
    y = _draw_wrapped_lines(
        draw,
        _wrap(note, fonts["body"], text_w),
        8,
        y,
        fonts["body"],
        MUTED,
        max_y=max_y,
    )
    y += 6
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
    max_r2 = xs[-1] + col_w[-1]
    if max_r2 > width - 8:
        overflow = max_r2 - (width - 8)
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
    y += 12
    draw.line([(8, y), (width - 8, y)], fill=RULE, width=1)
    y += 10
    draw.text((8, y), "ROI-mean curve fits (this seed-42 run)", font=fonts["medium"], fill=INK, anchor="lt")
    y += _line_step(fonts["medium"]) + 6
    note2 = (
        "Closed-form T1, T2, MTR, MTsat and Sled–Pike qMT fitted to the mean signal of each ROI. "
        "Not a replacement for the committed official table in docs/demo_outputs/metrics.json."
    )
    if isolated:
        gm_kr = float(run["roi_fits"]["GM"]["fits"]["kr"])
        note_mixed = (
            "GM ROI (45/49 voxels mixed with CSF) and WM ROI (5/49 mixed with GM): mean-curve "
            f"fits are effective parameters. GM kr {gm_kr:.2f} /s vs literature class 16 is not "
            "single-compartment recovery failure."
        )
        y = _draw_wrapped_lines(
            draw,
            _wrap(note_mixed, fonts["body"], text_w),
            8,
            y,
            fonts["body"],
            MUTED,
            max_y=max_y,
        )
        y += 2
    y = _draw_wrapped_lines(
        draw,
        _wrap(note2, fonts["body"], text_w),
        8,
        y,
        fonts["body"],
        MUTED,
        max_y=max_y,
    )
    y += 6
    roi_header = ("Tissue", "n", "T1 (s)", "T2 (s)", "F", "kr (/s)")
    roi_rows = [roi_header]
    for name in TISSUE_ORDER:
        item = run["roi_fits"][name]
        fits = item["fits"]
        f_txt = f"{fits['F']:.5f}" if name == "CSF" else f"{fits['F']:.4f}"
        t2_txt = f"{fits['T2']:.3f}" if name != "WM" else f"{fits['T2']:.4f}"
        if name == "GM":
            t2_txt = f"{fits['T2']:.3f}"
        roi_rows.append(
            (
                name,
                str(item["voxel_count"]),
                f"{fits['T1']:.3f}",
                t2_txt,
                f_txt,
                f"{fits['kr']:.2f}",
            )
        )
    col_x = [8, 80, 140, 230, 320, 420]
    for i, row in enumerate(roi_rows):
        if y + 20 > max_y:
            raise SystemExit("Metrics ROI table overflow before CSF honesty line.")
        font = fonts["table_b"] if i == 0 else fonts["table"]
        for cx, val in zip(col_x, row):
            draw.text((cx, y), val, font=font, fill=INK, anchor="lt")
        y += 19
        if i == 0:
            draw.line([(8, y - 3), (width - 12, y - 3)], fill=RULE, width=1)
            y += 2
    y += 6
    csf_y = height - csf_block
    _draw_wrapped_lines(
        draw,
        csf_lines,
        8,
        csf_y,
        csf_font,
        MUTED,
        max_y=height - 4,
    )
    return panel


def arr_rgb(
    arr: np.ndarray,
    mask: np.ndarray,
    window: list[float],
    diverging: bool = False,
    *,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    if diverging:
        return colorize_error(
            arr,
            mask,
            max(abs(window[0]), abs(window[1])),
            active_mask=active_mask,
        )
    return colorize(arr, mask, window[0], window[1], active_mask=active_mask)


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
    roi_masks = run["roi_masks"]
    lit = run.get("literature")
    sc_mask = run.get("sc_mask")
    frames: list[tuple[Image.Image, int, str]] = []
    compare = None
    if lit is not None and sc_mask is not None:
        compare = (mask > 0) & np.asarray(sc_mask, dtype=bool)

    recovery_caption = (
        "Truth and error use single-compartment literature parameters; mixed voxels are "
        "filled in gray (not scored) and must not be read as recovery error or fit failure. "
        "Fit panels use the full brain mask."
    )
    qmt_recovery_caption = (
        recovery_caption
        + " Official qMT nmae still reports single-compartment white matter only "
        "(qMT_F_WM / qMT_kr_WM). CSF F and kr are weakly constrained. Error colorbars are "
        "fixed at F ±0.060 and kr ±10 /s; CSF residuals may saturate."
    )

    def pack(title, caption, footer, left, right, duration, key):
        image = compose_frame(fonts, title, caption, footer, left, right, left_w, right_w, body_h)
        frames.append((image, duration, key))

    def single(arr, key, label, unit):
        rgb = arr_rgb(arr, mask, windows[key])
        return left_single(
            rgb, label, unit, windows[key][0], windows[key][1], fonts, roi_masks, mask, left_w, body_h
        )

    def recovery_triple(est, ref, map_key, unit, title_prefix):
        if compare is None:
            raise SystemExit("recovery_triple requires literature maps and sc_mask")
        err = np.asarray(est, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
        w_truth = windows.get(map_key + "_truth", windows[map_key])
        items = [
            (
                arr_rgb(ref, mask, w_truth, active_mask=compare),
                f"{title_prefix} truth (sc)",
                w_truth,
                unit,
                False,
            ),
            (
                arr_rgb(est, mask, windows[map_key]),
                f"{title_prefix} fit",
                windows[map_key],
                unit,
                False,
            ),
            (
                arr_rgb(
                    err,
                    mask,
                    windows[map_key + "_err"],
                    diverging=True,
                    active_mask=compare,
                ),
                f"{title_prefix} error (sc)",
                windows[map_key + "_err"],
                unit,
                True,
            ),
        ]
        return left_grid(items, fonts, roi_masks, mask, left_w, body_h)

    vfa_points = vfa_stack(run, right_w, body_h, show_model=False)
    vfa_model = vfa_stack(run, right_w, body_h, show_model=True)
    vfa_by_fa = [vfa_stack(run, right_w, body_h, show_model=False, highlight_idx=i) for i in range(3)]
    mese_points = mese_stack(run, right_w, body_h, show_model=False)
    mese_model = mese_stack(run, right_w, body_h, show_model=True)
    qmt_model = qmt_stack(run, right_w, body_h)
    voxel_panel = legend_panel(right_w, body_h, fonts, run)

    pack(
        "Signal and model walkthrough",
        "BrainWeb subject 04, mid-axial z = 182, seed 42. Educational digital phantom, not an in-vivo scan.\n"
        + ROI_SIGNAL_CAPTION,
        FOOTER_RUNNING + "\n" + FOOTER_FULL,
        single(phantom.PD, "PD_outline", "Proton density (phantom outline)", "PD"),
        voxel_panel,
        DUR_MAP_MS,
        "title",
    )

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
        "Real VFA volumes at 5°, 20° and 35° (TR 15 ms) from this seed-42 run. One display window for the family. "
        "The curves use the mean VFA signal in each ROI.",
        FOOTER_RUNNING,
        left_grid(vfa_items, fonts, roi_masks, mask, left_w, body_h),
        vfa_by_fa[1],
        DUR_GRID_MS,
        "vfa_contrasts",
    )

    pack(
        "VFA signal and Ernst / SPGR model",
        "Measured points are the mean VFA signal in each ROI. The spoiled-GRE curve is the closed-form DESPOT1 fit of that mean curve. The dashed curve is the same M0 at the design T1.\n"
        "Bright ventricles follow the design CSF T1 of 4.0 s, the opposite of T1-weighted anatomy.",
        FOOTER_RUNNING,
        single(fitted["T1"], "T1", "Fitted T1 (shown for context)", "s"),
        vfa_model,
        DUR_CURVE_MS,
        "vfa_curves",
    )

    pack(
        "Fitted T1 map",
        "Closed-form DESPOT1 linear least squares on the whole-slice maps. Bright ventricles follow the design CSF T1 of 4.0 s. The curves are the ROI-mean VFA fits.",
        FOOTER_RUNNING,
        single(fitted["T1"], "T1", "Fitted T1", "s"),
        vfa_model,
        DUR_MAP_MS,
        "t1_map",
    )
    pack(
        "T1: reference, fit, and error",
        recovery_caption,
        FOOTER_RUNNING,
        recovery_triple(fitted["T1"], lit["T1"], "T1", "s", "T1"),
        vfa_model,
        DUR_MAP_MS,
        "t1_triple",
    )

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
        "Real echoes at TE 10, 20, 40 and 80 ms from this seed-42 run. One display window for the family. The curves use the mean MESE signal in each ROI.",
        FOOTER_RUNNING,
        left_grid(mese_items, fonts, roi_masks, mask, left_w, body_h),
        mese_points,
        DUR_GRID_MS,
        "mese_contrasts",
    )

    pack(
        "MESE signal and mono-exponential model",
        "Measured points are the mean echo signal in each ROI. The mono-exponential is the log-linear fit of that mean curve (S0 from the same fit).",
        FOOTER_RUNNING,
        single(fitted["T2"], "T2", "Fitted T2 (shown for context)", "s"),
        mese_model,
        DUR_CURVE_MS,
        "t2_curves",
    )

    pack(
        "Fitted T2 map",
        "Closed-form log-linear fit on the whole-slice maps. Bright ventricles follow the design CSF T2 of about 0.33 s. The curves are the ROI-mean MESE fits.",
        FOOTER_RUNNING,
        single(fitted["T2"], "T2", "Fitted T2", "s"),
        mese_model,
        DUR_MAP_MS,
        "t2_map",
    )
    pack(
        "T2: reference, fit, and error",
        recovery_caption,
        FOOTER_RUNNING,
        recovery_triple(fitted["T2"], lit["T2"], "T2", "s", "T2"),
        mese_model,
        DUR_MAP_MS,
        "t2_triple",
    )

    mpm = []
    for key, label in (("PDw", "PDw"), ("T1w", "T1w"), ("MTon", "MT on"), ("MToff", "MT off")):
        mpm.append((arr_rgb(contrasts[key], mask, windows[key]), label, windows[key], "a.u.", False))
    pack(
        "MPM contrasts",
        "Real PDw, T1w, MT-on and MT-off volumes from this run. MTR and MTsat on the maps are evaluated from these volumes. The ROIs mark the mean-signal regions used for the curves.",
        FOOTER_RUNNING,
        left_grid(mpm, fonts, roi_masks, mask, left_w, body_h),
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
        "MTR is a closed-form ratio. MTsat uses the Helms formula. Both maps are evaluated from the MPM volumes. ROI-mean MTR and MTsat are listed on the metrics frame.",
        FOOTER_RUNNING,
        left_grid(mt_maps, fonts, roi_masks, mask, left_w, body_h),
        voxel_panel,
        DUR_MAP_MS,
        "mtr_mtsat",
    )

    pd_mtv = [
        (arr_rgb(fitted["PD"], mask, windows["PD"]), "PD (CSF = 1)", windows["PD"], "PD", False),
        (arr_rgb(fitted["MTV"], mask, windows["MTV"]), "MTV = 1 − PD", windows["MTV"], "MTV", False),
    ]
    pack(
        "PD and MTV",
        "CSF-calibrated PD and MTV = 1 − PD. This is the simplified Mezer step with a shared CSF median, not the spline pipeline.",
        FOOTER_RUNNING,
        left_grid(pd_mtv, fonts, roi_masks, mask, left_w, body_h),
        voxel_panel,
        DUR_MAP_MS,
        "pd_mtv",
    )

    pack(
        "qMT preparations and Sled–Pike RP model",
        "Fifteen measured points are the mean qMT signal in each ROI. The Sled–Pike RP curve is fitted to that mean curve, with R1r fixed equal to the VFA R1f of the same ROI. Marker shapes are the 142°, 426° and 1000° pulses; the axis is MT offset.\n"
        + run["csf_honesty"],
        FOOTER_RUNNING,
        left_grid(
            [
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "Fitted F (context)", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["qMT_kr"], mask, windows["qMT_kr"]), "Fitted kr (context)", windows["qMT_kr"], "/s", False),
            ],
            fonts,
            roi_masks,
            mask,
            left_w,
            body_h,
        ),
        qmt_model,
        DUR_QMT_CURVE_MS,
        "qmt_curves",
    )

    pack(
        "Fitted qMT maps",
        "F and kr from the voxel-wise Sled–Pike RP fit (qmt-step 1, R1f from VFA, CSF not clamped). The curves are the ROI-mean qMT fits.\n"
        + run["csf_honesty"],
        FOOTER_RUNNING,
        left_grid(
            [
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "Fitted F", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["qMT_kr"], mask, windows["qMT_kr"]), "Fitted kr", windows["qMT_kr"], "/s", False),
            ],
            fonts,
            roi_masks,
            mask,
            left_w,
            body_h,
        ),
        qmt_model,
        DUR_MAP_MS,
        "qmt_maps",
    )
    f_err = np.asarray(fitted["qMT_F"], dtype=np.float64) - np.asarray(lit["F"], dtype=np.float64)
    kr_err = np.asarray(fitted["qMT_kr"], dtype=np.float64) - np.asarray(lit["kr"], dtype=np.float64)
    pack(
        "qMT: reference, fit, and error",
        qmt_recovery_caption + "\n" + run["csf_honesty"],
        FOOTER_RUNNING,
        left_grid(
            [
                (
                    arr_rgb(lit["F"], mask, windows["qMT_F_truth"], active_mask=compare),
                    "F truth (sc)",
                    windows["qMT_F_truth"],
                    "F",
                    False,
                ),
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "F fit", windows["qMT_F"], "F", False),
                (
                    arr_rgb(f_err, mask, windows["F_err"], diverging=True, active_mask=compare),
                    "F error (sc)",
                    windows["F_err"],
                    "F",
                    True,
                ),
                (
                    arr_rgb(lit["kr"], mask, windows["qMT_kr_truth"], active_mask=compare),
                    "kr truth (sc)",
                    windows["qMT_kr_truth"],
                    "/s",
                    False,
                ),
                (arr_rgb(fitted["qMT_kr"], mask, windows["qMT_kr"]), "kr fit", windows["qMT_kr"], "/s", False),
                (
                    arr_rgb(kr_err, mask, windows["kr_err"], diverging=True, active_mask=compare),
                    "kr error (sc)",
                    windows["kr_err"],
                    "/s",
                    True,
                ),
            ],
            fonts,
            roi_masks,
            mask,
            left_w,
            body_h,
        ),
        qmt_model,
        DUR_MAP_MS,
        "qmt_triple",
    )
    metrics_caption = (
        "The upper table is scratch whole-slice metrics from this compartment-sum forward-model "
        "run (seed 42). It is not the committed docs/demo_outputs/metrics.json. White-matter F "
        "and kr R² stay undefined. GM ROI (45/49 voxels mixed with CSF) and WM ROI (5/49 mixed "
        "with GM) mean-curve fits are effective parameters. The lower table is ROI-mean curve "
        "fits from this same run.\n"
        + run["csf_honesty"]
        if run.get("isolated_candidate")
        else (
            "The upper table is the official whole-slice hero summary (seed 42). MTsat R² is "
            "0.9996 (JSON 0.999559), not 1.000. White-matter F and kr R² stay undefined. The "
            "lower table is the ROI-mean curve fits from this same run.\n"
            + run["csf_honesty"]
        )
    )
    pack(
        "Internal-consistency metrics (seed 42)",
        metrics_caption,
        FOOTER_RUNNING + "\n" + FOOTER_FULL,
        left_grid(
            [
                (arr_rgb(fitted["T1"], mask, windows["T1"]), "T1", windows["T1"], "s", False),
                (arr_rgb(fitted["T2"], mask, windows["T2"]), "T2", windows["T2"], "s", False),
                (arr_rgb(fitted["qMT_F"], mask, windows["qMT_F"]), "F", windows["qMT_F"], "F", False),
                (arr_rgb(fitted["MTV"], mask, windows["MTV"]), "MTV", windows["MTV"], "MTV", False),
            ],
            fonts,
            roi_masks,
            mask,
            left_w,
            body_h,
        ),
        metrics_panel(right_w, body_h, fonts, run),
        DUR_METRICS_MS,
        "metrics",
    )
    return frames
def display_windows(run: dict) -> dict[str, list[float]]:
    fitted = run["fitted"]
    contrasts = run["contrasts"]
    mask = run["mask"]
    phantom = run["phantom"]
    lit = run.get("literature")
    sc_mask = run.get("sc_mask")
    sc_active = None
    if lit is not None and sc_mask is not None:
        sc_active = (mask > 0) & np.asarray(sc_mask, dtype=bool)
    sc_float = sc_active.astype(np.float32) if sc_active is not None else mask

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
    if lit is not None and sc_active is not None:
        windows["T1_truth"] = list(window_from_finished(lit["T1"], sc_float, "T1"))
        windows["T2_truth"] = list(window_from_finished(lit["T2"], sc_float, "T2"))
        windows["qMT_F_truth"] = list(window_from_finished(lit["F"], sc_float, "qMT_F"))
        windows["qMT_kr_truth"] = list(window_from_finished(lit["kr"], sc_float, "qMT_kr"))
        for map_key, est_key, ref_key in (
            ("T1", "T1", "T1"),
            ("T2", "T2", "T2"),
        ):
            err = np.asarray(fitted[est_key], dtype=np.float64) - np.asarray(lit[ref_key], dtype=np.float64)
            finite = sc_active & np.isfinite(lit[ref_key]) & np.isfinite(err)
            vals = np.abs(err[finite])
            clim = float(np.percentile(vals, 99)) if vals.size else 0.01
            clim = max(clim, 1e-6)
            windows[map_key + "_err"] = [-clim, clim]
        windows["F_err"] = [-0.06, 0.06]
        windows["kr_err"] = [-10.0, 10.0]
    else:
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
    rois_public = {}
    overlaps = None
    for name in TISSUE_ORDER:
        rec = run["roi_records"][name]
        rois_public[name] = {
            "center_row": rec["center_row"],
            "center_col": rec["center_col"],
            "voxel_count": rec["voxel_count"],
            "distance_transform_at_center": rec["distance_transform_at_center"],
            "target_radius_voxels": rec["target_radius_voxels"],
            "disk_rule": rec["disk_rule"],
        }
        overlaps = rec["overlaps"]
    roi_fits_public = {}
    for name in TISSUE_ORDER:
        item = run["roi_fits"][name]
        roi_fits_public[name] = {
            "center": list(item["center"]),
            "voxel_count": item["voxel_count"],
            "T1_s": item["fits"]["T1"],
            "T2_s": item["fits"]["T2"],
            "M0": item["fits"]["M0"],
            "MTR": item["fits"]["MTR"],
            "MTsat": item["fits"]["MTsat"],
            "qMT_F": item["fits"]["F"],
            "qMT_kr_per_s": item["fits"]["kr"],
            "qMT_R1f_from_VFA": item["fits"]["R1f"],
            "design": item["design"],
        }
    payload = {
        "object": "BrainWeb subject 04, mid-axial z = 182, stored slice 217×181, in-plane subsample 2",
        "seed": 42,
        "phantom": "brain",
        "qmt_step": 1,
        "scratch_command": "python scripts/run_demo.py --phantom brain --seed 42 --out /tmp/aqmri-fitting-src --qmt-step 1",
        "metrics_stats_match_official": not run.get("isolated_candidate"),
        "grid": {
            "ny": int(run["phantom"].ny),
            "nx": int(run["phantom"].nx),
            "shape_row_col": [int(run["phantom"].ny), int(run["phantom"].nx)],
            "note": "Stored hero slice after the loader anterior-up flip. Coordinates are (row, col) on this 217x181 grid. This is not the processed 216x180 k-space / CG-SENSE grid.",
        },
        "rois": rois_public,
        "overlaps_voxel_count": overlaps,
        "any_overlap": bool(overlaps and any(v > 0 for v in overlaps.values())),
        "roi_rule": (
            "On each tissue's winner-take-all mask (build_digital_brain_phantom labels, "
            "threshold 0.01, WM then GM then CSF, intersected with the seed-42 fitted mask), "
            "take the distance-transform maximum. Ties are broken by the lexicographic maximum "
            "of (distance, row, column). Center a disk of target radius 4 "
            "((dr)^2+(dc)^2 <= 16, axis-aligned diameter 9) on that point, then clip the disk "
            "to that tissue mask. Locked centers and counts: WM (67, 111) n=49, "
            "GM (57, 45) n=49, CSF (91, 85) n=49. No overlap."
        ),
        "curve_rule": (
            "Curves and tabulated ROI fits use the mean non-exchanging multi-compartment signal "
            "of each ROI (from contrasts.npz of this scratch run), then the same "
            "closed-form T1/T2/MTR/MTsat and Sled–Pike qMT (_fit_voxel, R1f = 1 / that ROI's "
            "VFA T1, R1r fixed equal to that R1f) on that mean curve. They are not the "
            "arithmetic mean of voxel-level fitted maps."
        ),
        "roi_compartment_counts": {
            name: rois_public[name] | {"compartments": run["roi_records"][name].get("compartments")}
            for name in TISSUE_ORDER
        },
        "roi_mean_fits": roi_fits_public,
        "csf_honesty": run["csf_honesty"],
        "display_windows": {key: [float(a), float(b)] for key, (a, b) in windows.items()},
        "window_rule": "One fixed window per map, taken from the finished array (1st–99th percentile for MTR/MTsat, 0-to-99th otherwise). Contrast families share one window. Frames are not autoscaled. Slices are nearest-neighbour, with no smoothing, denoising, or interpolation to look in-vivo.",
        "roi_residuals": residuals,
        "residual_note": (
            "Residuals of the ROI-mean curves against the mean-curve fits are recorded for reviewers. "
            "When CSF F is near the lower bound, kr is weakly determined."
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
        required=True,
        help="Independent directory for new walkthrough files. Must not be docs/demo_outputs/.",
    )
    parser.add_argument("--no-mp4", action="store_true", help="Skip the optional mp4")
    parser.add_argument(
        "--isolated-candidate",
        action="store_true",
        help="Do not require scratch metrics to match committed docs/demo_outputs/metrics.json "
        "(compartment-sum forward-model candidates).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    docs = (ROOT / "docs" / "demo_outputs").resolve()
    out_dir = args.out_dir.resolve()
    if out_dir == docs:
        raise SystemExit(
            "Refusing to write walkthrough files into docs/demo_outputs/. "
            "Pass a separate --out-dir."
        )
    official_before = {name: _sha256(docs / name) for name in OFFICIAL_HERO}
    official_paths_are_protected(docs, official_before)

    phantom = build_digital_brain_phantom()
    run = load_run(
        args.scratch,
        args.official_metrics,
        phantom,
        isolated_candidate=args.isolated_candidate,
    )
    windows = display_windows(run)
    residuals = roi_residuals(run)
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

    if not args.no_mp4:
        with tempfile.TemporaryDirectory(prefix="walkthrough-mp4-") as tmp:
            try:
                write_mp4(images, durations, mp4_path, Path(tmp))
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
    print("ROI centers (row, col) and voxel counts:")
    for name in TISSUE_ORDER:
        rec = run["roi_records"][name]
        print(f"  {name}: ({rec['center_row']}, {rec['center_col']}) n={rec['voxel_count']}")
    print("ROI-mean fits:")
    for name in TISSUE_ORDER:
        fits = run["roi_fits"][name]["fits"]
        print(f"  {name}: T1={fits['T1']:.4f} s  T2={fits['T2']:.4f} s  F={fits['F']:.5f}  kr={fits['kr']:.2f} /s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
