"""Demo overview figures: sequence waveform, method schematic, results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pypulseq as pp

from auto_qmri.sequences.pypulseq_protocols import spoiled_gre


def plot_sequence_waveform(out_path: Path) -> None:
    """pypulseq spoiled-GRE example (VFA TR 15 ms).

    ``seq.plot`` opens its own figure (and ``clear=True`` wipes others). The previous
    helper saved a figure created *before* ``plot``, which was only a title bar.
    """
    seq = spoiled_gre(20.0, 15e-3, 4e-3, n_adc=64, n_tr=4, steady_state=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    drawn = seq.plot(plot_now=False, clear=True, stacked=True)
    fig = drawn.fig1
    fig.set_size_inches(11, 7)
    fig.suptitle("Spoiled GRE (pypulseq → Pulseq .seq)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def schematic_box_text(vfa_t2_backend: str) -> list[str]:
    """Labels drawn for one forward-model backend. Hero BrainWeb is analytic."""
    if vfa_t2_backend == "analytic_spgr_and_se":
        forward = "Analytic spoiled GRE\n+ mono-exponential SE\n+ Sled–Pike RP MT"
        title = "Pipeline: analytic spoiled GRE + mono-exponential SE; Sled–Pike RP for MT"
    elif vfa_t2_backend == "mrzero_isochromat":
        forward = "MRzero isochromat GRE\n+ spin-echo\n+ Sled–Pike RP MT"
        title = "Pipeline: MRzero isochromat spoiled GRE + spin-echo; Sled–Pike RP for MT"
    else:
        raise ValueError(f"Unknown VFA/T2 backend: {vfa_t2_backend}")
    return [
        "pypulseq\nsequence design",
        forward,
        "Synthetic\ncontrast volumes",
        "qMRLab-style\nfitting\n(vfa_t1, MESE, mtv,\nqmt_spgr)",
        title,
    ]


def plot_method_schematic(out_path: Path, vfa_t2_backend: str = "analytic_spgr_and_se") -> None:
    labels = schematic_box_text(vfa_t2_backend)
    title = labels[-1]
    texts = labels[:-1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 3.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3)
    ax.axis("off")
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    xs = [0.25, 3.0, 5.85, 8.45]
    boxes = [(x, 1.05, text, color) for x, text, color in zip(xs, texts, colors)]
    for i, (x, y, text, color) in enumerate(boxes):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), 2.2, 1.45, boxstyle="round,pad=0.04", fc=color, alpha=0.25, ec=color,
        ))
        ax.text(x + 1.1, y + 0.72, text, ha="center", va="center", fontsize=8)
        if i < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(boxes[i + 1][0] - 0.08, y + 0.72),
                xytext=(x + 2.28, y + 0.72),
                arrowprops=dict(arrowstyle="->", lw=1.5),
            )
    ax.set_title(title, fontsize=10)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def format_r2(r2: float) -> str:
    """Print R² so a high-SNR value is not rounded to a perfect 1.000.

    Three decimal places turn 0.999559 into 1.000. Four places print 0.9996.
    Non-finite values stay ``nan``. The JSON metric is not rounded.
    """
    if isinstance(r2, (int, float, np.floating)) and np.isfinite(r2):
        return f"{float(r2):.4f}"
    return "nan"


def plot_demo_overview(
    out_path: Path,
    waveform_path: Path,
    schematic_path: Path,
    metrics_path: Path,
    result_maps: dict[str, np.ndarray],
    mask: np.ndarray,
    slice_label: str = "BrainWeb subj04 axial",
) -> None:
    """Single figure: waveform + schematic + metrics + representative maps."""
    from matplotlib.image import imread

    metrics = json.loads(metrics_path.read_text())
    stats = metrics.get("stats", metrics)

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.3], hspace=0.35, wspace=0.25)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(imread(waveform_path))
    ax0.axis("off")
    ax0.set_title("1) Sequence waveform", fontsize=10)

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(imread(schematic_path))
    ax1.axis("off")
    ax1.set_title("2) Simulation → fitting", fontsize=10)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    br = metrics.get("brainweb_recovery")
    if br is not None:
        lines = [
            "3) Metrics",
            "T1/T2/MTR/MTsat/MTV/qMT: single-compartment voxels only.",
            "PD: full brain mask.",
            "",
        ]
    else:
        lines = ["3) Metrics (masked)", ""]
    for key in ["T1", "T2", "PD", "MTR", "MTsat", "MTV", "qMT_F_WM", "qMT_kr_WM"]:
        if key not in stats:
            continue
        s = stats[key]
        nmae = s.get("nmae", float("nan"))
        r2 = s.get("r2", float("nan"))
        line = f"{key}: NMAE={nmae:.3f}  R²={format_r2(r2)}"
        if key == "PD" and isinstance(r2, (int, float)) and r2 < 0:
            line += "  CSF-cal SCALE FAILURE"
        lines.append(line)
    ax2.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=8)
    ax2.set_title("Results summary", fontsize=10)

    maps_show = [
        ("T1", "T1 fit [s]"),
        ("MTR", "MTR [%]"),
        ("MTV", "MTV"),
        ("qMT_F", "qMT F"),
    ]
    for i, (key, title) in enumerate(maps_show):
        ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        arr = result_maps[key]
        active = mask > 0
        vmin, vmax = np.nanpercentile(arr[active], [2, 98])
        ax.imshow(np.where(active, arr, np.nan), cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Digital brain qMRI demo ({slice_label})", fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)