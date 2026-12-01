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
    """pypulseq spoiled-GRE example (VFA TR 15 ms)."""
    seq = spoiled_gre(20.0, 15e-3, 4e-3, n_adc=64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10, 4))
    try:
        seq.plot(plot_now=False, clear=True, stacked=True)
    except TypeError:
        seq.plot(plot_now=False, clear=True)
    fig.suptitle("Spoiled GRE (pypulseq → Pulseq .seq)", fontsize=11)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_method_schematic(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    boxes = [
        (0.3, 1.2, "pypulseq\nsequence design", "#4C72B0"),
        (3.1, 1.2, "MRzero\nisochromat GRE\n+ map-wise two-pool MT", "#55A868"),
        (6.0, 1.2, "Synthetic\ncontrast volumes", "#C44E52"),
        (8.3, 1.2, "qMRLab-style\nfitting\n(vfa_t1, MESE, mtv,\nqmt_spgr, …)", "#8172B2"),
    ]
    for i, (x, y, text, color) in enumerate(boxes):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), 1.8, 1.2, boxstyle="round", fc=color, alpha=0.25, ec=color))
        ax.text(x + 0.9, y + 0.6, text, ha="center", va="center", fontsize=9)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(boxes[i + 1][0] - 0.1, y + 0.6), xytext=(x + 1.9, y + 0.6),
                        arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title("Pipeline (digital BrainWeb slice phantom)", fontsize=11)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_demo_overview(
    out_path: Path,
    waveform_path: Path,
    schematic_path: Path,
    metrics_path: Path,
    result_maps: dict[str, np.ndarray],
    mask: np.ndarray,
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
    lines = ["3) Metrics (masked)", ""]
    for key in ["T1", "T2", "MTR", "MTsat", "MTV", "qMT_F_WM", "qMT_kr_WM"]:
        if key in stats:
            s = stats[key]
            lines.append(f"{key}: NMAE={s.get('nmae', float('nan')):.3f}  R²={s.get('r2', float('nan')):.3f}")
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

    fig.suptitle("Digital brain qMRI demo (BrainWeb subj04 slice 90, subsample 2)", fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)