"""Joint waveform, method, and result figure for Cartesian CG-SENSE."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pypulseq as pp

from auto_qmri.sequences.pypulseq_protocols import cartesian_spoiled_gre


def plot_cartesian_waveform(seq: pp.Sequence, out_path: Path, title: str) -> None:
    """Save a pypulseq waveform. ``seq.plot`` draws its own figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")
    drawn = seq.plot(plot_now=False, clear=True, stacked=True)
    fig = drawn.fig1
    fig.set_size_inches(11, 6.2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_cgsense_schematic(out_path: Path) -> None:
    """Four-step schematic. The title states what this recon is not."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    texts = [
        "pypulseq\nCartesian spoiled GRE\nR = 2 ky lines",
        "Ernst-weighted disk\n× synthetic coils\northonormal DFT",
        "Zero-filled inverse DFT\n+ Roemer combination\n(baseline)",
        "CG-SENSE\nEᴴE x = Eᴴ y\nno Tikhonov, no gridding",
    ]
    fig, ax = plt.subplots(figsize=(11, 3.15))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.15)
    ax.axis("off")
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    xs = [0.25, 3.0, 5.85, 8.45]
    for i, (x, text, color) in enumerate(zip(xs, texts, colors)):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, 0.85), 2.25, 1.55, boxstyle="round,pad=0.04", fc=color, alpha=0.25, ec=color,
        ))
        ax.text(x + 1.12, 1.62, text, ha="center", va="center", fontsize=8)
        if i < len(texts) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.08, 1.62),
                xytext=(x + 2.32, 1.62),
                arrowprops=dict(arrowstyle="->", lw=1.5),
            )
    ax.set_title(
        "Known-sensitivity Cartesian CG-SENSE on the circular disk. Not MRzero. Not radial. Not in vivo.",
        fontsize=10,
    )
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _show_mag(ax, image: np.ndarray, title: str, vmin: float, vmax: float) -> None:
    ax.imshow(np.abs(image), cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_cgsense_overview(out_path: Path, result: dict, waveform_path: Path, schematic_path: Path) -> None:
    """One figure: sequence waveform, method, and reconstructions.

    Magnitude panels share the object scale. Error panels do not: each scale
    is that panel's own maximum, and the title carries the NRMSE so a quiet
    CG error map is not mistaken for a zero error.
    """
    from matplotlib.image import imread

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image = result["image"]
    full = result["fully_sampled_roemer"]
    zero_filled = result["zero_filled_roemer"]
    reconstructed = result["cg_sense"]
    nrmse = result["nrmse"]
    sensitivities = result["sensitivities"]
    ky_mask = result["ky_mask"]
    protocol = result["protocol"]
    cg = result["cg"]

    truth = np.abs(image)
    vmax = float(np.percentile(truth, 99.5))
    if vmax <= 0:
        vmax = 1.0

    fig = plt.figure(figsize=(14, 13.0))
    gs = fig.add_gridspec(4, 4, height_ratios=[1.35, 0.85, 1.05, 1.05], hspace=0.45, wspace=0.28)

    ax_w = fig.add_subplot(gs[0, 0:2])
    ax_w.imshow(imread(waveform_path))
    ax_w.axis("off")
    ax_w.set_title("1) Sequence waveform (four of the played TRs)", fontsize=10)

    ax_m = fig.add_subplot(gs[0, 2:4])
    ax_m.imshow(imread(schematic_path))
    ax_m.axis("off")
    ax_m.set_title("2) Method", fontsize=10)

    ax_k = fig.add_subplot(gs[1, 0])
    ax_k.imshow(ky_mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax_k.set_title(f"Sampled ky, R = {protocol['acceleration']}", fontsize=8)
    ax_k.set_xticks([])
    ax_k.set_yticks([])

    n_coils = int(sensitivities.shape[0])
    inner = gs[1, 1:4].subgridspec(1, n_coils, wspace=0.28)
    for c in range(n_coils):
        ax_c = fig.add_subplot(inner[0, c])
        ax_c.imshow(np.abs(sensitivities[c]), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax_c.set_title(f"Coil {c + 1} |S|", fontsize=8)
        ax_c.set_xticks([])
        ax_c.set_yticks([])

    panels = [
        (image, "Object (Ernst-weighted disk)"),
        (full, f"Fully sampled Roemer\nNRMSE {nrmse['fully_sampled_roemer']:.4f}"),
        (zero_filled, f"Zero-filled Roemer\nNRMSE {nrmse['zero_filled_roemer']:.4f}"),
        (reconstructed, f"CG-SENSE\nNRMSE {nrmse['cg_sense']:.4f}"),
    ]
    for i, (panel, title) in enumerate(panels):
        _show_mag(fig.add_subplot(gs[2, i]), panel, title, 0.0, vmax)

    errors = [
        (full, "fully_sampled_roemer", "Fully sampled error"),
        (zero_filled, "zero_filled_roemer", "Zero-filled error"),
        (reconstructed, "cg_sense", "CG-SENSE error"),
    ]
    # Leave the first cell for a short protocol note so the error row lines up
    # under the reconstructions.
    ax_note = fig.add_subplot(gs[3, 0])
    ax_note.axis("off")
    te_ms = float(result["te_s"]) * 1e3
    tr_ms = float(result["tr_s"]) * 1e3
    note = (
        f"3) Results on the circular disk\n"
        f"{protocol['matrix']}×{protocol['matrix']}, "
        f"{protocol['n_coils']} coils, R = {protocol['acceleration']}\n"
        f"flip {protocol['flip_deg']:.0f}°, "
        f"played TR {tr_ms:.2f} ms\n"
        f"echo {te_ms:.2f} ms, "
        f"k-space SNR {protocol['kspace_snr']:.0f}\n"
        f"CG iterations {cg['iterations']}, "
        f"residual {cg['relative_residual']:.1e}\n"
        f"Error maps use separate scales.\n"
        f"NRMSE is |est| vs |object| inside the disk."
    )
    ax_note.text(0.0, 0.5, note, ha="left", va="center", fontsize=8, family="monospace")

    for i, (panel, key, title) in enumerate(errors):
        ax = fig.add_subplot(gs[3, i + 1])
        err = np.abs(panel) - truth
        limit = float(np.max(np.abs(err)))
        if limit <= 0:
            limit = 1.0
        im = ax.imshow(err, cmap="coolwarm", vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set_title(f"{title}\nNRMSE {nrmse[key]:.4f}, scale ±{limit:.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Educational digital-phantom demo. Circular WM/GM/CSF disk, not a brain.\n"
        "Cartesian CG-SENSE with known synthetic sensitivities (Pruessmann et al., MRM 2001). "
        "Not a reproduction of that paper or of Maier et al., MRM 2021.\n"
        "Not a clinical diagnostic tool. Not in-vivo or scanner validation. Not MRzero.",
        fontsize=10,
    )
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_cgsense_figure(out_path: Path, result: dict) -> None:
    """Write the joint figure. The waveform shows the first four played TRs."""
    out_path = Path(out_path)
    ky = np.asarray(result["ky_indices"])
    protocol = result["protocol"]
    # Edge, DC, an intermediate line, and the opposite edge. Consecutive early
    # lines are almost the same ky, so the blips would look identical.
    picks = [0, len(ky) // 2, len(ky) // 4, len(ky) - 1]
    shown = [int(ky[i]) for i in picks]
    preview = cartesian_spoiled_gre(
        int(protocol["matrix"]),
        float(protocol["fov_m"]),
        shown,
        tr=float(protocol["tr_s"]),
        flip_deg=float(protocol["flip_deg"]),
    )
    waveform = out_path.parent / "_cgsense_waveform.png"
    schematic = out_path.parent / "_cgsense_schematic.png"
    try:
        plot_cartesian_waveform(
            preview,
            waveform,
            (
                f"Cartesian spoiled GRE, ky rows {', '.join(str(k) for k in shown)} "
                f"(pypulseq). The run plays all {ky.size} even rows. Not a scanner run."
            ),
        )
        plot_cgsense_schematic(schematic)
        plot_cgsense_overview(out_path, result, waveform, schematic)
    finally:
        waveform.unlink(missing_ok=True)
        schematic.unlink(missing_ok=True)
