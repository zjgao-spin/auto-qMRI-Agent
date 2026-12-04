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


def plot_cgsense_schematic(
    out_path: Path,
    *,
    title: str | None = None,
    texts: list[str] | None = None,
    title_fontsize: int = 10,
) -> None:
    """Four-step schematic. The title states what this recon is not."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if texts is None:
        texts = [
            "pypulseq\nCartesian spoiled GRE\nR = 2 ky lines",
            "Ernst-weighted disk\n× synthetic coils\northonormal DFT",
            "Zero-filled inverse DFT\n+ Roemer combination\n(baseline)",
            "CG-SENSE\nEᴴE x = Eᴴ y\nno Tikhonov, no gridding",
        ]
    if title is None:
        title = (
            "Known-sensitivity Cartesian CG-SENSE on the circular disk. "
            "Not MRzero. Not radial. Not in vivo."
        )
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
    ax.set_title(title, fontsize=title_fontsize)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _show_mag(ax, image: np.ndarray, title: str, vmin: float, vmax: float) -> None:
    ax.imshow(np.abs(image), cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_cgsense_overview(
    out_path: Path,
    result: dict,
    waveform_path: Path,
    schematic_path: Path,
    *,
    object_title: str = "Object (Ernst-weighted disk)",
    suptitle: str | None = None,
    note: str | None = None,
    figsize: tuple[float, float] = (14, 13.0),
    note_fontsize: float = 8,
    suptitle_fontsize: float = 10,
    height_ratios: tuple[float, float, float, float] | None = None,
    width_ratios: tuple[float, float, float, float] | None = None,
    top: float | None = None,
) -> None:
    """One figure: sequence waveform, method, and reconstructions.

    Magnitude panels share the object scale. Error panels do not: each scale
    is that panel's own maximum, and the title carries the NRMSE so a quiet
    CG error map is not mistaken for a zero error.

    The default titles are the circular-disk figure. Pass ``suptitle``,
    ``note``, and ``object_title`` for another phantom.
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

    fig = plt.figure(figsize=figsize)
    ratios = [1.35, 0.85, 1.05, 1.05] if height_ratios is None else list(height_ratios)
    widths = None if width_ratios is None else list(width_ratios)
    gs = fig.add_gridspec(
        4, 4, height_ratios=ratios, width_ratios=widths, hspace=0.45, wspace=0.28
    )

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
        (image, object_title),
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
    if note is None:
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
    ax_note.text(0.0, 0.5, note, ha="left", va="center", fontsize=note_fontsize, family="monospace")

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

    if suptitle is None:
        suptitle = (
            "Educational digital-phantom demo. Circular WM/GM/CSF disk, not a brain.\n"
            "Cartesian CG-SENSE with known synthetic sensitivities (Pruessmann et al., MRM 2001). "
            "Not a reproduction of that paper or of Maier et al., MRM 2021.\n"
            "Not a clinical diagnostic tool. Not in-vivo or scanner validation. Not MRzero."
        )
    if top is not None:
        fig.subplots_adjust(top=top)
    fig.suptitle(suptitle, fontsize=suptitle_fontsize)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _preview_axes(protocol: dict) -> tuple[int, int, float, float]:
    """Readout (nx, fov_x) and phase encode (ny, fov_y). Square if only one FOV is set."""
    if "matrix_nx" in protocol:
        return (
            int(protocol["matrix_ny"]),
            int(protocol["matrix_nx"]),
            float(protocol["fov_y_m"]),
            float(protocol["fov_x_m"]),
        )
    n = int(protocol["matrix"])
    fov = float(protocol["fov_m"])
    return n, n, fov, fov


def write_cgsense_figure(out_path: Path, result: dict, captions: dict | None = None) -> None:
    """Write the joint figure. The waveform shows four played TRs, not four consecutive ones.

    ``captions`` overrides the circular-disk wording. Keys that are omitted
    keep the disk text. The disk demo calls this with ``captions=None``.
    """
    out_path = Path(out_path)
    captions = {} if captions is None else captions
    ky = np.asarray(result["ky_indices"])
    protocol = result["protocol"]
    # Edge, DC, an intermediate line, and the opposite edge. Consecutive early
    # lines are almost the same ky, so the blips would look identical.
    picks = [0, len(ky) // 2, len(ky) // 4, len(ky) - 1]
    shown = [int(ky[i]) for i in picks]
    ny, nx, fov_y, fov_x = _preview_axes(protocol)
    preview = cartesian_spoiled_gre(
        nx,
        fov_x,
        shown,
        tr=float(protocol["tr_s"]),
        flip_deg=float(protocol["flip_deg"]),
        ny=ny,
        fov_y=fov_y,
    )
    waveform = out_path.parent / "_cgsense_waveform.png"
    schematic = out_path.parent / "_cgsense_schematic.png"
    waveform_title = captions.get("waveform_title")
    if waveform_title is None:
        waveform_title = (
            f"Cartesian spoiled GRE, ky rows {', '.join(str(k) for k in shown)} "
            f"(pypulseq). The run plays all {ky.size} even rows. Not a scanner run."
        )
    try:
        plot_cartesian_waveform(preview, waveform, waveform_title)
        plot_cgsense_schematic(
            schematic,
            title=captions.get("schematic_title"),
            texts=captions.get("schematic_texts"),
            title_fontsize=int(captions.get("schematic_title_fontsize", 10)),
        )
        plot_cgsense_overview(
            out_path,
            result,
            waveform,
            schematic,
            object_title=captions.get("object_title", "Object (Ernst-weighted disk)"),
            suptitle=captions.get("suptitle"),
            note=captions.get("note"),
            figsize=tuple(captions.get("figsize", (14, 13.0))),
            note_fontsize=float(captions.get("note_fontsize", 8)),
            suptitle_fontsize=float(captions.get("suptitle_fontsize", 10)),
            height_ratios=captions.get("height_ratios"),
            width_ratios=captions.get("width_ratios"),
            top=captions.get("top"),
        )
    finally:
        waveform.unlink(missing_ok=True)
        schematic.unlink(missing_ok=True)


def write_tikhonov_comparison_figure(out_path: Path, document: dict) -> None:
    """λ sweep and the two iteration curves for the BrainWeb comparison.

    The sweep axis is the absolute magnitude NRMSE. On this R = 2 grid the
    values sit near 0.022, so the bowl is a few 1e-5, not a new contrast.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sweep = document["lambda_sweep"]
    unreg = document["unregularized"]
    tik = document["tikhonov"]
    lams = [float(row["tikhonov"]) for row in sweep]
    sweep_nrmse = [float(row["nrmse_magnitude_inside_brain"]) for row in sweep]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))

    ax = axes[0]
    ax.plot(lams, sweep_nrmse, "o-", color="#4C72B0", label="grid")
    ax.axhline(
        float(unreg["nrmse_magnitude_inside_brain"]),
        color="#333333",
        ls="--",
        label=f"unregularized {unreg['nrmse_magnitude_inside_brain']:.6f}",
    )
    ax.axvline(float(document["lambda"]), color="#C44E52", ls=":", label=f"chosen λ = {document['lambda']:.1e}")
    ax.set_xlabel("λ")
    ax.set_ylabel("recon magnitude NRMSE")
    ax.set_title("Oracle grid on the phantom object")
    ax.legend(fontsize=7, loc="best")
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")

    ax = axes[1]
    for row, color, name in (
        (unreg, "#333333", "unregularized"),
        (tik, "#C44E52", f"Tikhonov λ = {tik['tikhonov']:.1e}"),
    ):
        residual = row["relative_residual_history"]
        ax.semilogy(
            range(len(residual)),
            residual,
            color=color,
            label=f"{name}, {row['iterations']} iterations",
        )
    ax.axhline(1e-8, color="#888888", ls="--", lw=0.8, label="tolerance 1e-8")
    ax.set_xlabel("iteration (0 is the zero image)")
    ax.set_ylabel("relative normal-equation residual")
    ax.set_title("Same stopping rule, both paths")
    ax.legend(fontsize=7, loc="best")

    fig.suptitle(
        "BrainWeb 216×180 Cartesian CG-SENSE, R = 2, known synthetic coils.\n"
        "Identity Tikhonov versus the unregularized path. Recon NRMSE is not official qMRI nmae.\n"
        "Not radial. Not estimated sensitivities. Not a reproduction of Maier et al., MRM 2021.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_radial_brainweb_figure(out_path: Path, result: dict, document: dict) -> None:
    """Waveform, spokes, gridding, CG, and the Cartesian NRMSE records.

    Magnitude panels share the object scale. Error panels use their own
    scale. Bar labels print four decimal places. The JSON is not rounded.
    Cartesian bars are the existing records, not a new Cartesian run.
    """
    from auto_qmri.sequences.pypulseq_protocols import radial_spoiled_gre

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document_traj = document["trajectory"]
    protocol = document["protocol"]
    preview = [int(i) for i in document_traj["preview_spoke_indices"]]
    angles = np.asarray(result["trajectory"]["theta_rad"], dtype=np.float64)
    shown = [float(angles[i]) for i in preview]
    preview_seq = radial_spoiled_gre(
        shown,
        int(document_traj["n_read"]),
        float(document_traj["kmax_per_m"]),
        tr=float(protocol["requested_tr_s"]),
        flip_deg=float(protocol["flip_deg"]),
    )
    degrees = ", ".join(f"{np.degrees(a):.1f}°" for a in shown)
    waveform_title = (
        f"Radial spoiled GRE, spokes {', '.join(str(i) for i in preview)} "
        f"at {degrees} (pypulseq). The run plays all {document_traj['n_spokes']} spokes. "
        "Not a scanner run."
    )
    waveform = out_path.parent / "_radial_waveform.png"
    try:
        plot_cartesian_waveform(preview_seq, waveform, waveform_title)
        _compose_radial_figure(out_path, result, document, waveform)
    finally:
        waveform.unlink(missing_ok=True)


def _compose_radial_figure(out_path: Path, result: dict, document: dict, waveform_path: Path) -> None:
    from matplotlib.image import imread

    image = np.asarray(result["image"])
    gridded = np.asarray(result["gridding"])
    reconstructed = np.asarray(result["cg_sense"])
    truth = np.abs(image)
    vmax = float(np.percentile(truth, 99.5))
    if vmax <= 0:
        vmax = 1.0
    traj = result["trajectory"]
    kx = np.asarray(traj["kx_per_m"])
    ky = np.asarray(traj["ky_per_m"])
    nrmse = document["nrmse_magnitude_inside_brain"]
    cartesian = document["cartesian_records"]
    cg = document["cg"]
    processing = document["processing"]
    recon = processing["recon_shape"]
    stored = processing["stored_shape_anterior_up"]

    fig = plt.figure(figsize=(13.4, 12.2))
    gs = fig.add_gridspec(3, 4, height_ratios=(1.15, 1.05, 1.15), hspace=0.38, wspace=0.32)

    ax_w = fig.add_subplot(gs[0, 0:2])
    ax_w.imshow(imread(waveform_path))
    ax_w.axis("off")
    ax_w.set_title("1) Sequence waveform (four of the played spokes)", fontsize=10)

    ax_t = fig.add_subplot(gs[0, 2:4])
    for spoke in range(kx.shape[0]):
        ax_t.plot(kx[spoke], ky[spoke], color="#4C72B0", lw=0.4, alpha=0.45)
    kmax = float(traj["kmax_per_m"])
    fov_x = float(document["protocol"]["fov_x_m"])
    fov_y = float(document["protocol"]["fov_y_m"])
    nx = int(document["protocol"]["matrix_nx"])
    ny = int(document["protocol"]["matrix_ny"])
    # Outermost Cartesian FFT bins, in cycles/m. The positive axis stops one bin early.
    x_bins = (-(nx / 2.0) / fov_x, (nx / 2.0 - 1.0) / fov_x)
    y_bins = (-(ny / 2.0) / fov_y, (ny / 2.0 - 1.0) / fov_y)
    ax_t.plot(
        [x_bins[0], x_bins[1], x_bins[1], x_bins[0], x_bins[0]],
        [y_bins[0], y_bins[0], y_bins[1], y_bins[1], y_bins[0]],
        color="#333333",
        ls="--",
        lw=1.0,
        label="outermost Cartesian bins",
    )
    ax_t.set_aspect("equal")
    ax_t.set_xlabel("kx (cycles/m)")
    ax_t.set_ylabel("ky (cycles/m)")
    ax_t.set_title(
        f"Ideal spokes, kmax {kmax:.0f} cycles/m. The NUFFT uses these coordinates.",
        fontsize=9,
    )
    ax_t.legend(fontsize=7, loc="upper right")

    panels = [
        (image, "Object (Ernst-weighted BrainWeb)"),
        (gridded, f"Gridding + ramp DCF\nNRMSE {nrmse['radial_gridding']:.4f}"),
        (reconstructed, f"Radial CG, iteration {cg['recorded_iteration']}\nNRMSE {nrmse['radial_cg_sense']:.4f}"),
    ]
    for i, (panel, title) in enumerate(panels):
        _show_mag(fig.add_subplot(gs[1, i]), panel, title, 0.0, vmax)
    ax_note = fig.add_subplot(gs[1, 3])
    ax_note.axis("off")
    note = (
        f"2) {recon[0]}×{recon[1]} from stored {stored[0]}×{stored[1]}\n"
        f"subject 04, axial z={processing['slice_idx']}\n"
        f"{document['trajectory']['n_spokes']} spokes × {document['trajectory']['n_read']}\n"
        f"= {document['trajectory']['samples_per_coil']} samples/coil\n"
        "same count as Cartesian R = 2\n"
        "known synthetic coils\n"
        f"CG cap {cg['recorded_cap']}, tol {cg['tol']:.0e}\n"
        f"hit tolerance: {cg['hit_tolerance']}\n"
        f"residual {cg['relative_residual']:.2e}\n"
        f"NRMSE min at iter {cg['nrmse_argmin_iteration']}\n"
        "(that min uses the phantom;\n"
        "it is not the recorded image)\n"
        "DCF only on the gridding panel.\n"
        "No Tikhonov term.\n"
        "Not in-vivo. Not a patient.\n"
        "NRMSE is not official qMRI nmae.\n"
        "Figure NRMSE is 4 decimal places."
    )
    ax_note.text(0.0, 0.5, note, ha="left", va="center", fontsize=7.2, family="monospace")

    errors = [
        (gridded, "radial_gridding", "Gridding error"),
        (reconstructed, "radial_cg_sense", "Radial CG error"),
    ]
    for i, (panel, key, title) in enumerate(errors):
        ax = fig.add_subplot(gs[2, i])
        err = np.abs(panel) - truth
        limit = float(np.max(np.abs(err)))
        if limit <= 0:
            limit = 1.0
        im = ax.imshow(err, cmap="coolwarm", vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set_title(f"{title}\nNRMSE {nrmse[key]:.4f}, scale ±{limit:.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax_b = fig.add_subplot(gs[2, 2:4])
    labels = [
        "Cartesian\nfull Roemer",
        "Cartesian\nCG",
        "Cartesian\nTikhonov",
        "Radial\ngridding",
        "Radial\nCG",
    ]
    values = [
        float(cartesian["fully_sampled_roemer"]),
        float(cartesian["unregularized_cg_sense"]),
        float(cartesian["identity_tikhonov"]),
        float(nrmse["radial_gridding"]),
        float(nrmse["radial_cg_sense"]),
    ]
    colors = ["#4C72B0", "#4C72B0", "#4C72B0", "#C44E52", "#C44E52"]
    positions = np.arange(len(values))
    ax_b.bar(positions, values, color=colors)
    ax_b.set_xticks(positions, labels, fontsize=7)
    ax_b.set_ylabel("magnitude NRMSE in the brain")
    ax_b.set_title("Cartesian bars are the existing records", fontsize=9)
    for pos, value in zip(positions, values):
        ax_b.text(pos, value, f"{value:.4f}", ha="center", va="bottom", fontsize=7)
    ymax = max(values)
    ax_b.set_ylim(0.0, ymax * 1.25)

    fig.suptitle(
        "Educational digital-phantom demo. BrainWeb subject 04, mid-axial z=182, 216×180 grid.\n"
        "Golden-angle radial NUFFT versus the existing Cartesian records. "
        "Known synthetic coils. Winner-take-all Ernst object.\n"
        "Not a clinical diagnostic tool. Not in-vivo or scanner validation. "
        "Not a reproduction of Pruessmann et al., MRM 2001, or of Maier et al., MRM 2021.\n"
        "Recon NRMSE is not official qMRI nmae. Figure numbers are four decimal places.",
        fontsize=8.5,
    )
    fig.subplots_adjust(top=0.86)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
