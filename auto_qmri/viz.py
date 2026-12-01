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
) -> None:
    """Each entry: (estimate, reference, title)."""
    n = len(maps)
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.8 * n), squeeze=False)
    for i, (est, ref, title) in enumerate(maps):
        vmin, vmax = _display_limits(ref, mask, title)
        for j, (img, lbl) in enumerate([(ref, "truth"), (est, "fit"), (est - ref, "error")]):
            ax = axes[i, j]
            if j < 2:
                im = ax.imshow(
                    np.where(mask, img, np.nan),
                    cmap="viridis",
                    vmin=vmin if "MTsat" in title or "MTR" in title else 0,
                    vmax=vmax,
                )
            else:
                err = np.where(mask, img, np.nan)
                lim = np.nanmax(np.abs(err))
                lim = max(lim, 1e-12)
                im = ax.imshow(err, cmap="coolwarm", vmin=-lim, vmax=lim)
            ax.set_title(f"{title} {lbl}")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)