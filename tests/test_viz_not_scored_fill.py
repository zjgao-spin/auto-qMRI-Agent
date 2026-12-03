"""Display-only tests for mixed-voxel gray not-scored fill in map comparisons."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.image import imread

from auto_qmri.viz import NOT_SCORED_GRAY_UINT8, save_map_comparison


def _gray_pixel_hits(img: np.ndarray, tol: int = 12) -> int:
    rgb = (img[..., :3] * 255.0).astype(np.int16)
    target = np.array(NOT_SCORED_GRAY_UINT8, dtype=np.int16)
    return int(np.sum(np.all(np.abs(rgb - target) <= tol, axis=-1)))


def test_mixed_voxels_paint_gray_not_scored_pixels(tmp_path: Path) -> None:
    shape = (24, 24)
    mask = np.zeros(shape, dtype=np.float32)
    mask[2:22, 2:22] = 1.0
    sc = np.zeros(shape, dtype=bool)
    sc[2:12, 2:22] = True

    ref = np.linspace(0.2, 1.0, np.count_nonzero(mask)).astype(np.float32)
    full = np.zeros(shape, dtype=np.float32)
    full[mask > 0] = ref
    est = full * 1.02

    with_compare = tmp_path / "with_sc.png"
    save_map_comparison(with_compare, [(est, full, "T1 [s]")], mask, compare_masks=[sc])
    without = tmp_path / "full_brain.png"
    save_map_comparison(without, [(est, full, "T1 [s]")], mask, compare_masks=[mask > 0])

    gray_with = _gray_pixel_hits(imread(with_compare))
    gray_without = _gray_pixel_hits(imread(without))
    assert gray_with > 200
    assert gray_without < gray_with // 4