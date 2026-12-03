"""qMRLab ``qmt_spgr`` fitting — SledPikeRP (primary) and Yarnykh-style option."""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Literal, Optional

import numpy as np
from scipy.optimize import least_squares

from auto_qmri.qmrlab.spgr_sledpike import default_qmt_protocol, spgr_srp_curve

T2F_DEFAULT = 0.03
T2R_DEFAULT = 1.3e-5

LB = np.array([0.0001, 0.0001])
UB = np.array([0.5, 45.0])
# qMRLab qmt_spgr starting vector (F, kr). Inside the bounds.
ST = np.array([0.16, 30.0])
# Restricted-pool R1 is not identifiable from this protocol, so it is not fitted.
# 1 /s is the fixed value used for parenchyma in this phantom (and the qMRLab
# starting R1r). Setting R1r equal to the free-pool R1 instead left a positive
# kr bias wherever R1f is below 1 /s (BrainWeb WM 0.9 /s, GM 0.6 /s).
R1R_FIXED = 1.0

# Set in worker processes. Angles are identical for every voxel.
_FIT_CTX: dict = {}


def _fit_voxel(
    data: np.ndarray,
    r1f: float,
    angles: np.ndarray,
    offsets: np.ndarray,
    model: Literal["SledPikeRP", "Yarnykh"] = "SledPikeRP",
) -> tuple[float, float]:
    if r1f <= 0 or not np.all(np.isfinite(data)) or np.any(data <= 0):
        return np.nan, np.nan
    r1f = float(np.clip(r1f, 0.05, 5.0))
    data = np.asarray(data, dtype=np.float64)

    def residual(x: np.ndarray) -> np.ndarray:
        pred = spgr_srp_curve(
            x[0], x[1], r1f, R1R_FIXED, T2F_DEFAULT, T2R_DEFAULT, angles, offsets
        )
        if model == "Yarnykh":
            pred = pred ** 0.95
        # Scale is a nuisance (PD × coil). Dividing by max(data) forces the brightest
        # offset to 1, which the normalized Sled–Pike curve does not reach, and pulls F/kr
        # onto the bounds.
        denom = float(np.dot(pred, pred))
        scale = float(np.dot(pred, data)) / max(denom, 1e-18)
        if not np.isfinite(scale) or scale <= 0:
            scale = 1e-6
        return scale * pred - data

    # One start is enough once the protocol separates F from kr: extra starts
    # (including one that used to sit outside the kr bound and was skipped)
    # land on the same minimum. A flat two-power cost did not.
    try:
        res = least_squares(residual, ST, bounds=(LB, UB), ftol=1e-5, xtol=1e-5, max_nfev=60)
    except Exception:
        return np.nan, np.nan
    return float(res.x[0]), float(res.x[1])


def _fit_worker_init(angles: np.ndarray, offsets: np.ndarray, model: str) -> None:
    _FIT_CTX["angles"] = angles
    _FIT_CTX["offsets"] = offsets
    _FIT_CTX["model"] = model


def _fit_worker_batch(batch: list[tuple[np.ndarray, float]]) -> list[tuple[float, float]]:
    angles = _FIT_CTX["angles"]
    offsets = _FIT_CTX["offsets"]
    model = _FIT_CTX["model"]
    return [_fit_voxel(data, r1f, angles, offsets, model=model) for data, r1f in batch]


def compartment_r1_map(t1_fit: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """One R1f per tissue label (median T1 fit) to stabilize qMT on synthetic data."""
    r1 = np.zeros_like(t1_fit, dtype=np.float32)
    for lab in (1, 2, 3):
        sel = (labels == lab) & (mask > 0)
        if not np.any(sel):
            continue
        med_t1 = float(np.nanmedian(t1_fit[sel]))
        if not np.isfinite(med_t1) or med_t1 <= 0:
            continue
        r1[sel] = 1.0 / med_t1
    return r1


def _anchors(
    mask: np.ndarray,
    labels: Optional[np.ndarray],
    step: int,
) -> list[tuple[int, int, int, int, int, int, Optional[int]]]:
    """Voxels to fit, and the rectangle (and optional tissue label) each one paints.

    ``step=1`` fits every masked voxel. ``step>1`` with labels fits one voxel per
    tissue inside each block, chosen nearest the block center, and paints only
    that tissue. A block whose corner is background or a different tissue no
    longer leaves the other tissue at 0.
    """
    ny, nx = mask.shape
    out: list[tuple[int, int, int, int, int, int, Optional[int]]] = []
    if step <= 1:
        ys, xs = np.nonzero(mask > 0)
        for y, x in zip(ys.tolist(), xs.tolist()):
            y, x = int(y), int(x)
            out.append((y, x, y, y + 1, x, x + 1, None))
        return out
    for y0 in range(0, ny, step):
        for x0 in range(0, nx, step):
            y1, x1 = y0, x0
            y2, x2 = min(ny, y0 + step), min(nx, x0 + step)
            block_mask = mask[y1:y2, x1:x2] > 0
            if not np.any(block_mask):
                continue
            if labels is None:
                if mask[y0, x0] <= 0:
                    continue
                out.append((y0, x0, y1, y2, x1, x2, None))
                continue
            block_labels = labels[y1:y2, x1:x2]
            cy = (y1 + y2 - 1) / 2.0
            cx = (x1 + x2 - 1) / 2.0
            for lab in np.unique(block_labels[block_mask]).tolist():
                sel = (block_labels == lab) & block_mask
                yy, xx = np.nonzero(sel)
                dist2 = (yy + y1 - cy) ** 2 + (xx + x1 - cx) ** 2
                k = int(np.argmin(dist2))
                out.append((int(yy[k] + y1), int(xx[k] + x1), y1, y2, x1, x2, int(lab)))
    return out


def _fit_many(
    mtdata: np.ndarray,
    r1_map: np.ndarray,
    anchors: list[tuple[int, int, int, int, int, int, Optional[int]]],
    angles: np.ndarray,
    offsets: np.ndarray,
    model: str,
) -> list[tuple[float, float]]:
    tasks = []
    for y, x, *_rest in anchors:
        r1f = float(r1_map[y, x]) if r1_map[y, x] > 0 else np.nan
        tasks.append((np.asarray(mtdata[y, x], dtype=np.float64), r1f))
    n = len(tasks)
    workers = min(4, os.cpu_count() or 1)
    # Process startup dominates on the small phantoms used in tests.
    if n < 1500 or workers < 2:
        return [_fit_voxel(data, r1f, angles, offsets, model=model) for data, r1f in tasks]
    chunk = max(1, n // (workers * 8))
    batches = [tasks[i : i + chunk] for i in range(0, n, chunk)]
    fitted: list[tuple[float, float]] = []
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_fit_worker_init,
        initargs=(angles, offsets, model),
    ) as pool:
        for batch_out in pool.map(_fit_worker_batch, batches):
            fitted.extend(batch_out)
    return fitted


def fit_qmt_spgr_map(
    mtdata: np.ndarray,
    t1_map: np.ndarray,
    mask: np.ndarray,
    model: Literal["SledPikeRP", "Yarnykh"] = "SledPikeRP",
    step: int = 1,
    labels: Optional[np.ndarray] = None,
    csf_label: int = 3,
    r1f_map: Optional[np.ndarray] = None,
    clamp_csf: bool = False,
) -> dict[str, np.ndarray]:
    """``mtdata`` shape (ny, nx, nvol); fits F and kr.

    Default R1f is ``1/t1_map`` (VFA). CSF is fitted, not overwritten.
    ``clamp_csf=True`` is only for the labeled ablation helper below.
    ``R1r`` is fixed at ``R1R_FIXED`` (1 /s). It is not estimated and it is not
    set equal to R1f.
    """
    angles, offsets = default_qmt_protocol()
    ny, nx, _ = mtdata.shape
    f_map = np.zeros((ny, nx), dtype=np.float32)
    kr_map = np.zeros((ny, nx), dtype=np.float32)

    if r1f_map is not None:
        r1_map = np.asarray(r1f_map, dtype=np.float32)
    else:
        r1_map = 1.0 / np.maximum(t1_map.astype(np.float32), 1e-6)

    anchors = _anchors(mask, labels, step)
    to_fit = []
    forced_idx = []
    for i, (y, x, *_rest) in enumerate(anchors):
        forced = bool(clamp_csf and labels is not None and int(labels[y, x]) == int(csf_label))
        if forced:
            forced_idx.append(i)
        else:
            to_fit.append(i)
    fitted = [(np.nan, np.nan)] * len(anchors)
    for i in forced_idx:
        fitted[i] = (0.0, 0.0)
    if to_fit:
        subset = [anchors[i] for i in to_fit]
        values = _fit_many(mtdata, r1_map, subset, angles, offsets, model)
        for i, value in zip(to_fit, values):
            fitted[i] = value

    for (y, x, y1, y2, x1, x2, lab), (f, kr) in zip(anchors, fitted):
        if lab is None:
            f_map[y1:y2, x1:x2] = f
            kr_map[y1:y2, x1:x2] = kr
        else:
            region = labels[y1:y2, x1:x2] == lab
            block_f = f_map[y1:y2, x1:x2]
            block_k = kr_map[y1:y2, x1:x2]
            block_f[region] = f
            block_k[region] = kr
            f_map[y1:y2, x1:x2] = block_f
            kr_map[y1:y2, x1:x2] = block_k

    return {"F": f_map, "kr": kr_map, "model": np.array(model)}


def fit_qmt_spgr_map_ablation_design_r1_csf_clamp(
    mtdata: np.ndarray,
    t1_map: np.ndarray,
    mask: np.ndarray,
    design_r1f: np.ndarray,
    labels: np.ndarray,
    csf_label: int = 3,
    step: int = 1,
) -> dict[str, np.ndarray]:
    """ABLATION — not used for hero maps or recovery tests.

    Feeds design ``1/phantom.T1`` and forces F=kr=0 on ``csf_label``. Reported qMT
    maps use VFA R1f and leave CSF to the fit.
    """
    return fit_qmt_spgr_map(
        mtdata,
        t1_map,
        mask,
        model="SledPikeRP",
        step=step,
        labels=labels,
        csf_label=csf_label,
        r1f_map=design_r1f,
        clamp_csf=True,
    )