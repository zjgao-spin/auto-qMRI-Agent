"""BrainWeb-derived digital brain phantom (2-D slice, portable loader).

Loads a compact ``.npz`` slice (no 3-D NIfTI committed). Full volumes can be
regenerated locally with MRzeroCore ``TissueDict.load`` and
``data/brainweb/brainweb-subj04-3T.json`` (see ``scripts/export_brain_slice.py``).

Tissue two-pool assignments follow the user's Generate_digital_brain project
(literature values; Sled & Pike 2001, Stanisz 2005 — documented in source).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from auto_qmri.phantom import BrainPhantom, TwoPoolParams, csf_pd_scale

# Literature-style 3T two-pool parameters (Henkelman / Sled–Pike lineage; not GPL)
_WM = dict(R1f=0.9, T2f=1 / 14.0, F=0.15, kr=25.0, R1r=1.0, T2b=10e-6)
_GM = dict(R1f=0.6, T2f=1 / 10.0, F=0.07, kr=16.0, R1r=1.0, T2b=10e-6)
_CSF = dict(R1f=0.25, T2f=1 / 3.0, F=0.0, kr=0.0, R1r=0.0, T2b=1.0)


def default_brainweb_npz() -> Path:
    env = os.environ.get("AUTO_QMRI_BRAIN_NPZ")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[1]
    return repo / "data" / "brainweb" / "brainweb_subj04_slice182_sub2.npz"


@dataclass(frozen=True)
class BrainWebSliceMeta:
    slice_idx: int
    subsample: int
    source: str
    original_size: tuple[float, ...]
    plane: str = "axial"
    axis: str = "z"


_NPZ_META_KEYS = (
    "slice_idx", "subsample", "source", "original_size", "plane", "axis", "display",
)


def _anterior_up(native_xy: np.ndarray) -> np.ndarray:
    """(X right, Y anterior) RAS slice → rows anterior-up, columns left–right.

    ``imshow`` puts row 0 at the top. Flipping Y after the transpose puts anterior
    (high Y in the MRzero BrainWeb affine) at the top of the figure.
    """
    return np.flipud(np.ascontiguousarray(np.swapaxes(native_xy, 0, 1)))


def load_brainweb_slice(npz_path: Path | None = None) -> tuple[dict[str, np.ndarray], BrainWebSliceMeta]:
    path = Path(npz_path) if npz_path else default_brainweb_npz()
    if not path.is_file():
        raise FileNotFoundError(
            f"BrainWeb slice not found: {path}. Set AUTO_QMRI_BRAIN_NPZ or place "
            "brainweb_subj04_slice182_sub2.npz under data/brainweb/."
        )
    z = np.load(path, allow_pickle=False)
    plane = str(z["plane"]) if "plane" in z.files else "axial"
    axis = str(z["axis"]) if "axis" in z.files else "z"
    meta = BrainWebSliceMeta(
        slice_idx=int(z["slice_idx"]),
        subsample=int(z["subsample"]),
        source=str(z["source"]),
        original_size=tuple(float(x) for x in np.atleast_1d(z["original_size"])),
        plane=plane,
        axis=axis,
    )
    arrays = {k: z[k] for k in z.files if k not in _NPZ_META_KEYS}
    # Stored PD channels are native (X right, Y anterior) = vol[:, :, z][::sub, ::sub].
    display = str(z["display"]) if "display" in z.files else "native_xy"
    if display == "native_xy":
        arrays = {k: _anterior_up(v) if getattr(v, "ndim", 0) == 2 else v for k, v in arrays.items()}
    return arrays, meta


def build_digital_brain_phantom(npz_path: Path | None = None) -> BrainPhantom:
    """Build ``BrainPhantom`` maps from BrainWeb WM/GM/CSF PD channels."""
    arrays, meta = load_brainweb_slice(npz_path)
    pd_wm = arrays["pd_wm"].astype(np.float32)
    pd_gm = arrays["pd_gm"].astype(np.float32)
    pd_csf = arrays["pd_csf"].astype(np.float32)
    ny, nx = pd_wm.shape

    thr = 0.01
    wm = pd_wm > thr
    gm = (pd_gm > thr) & ~wm
    csf = (pd_csf > thr) & ~wm & ~gm
    brain = wm | gm | csf

    labels = np.zeros((ny, nx), dtype=np.int8)
    labels[gm] = 1
    labels[wm] = 2
    labels[csf] = 3
    mask = brain.astype(np.float32)

    PD = (pd_wm * 0.85 + pd_gm * 0.80 + pd_csf * 1.0).clip(min=0.0)

    T1 = np.zeros_like(PD)
    T2 = np.zeros_like(PD)
    F = np.zeros_like(PD)
    kr = np.zeros_like(PD)
    R1r = np.zeros_like(PD)

    def _paint(sel: np.ndarray, p: dict) -> None:
        T1[sel] = 1.0 / p["R1f"]
        T2[sel] = p["T2f"]
        F[sel] = p["F"]
        kr[sel] = p["kr"]
        R1r[sel] = p["R1r"]

    _paint(wm, _WM)
    _paint(gm, _GM)
    _paint(csf, _CSF)

    # Same CSF median as fit_mtv (csf_pd_scale). The mean of this mask is lower
    # because partial-volume edges stay in the sample.
    scale = csf_pd_scale(PD[csf]) if np.any(csf) else 1.0
    PD_cal = PD / max(scale, 1e-6)
    MTV = np.zeros_like(PD)
    MTV[brain] = 1.0 - PD_cal[brain]

    ph = BrainPhantom(
        ny=ny, nx=nx, mask=mask, labels=labels,
        T1=T1, T2=T2, PD=PD, F=F, kr=kr, R1r=R1r, MTV=MTV,
    )
    ph.brainweb_meta = meta  # type: ignore[attr-defined]
    return ph


def two_pool_at_voxel(phantom: BrainPhantom, y: int, x: int) -> TwoPoolParams:
    return TwoPoolParams(
        F=float(phantom.F[y, x]),
        kr=float(phantom.kr[y, x]),
        R1f=1.0 / max(float(phantom.T1[y, x]), 1e-6),
        R1r=float(phantom.R1r[y, x]) if phantom.R1r[y, x] > 0 else 1.0 / max(float(phantom.T1[y, x]), 1e-6),
        T2f=0.03,
    )