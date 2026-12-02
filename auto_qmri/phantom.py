"""Shared brain-like digital phantom (WM / GM / CSF) for all qMRI models.

Parameter values are labeled **example values** traced to qMRLab defaults where
noted (``qmt_spgr`` starting point for two-pool MT) and standard brain-tissue
ranges used in qMRLab tutorials (WM / GM / CSF).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class TwoPoolParams:
    """Two-pool MT parameters (free + restricted), qMRLab ``qmt_spgr`` naming."""

    F: float  # M0r/M0f = kf/kr
    kr: float  # s^-1, exchange free -> restricted
    R1f: float  # s^-1
    R1r: float  # s^-1
    T2f: float  # s (free-pool T2)


@dataclass(frozen=True)
class Compartment:
    name: str
    seg: int  # qMRLab mtv: 1 GM, 3 WM, 4 CSF
    T1: float  # free-pool T1 [s]
    T2: float  # free-pool T2 [s]
    PD: float  # proton density / M0 scale
    mt: TwoPoolParams


# qMRLab qmt_spgr default starting vector (st): F=0.16, kr=30, R1f=1, R1r=1, T2f=0.03
_QMT_ST = (0.16, 30.0, 1.0, 1.0, 0.03)

def csf_pd_scale(pd_values: np.ndarray) -> float:
    """Proton-density scale that sets this CSF sample's location to 1.

    The scale is the median. Mezer et al. (2013) set CSF water to 1 on
    ventricular CSF after partial-volume voxels are removed. The BrainWeb
    mask here does not do that: a voxel is CSF when its CSF fraction exceeds
    0.01 and it is not already white or gray matter, so a low tail stays in
    the sample and pulls the mean below the pure-CSF mode. The median stays
    on the mode. That is a robustness choice for this mask, not a claim that
    the 2013 paper names the median. The circular disk assigns one proton
    density to every CSF voxel, so the median and the mean match and this
    choice does not move that phantom. ``build_brain_phantom``,
    ``build_digital_brain_phantom``, the PD reference, and ``fit_mtv`` all
    call this function. The fit still finds its own CSF voxels from T1; it
    does not read the design labels.
    """
    vals = np.asarray(pd_values, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size == 0:
        return 1.0
    scale = float(np.median(vals))
    return scale if scale > 0.0 else 1.0


COMPARTMENTS: Dict[str, Compartment] = {
    "WM": Compartment(
        "WM", 3, T1=1.0, T2=0.08, PD=0.85,
        mt=TwoPoolParams(F=_QMT_ST[0], kr=_QMT_ST[1], R1f=_QMT_ST[2],
                         R1r=_QMT_ST[3], T2f=_QMT_ST[4]),
    ),
    "GM": Compartment(
        "GM", 1, T1=1.3, T2=0.10, PD=0.92,
        mt=TwoPoolParams(F=0.10, kr=20.0, R1f=1.0 / 1.3, R1r=1.0, T2f=0.04),
    ),
    "CSF": Compartment(
        "CSF", 4, T1=4.0, T2=2.0, PD=1.00,
        mt=TwoPoolParams(F=0.0, kr=0.0, R1f=0.25, R1r=0.0, T2f=2.0),
    ),
}


@dataclass
class BrainPhantom:
    """2-D multi-compartment phantom with ground-truth maps."""

    ny: int
    nx: int
    mask: np.ndarray
    labels: np.ndarray  # 0=bg, 1=GM, 2=WM, 3=CSF (internal); seg uses qMRLab mtv codes in maps
    T1: np.ndarray
    T2: np.ndarray
    PD: np.ndarray
    F: np.ndarray
    kr: np.ndarray
    R1r: np.ndarray
    MTV: np.ndarray  # proxy ground truth: 1 - PD after CSF=1 calibration (Mezer / mtv concept)

    @property
    def voxel_size_mm(self) -> Tuple[float, float, float]:
        return (1.0, 1.0, 1.0)


def build_brain_phantom(ny: int = 32, nx: int = 32) -> BrainPhantom:
    """Elliptical brain mask with central WM, cortical GM rim, lateral CSF ventricles."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    ry, rx = ny * 0.42, nx * 0.38
    brain = ((yy - cy) ** 2 / ry**2 + (xx - cx) ** 2 / rx**2) <= 1.0

    wm = ((yy - cy) ** 2 / (ry * 0.45) ** 2 + (xx - cx) ** 2 / (rx * 0.45) ** 2) <= 1.0
    csf_l = ((yy - (cy + 2)) ** 2 / 4.0 + (xx - (cx - 7)) ** 2 / 5.0) <= 1.0
    csf_r = ((yy - (cy + 2)) ** 2 / 4.0 + (xx - (cx + 7)) ** 2 / 5.0) <= 1.0
    csf = csf_l | csf_r
    gm = brain & ~wm & ~csf

    labels = np.zeros((ny, nx), dtype=np.int8)
    labels[gm] = 1
    labels[wm] = 2
    labels[csf] = 3
    mask = brain.astype(np.float32)

    def _fill(comp: Compartment) -> Tuple[float, float, float, float, float]:
        return comp.T1, comp.T2, comp.PD, comp.mt.F, comp.mt.kr

    T1 = np.zeros_like(mask)
    T2 = np.zeros_like(mask)
    PD = np.zeros_like(mask)
    F = np.zeros_like(mask)
    kr = np.zeros_like(mask)
    R1r = np.ones_like(mask)

    for lab, key in [(1, "GM"), (2, "WM"), (3, "CSF")]:
        c = COMPARTMENTS[key]
        sel = labels == lab
        T1[sel], T2[sel], PD[sel], F[sel], kr[sel] = _fill(c)
        R1r[sel] = c.mt.R1r

    # Design MTV is 1 - PD after the shared CSF median (csf_pd_scale), not the mean.
    scale = csf_pd_scale(PD[labels == 3])
    PD_cal = PD / scale
    MTV = np.zeros_like(mask)
    MTV[mask > 0] = 1.0 - PD_cal[mask > 0]

    return BrainPhantom(
        ny=ny, nx=nx, mask=mask, labels=labels,
        T1=T1, T2=T2, PD=PD, F=F, kr=kr, R1r=R1r, MTV=MTV,
    )


def compartment_for_label(label_map: np.ndarray, label: int) -> Compartment:
    key = {1: "GM", 2: "WM", 3: "CSF"}[label]
    return COMPARTMENTS[key]