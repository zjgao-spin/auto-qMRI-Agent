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


# Second factor in ``build_digital_brain_phantom``'s proton-density sum.
# The npz channel is already membership times the MRzero 3T density
# (WM 0.7, GM 0.8, CSF 1; see ``scripts/export_brain_slice.py``).
_PD_SCALE = {"WM": 0.85, "GM": 0.80, "CSF": 1.0}
_RELAX = {"WM": _WM, "GM": _GM, "CSF": _CSF}
# Same cutoff ``build_digital_brain_phantom`` uses before it assigns a label.
FRACTION_THRESHOLD = 0.01


def partial_volume_compartments(
    pd_wm: np.ndarray,
    pd_gm: np.ndarray,
    pd_csf: np.ndarray,
    *,
    threshold: float = FRACTION_THRESHOLD,
) -> list[dict]:
    """One proton-density map per tissue, for a partial-volume isochromat list.

    A channel at or below ``threshold`` is left at 0 and is not an isochromat.
    Where the channel is above the cutoff, proton density is that stored
    channel times the same scale ``build_digital_brain_phantom`` uses
    (WM 0.85, GM 0.80, CSF 1). T1 and T2 are that class's single literature
    constants. They are not a within-class map.

    The qMRI hero still paints one T1 and one T2 onto the winning label for
    display and for locked recon paths. This function does not write those maps.
    The official BrainWeb quantitative synthesis attaches these compartments on
    the phantom and sums their signals separately from that paint.
    """
    channels = {"WM": pd_wm, "GM": pd_gm, "CSF": pd_csf}
    out = []
    for name, channel in channels.items():
        stored = np.asarray(channel, dtype=np.float32)
        params = _RELAX[name]
        weight = np.float32(_PD_SCALE[name])
        pd = np.where(stored > np.float32(threshold), stored * weight, np.float32(0.0))
        out.append(
            {
                "name": name,
                "pd": np.ascontiguousarray(pd, dtype=np.float32),
                "t1": np.float32(1.0 / params["R1f"]),
                "t2": np.float32(params["T2f"]),
                "pd_scale": float(_PD_SCALE[name]),
                "threshold": float(threshold),
                "relax": params,
            }
        )
    return out


def partial_volume_summary(compartments: list[dict]) -> dict:
    """Counts and the sentence that says what is still a single relaxation."""
    masks = [(item["name"], np.asarray(item["pd"]) > 0) for item in compartments]
    count = np.zeros(masks[0][1].shape, dtype=np.int16)
    for _name, mask in masks:
        count += mask.astype(np.int16)
    by_count = {
        str(n): int(np.count_nonzero(count == n)) for n in range(int(count.max()) + 1)
    }
    pure = {}
    for name, mask in masks:
        others = count[mask] == 1
        values = next(item["pd"] for item in compartments if item["name"] == name)[mask]
        pure_values = values[others] if np.any(mask) else values
        pure[name] = {
            "n_voxels": int(np.count_nonzero(mask)),
            "n_single_compartment": int(np.count_nonzero(others)) if np.any(mask) else 0,
            "single_compartment_pd_cv": (
                float(np.std(pure_values) / np.mean(pure_values)) if pure_values.size else float("nan")
            ),
        }
    return {
        "model": (
            "One point isochromat per BrainWeb WM, GM, or CSF channel above 0.01. "
            "MRzero-Core TissueDict.build concatenates those isochromats, so a voxel "
            "with more than one channel is the sum of non-exchanging compartments. "
            "This is not TissueDict.combine, which averages T1 and T2 and which "
            "MRzero describes as no partial volume. "
            "It is the same sum the BrainWeb MRI simulator uses when it weights each "
            "tissue signal by the fuzzy fraction (Kwan, Evans, and Pike, IEEE TMI 1999). "
            "This demo is not a reproduction of that simulator."
        ),
        "threshold": float(compartments[0]["threshold"]),
        "pd_scale": {item["name"]: item["pd_scale"] for item in compartments},
        "t1_s": {item["name"]: float(item["t1"]) for item in compartments},
        "t2_s": {item["name"]: float(item["t2"]) for item in compartments},
        "n_isochromats": {name: int(np.count_nonzero(mask)) for name, mask in masks},
        "n_isochromats_total": int(sum(np.count_nonzero(mask) for _name, mask in masks)),
        "n_voxels_by_compartment_count": by_count,
        "per_tissue": pure,
        "single_compartment": (
            "A voxel with only one channel above 0.01 keeps that class's one T1 and one T2. "
            "BrainWeb subject 04 does not store a within-class T1 or T2 map, and none was added. "
            "The remaining proton-density spread inside those voxels is the stored fuzzy channel."
        ),
        "omitted": [
            "fat",
            "muscle",
            "skin",
            "skull",
            "vessels",
            "glial matter",
            "connective tissue",
        ],
        "omitted_reason": (
            "The committed npz stores WM, GM, and CSF only. "
            "MRzero's 3T BrainWeb json also lists fat and vessels. "
            "Fat is not simulated: its short T1 would set the 0-to-max display window, "
            "and that json shifts fat by -440 Hz, which this on-grid IFFT does not model. "
            "Vessels are not a channel in the npz. "
            "Skull, muscle, skin, glial matter, and connective tissue are not simulated. "
            "No synthetic B0 or B1 map was added."
        ),
    }


def compartment_voxel_count(compartments: list[dict]) -> np.ndarray:
    """Number of tissue channels above the compartment cutoff at each voxel."""
    count = np.zeros(compartments[0]["pd"].shape, dtype=np.int16)
    for item in compartments:
        count += (np.asarray(item["pd"]) > 0).astype(np.int16)
    return count


def single_compartment_mask(compartments: list[dict]) -> np.ndarray:
    return compartment_voxel_count(compartments) == 1


def mixed_compartment_mask(compartments: list[dict]) -> np.ndarray:
    return compartment_voxel_count(compartments) >= 2


def literature_maps_on_single_compartment(compartments: list[dict]) -> dict[str, np.ndarray]:
    """Literature T1/T2/F/kr/R1r on single-channel voxels; NaN elsewhere (recovery reference)."""
    shape = compartments[0]["pd"].shape
    single = single_compartment_mask(compartments)
    nan = np.full(shape, np.nan, dtype=np.float32)
    t1, t2, f_map, kr_map, r1r_map = nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy()
    for item in compartments:
        name = item["name"]
        p = _RELAX[name]
        active = (np.asarray(item["pd"]) > 0) & single
        t1[active] = float(item["t1"])
        t2[active] = float(item["t2"])
        f_map[active] = p["F"]
        kr_map[active] = p["kr"]
        r1r_map[active] = p["R1r"]
    return {"T1": t1, "T2": t2, "F": f_map, "kr": kr_map, "R1r": r1r_map}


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
    ph.brainweb_compartments = partial_volume_compartments(pd_wm, pd_gm, pd_csf)  # type: ignore[attr-defined]
    return ph


def two_pool_at_voxel(phantom: BrainPhantom, y: int, x: int) -> TwoPoolParams:
    return TwoPoolParams(
        F=float(phantom.F[y, x]),
        kr=float(phantom.kr[y, x]),
        R1f=1.0 / max(float(phantom.T1[y, x]), 1e-6),
        R1r=float(phantom.R1r[y, x]) if phantom.R1r[y, x] > 0 else 1.0 / max(float(phantom.T1[y, x]), 1e-6),
        T2f=0.03,
    )