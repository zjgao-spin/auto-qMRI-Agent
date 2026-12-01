#!/usr/bin/env python3
"""Export one axial BrainWeb slice to a compact .npz. Do not commit NIfTI volumes.

The MRzero BrainWeb volume is RAS+ with shape about (362, 434, 362): X right,
Y anterior, Z superior, 0.5 mm (twice the classic 1 mm BrainWeb grid). Anatomical
axial slices are ``PD[:, :, z]``. z≈90 is inferior (posterior fossa / cerebellum).
A mid-axial cut through the lateral ventricles is near z=180–190. ``--subsample``
is in-plane only (both X and Y); it does not downsample Z.

Example (no .nii on disk; uses MRzero's BrainWeb byte cache)::

    python scripts/export_brain_slice.py --cache-dir /tmp/brainweb_cache \\
        --slice-idx 182 --subsample 2 \\
        -o data/brainweb/brainweb_subj04_slice182_sub2.npz

Example (local NIfTI phantom next to the json)::

    export BRAINWEB_JSON=/path/to/brainweb-subj04-3T.json
    python scripts/export_brain_slice.py --slice-idx 182 --subsample 2 \\
        -o data/brainweb/brainweb_subj04_slice182_sub2.npz
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

# Same coefficients MRzero ``generate_brainweb_phantoms`` writes into the NIfTI
# (phantom/brainweb/brainweb_data.json "density").
_DENSITY = {"wm": 0.7, "gm": 0.8, "csf": 1.0}
_ALIAS = {"wm": "wht", "gm": "gry", "csf": "csf"}


def _from_cache(cache: Path, slice_idx: int, subsample: int) -> dict[str, np.ndarray]:
    from MRzeroCore.phantom.brainweb import load_tissue

    channels = {}
    shape = None
    for name, alias in _ALIAS.items():
        vol = load_tissue(4, alias, cache)
        if vol.ndim != 3:
            raise SystemExit(f"{alias} volume is not 3-D: {vol.shape}")
        if not (0 <= slice_idx < vol.shape[2]):
            raise SystemExit(
                f"slice {slice_idx} is outside axial Z (0..{vol.shape[2] - 1}). "
                "Z is superior; mid-axial is near the middle of that axis, not z=90."
            )
        sl = np.asarray(vol[:, :, slice_idx], dtype=np.float32) * _DENSITY[name]
        if subsample > 1:
            sl = sl[::subsample, ::subsample]
        channels[name] = sl
        shape = vol.shape
    channels["original_size"] = np.asarray(shape, dtype=np.float64)
    return channels


def _from_tissue_dict(json_path: Path, slice_idx: int, subsample: int) -> dict[str, np.ndarray]:
    import MRzeroCore as mr0

    td = mr0.TissueDict.load(str(json_path))
    channels = {}
    for name in ("wm", "gm", "csf"):
        vol = td[name].PD
        if int(slice_idx) >= int(vol.shape[2]):
            raise SystemExit(f"slice {slice_idx} is outside Z axis of length {vol.shape[2]}")
        sl = vol[:, :, slice_idx]
        if hasattr(sl, "detach"):
            sl = sl.detach().cpu().numpy()
        sl = np.asarray(sl, dtype=np.float32)
        if subsample > 1:
            sl = sl[::subsample, ::subsample]
        channels[name] = sl
    channels["original_size"] = np.asarray(td["wm"].PD.shape, dtype=np.float64)
    return channels


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, default=None, help="Path to brainweb-subj04-3T.json next to NIfTIs")
    p.add_argument("--cache-dir", type=Path, default=None, help="MRzero BrainWeb raw-byte cache (no NIfTI)")
    p.add_argument("--slice-idx", type=int, default=182, help="Axial index along Z (superior), 0..361")
    p.add_argument("--subsample", type=int, default=2, help="In-plane stride on X and Y only")
    p.add_argument("-o", "--output", type=Path, required=True)
    args = p.parse_args()

    cache = args.cache_dir
    json_path = args.json or (Path(os.environ["BRAINWEB_JSON"]) if os.environ.get("BRAINWEB_JSON") else None)
    if cache is not None:
        channels = _from_cache(cache, args.slice_idx, args.subsample)
        source = (
            "BrainWeb subject 04 via MRzeroCore load_tissue (3T densities wm=0.7, gm=0.8, csf=1). "
            "Axial plane is vol[:, :, z]; subsample is in-plane only."
        )
    elif json_path is not None and json_path.is_file():
        channels = _from_tissue_dict(json_path, args.slice_idx, args.subsample)
        source = "BrainWeb subject 04 via MRzeroCore TissueDict (3T json). Axial = PD[:, :, z]."
    else:
        raise SystemExit("Pass --cache-dir or --json / BRAINWEB_JSON. Do not commit the NIfTI volumes.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        pd_wm=channels["wm"].astype(np.float32),
        pd_gm=channels["gm"].astype(np.float32),
        pd_csf=channels["csf"].astype(np.float32),
        slice_idx=np.int32(args.slice_idx),
        subsample=np.int32(args.subsample),
        source=np.array(source),
        original_size=channels["original_size"],
        plane=np.array("axial"),
        axis=np.array("z"),
        display=np.array("native_xy"),
    )
    print(
        f"Wrote {args.output} axial z={args.slice_idx} "
        f"in-plane subsample={args.subsample} shape={channels['wm'].shape}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
