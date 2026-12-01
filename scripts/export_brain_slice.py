#!/usr/bin/env python3
"""Export a 2-D BrainWeb slice to a compact .npz (run locally with 3-D NIfTIs).

Requires MRzeroCore and the BrainWeb subject-04 3T BIfTI/json on disk — do **not**
commit the large ``.nii.gz`` volumes to this repo.

Example:

    export BRAINWEB_JSON=/path/to/brainweb-subj04-3T.json
    python scripts/export_brain_slice.py --slice-idx 90 --subsample 2 \\
        -o data/brainweb/brainweb_subj04_slice90_sub2.npz
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, default=None, help="Path to brainweb-subj04-3T.json")
    p.add_argument("--slice-idx", type=int, default=90)
    p.add_argument("--subsample", type=int, default=2)
    p.add_argument("-o", "--output", type=Path, required=True)
    args = p.parse_args()

    json_path = args.json or Path(os.environ.get("BRAINWEB_JSON", ""))
    if not json_path.is_file():
        raise SystemExit("Set --json or BRAINWEB_JSON to brainweb-subj04-3T.json on your machine.")

    import MRzeroCore as mr0

    td = mr0.TissueDict.load(str(json_path))

    def extract(name: str) -> np.ndarray:
        sl = td[name].PD[:, :, args.slice_idx].cpu().numpy()
        if args.subsample > 1:
            sl = sl[:: args.subsample, :: args.subsample]
        return sl.astype(np.float32)

    orig = td["wm"].size
    np.savez_compressed(
        args.output,
        pd_wm=extract("wm"),
        pd_gm=extract("gm"),
        pd_csf=extract("csf"),
        slice_idx=np.int32(args.slice_idx),
        subsample=np.int32(args.subsample),
        source=np.array("BrainWeb subject 04 via MRzeroCore TissueDict (3T json)"),
        original_size=np.asarray(orig, dtype=np.float64),
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())