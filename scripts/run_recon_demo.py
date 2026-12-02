#!/usr/bin/env python3
"""Cartesian CG-SENSE on the circular disk, or on the BrainWeb hero slice.

``--phantom disk`` (the default) writes the circular-disk figure. That disk
is not a brain. ``--phantom brainweb`` writes a separate figure for BrainWeb
subject 04, mid-axial z=182, on the processed even grid. That slice is not
in-vivo and not a patient. Neither run is a reproduction of Pruessmann et al.,
MRM 2001, or of Maier et al., MRM 2021.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_qmri.recon.brainweb_cgsense import (
    brainweb_figure_captions,
    brainweb_metrics_document,
    run_brainweb_cartesian_cgsense,
)
from auto_qmri.recon.cgsense import metrics_document, run_cartesian_cgsense
from auto_qmri.recon.figures import write_cgsense_figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phantom",
        choices=("disk", "brainweb"),
        default="disk",
        help="disk: circular WM/GM/CSF phantom. brainweb: subject 04, z=182.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs",
        help="Directory for the overview PNG and the metrics JSON",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phantom == "disk":
        result = run_cartesian_cgsense(seed=args.seed)
        document = metrics_document(result)
        json_path = args.out / "recon_cgsense_metrics.json"
        figure_path = args.out / "recon_cgsense_overview.png"
        write_cgsense_figure(figure_path, result)
        nrmse = document["nrmse_magnitude_inside_disk"]
    else:
        result = run_brainweb_cartesian_cgsense(seed=args.seed)
        document = brainweb_metrics_document(result)
        json_path = args.out / "recon_cgsense_brainweb_metrics.json"
        figure_path = args.out / "recon_cgsense_brainweb_overview.png"
        write_cgsense_figure(figure_path, result, brainweb_figure_captions(result))
        nrmse = document["nrmse_magnitude_inside_brain"]
    json_path.write_text(json.dumps(document, indent=2) + "\n")
    print(
        "NRMSE full {fully_sampled_roemer:.6f}  zero-fill {zero_filled_roemer:.6f}  "
        "CG {cg_sense:.6f}".format(**nrmse)
    )
    print(f"wrote {figure_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
