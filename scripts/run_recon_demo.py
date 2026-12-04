#!/usr/bin/env python3
"""Cartesian CG-SENSE, or radial sampling, on a teaching phantom.

``--phantom disk`` (the default) writes the circular-disk figure. That disk
is not a brain. ``--phantom brainweb`` writes a separate figure for BrainWeb
subject 04, mid-axial z=182, on the processed even grid. ``--phantom
brainweb-tikhonov`` writes the identity-Tikhonov comparison on that same
Cartesian acquisition. ``--phantom brainweb-radial`` samples that same
Ernst-weighted object on golden-angle spokes and reconstructs it.
``--phantom rrsg-brain`` reads the public RRSG radial brain HDF5 when that
file is already on disk. That file has no ground truth. It is an unofficial
second test object, not a BrainWeb replacement, and not a reproduction of
Pruessmann et al., MRM 2001, of Maier et al., MRM 2021, or of the RRSG
challenge. None of these runs overwrite the qMRI hero files. The BrainWeb
slice is not in-vivo and not a patient.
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
    brainweb_tikhonov_document,
    run_brainweb_cartesian_cgsense,
    run_brainweb_tikhonov_comparison,
)
from auto_qmri.recon.brainweb_radial import brainweb_radial_document, run_brainweb_radial
from auto_qmri.recon.cgsense import metrics_document, run_cartesian_cgsense
from auto_qmri.recon.rrsg_brain import (
    FILE_MD5,
    FILE_URL,
    rrsg_brain_document,
    run_rrsg_brain,
    write_rrsg_brain_figure,
)
from auto_qmri.recon.figures import (
    write_cgsense_figure,
    write_radial_brainweb_figure,
    write_tikhonov_comparison_figure,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phantom",
        choices=("disk", "brainweb", "brainweb-tikhonov", "brainweb-radial", "rrsg-brain"),
        default="disk",
        help=(
            "disk: circular WM/GM/CSF phantom. "
            "brainweb: subject 04, z=182, unregularized Cartesian. "
            "brainweb-tikhonov: identity Tikhonov on that Cartesian acquisition. "
            "brainweb-radial: golden-angle spokes on that same Ernst image. "
            "rrsg-brain: unofficial RRSG radial brain file, if it has been fetched."
        ),
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=ROOT / "data" / "rrsg" / "rawdata_brain_radial_96proj_12ch.h5",
        help="RRSG brain HDF5 used only by --phantom rrsg-brain",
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
    elif args.phantom == "brainweb":
        result = run_brainweb_cartesian_cgsense(seed=args.seed)
        document = brainweb_metrics_document(result)
        json_path = args.out / "recon_cgsense_brainweb_metrics.json"
        figure_path = args.out / "recon_cgsense_brainweb_overview.png"
        write_cgsense_figure(figure_path, result, brainweb_figure_captions(result))
        nrmse = document["nrmse_magnitude_inside_brain"]
    elif args.phantom == "brainweb-tikhonov":
        comparison = run_brainweb_tikhonov_comparison(seed=args.seed)
        document = brainweb_tikhonov_document(comparison)
        json_path = args.out / "recon_cgsense_brainweb_tikhonov.json"
        figure_path = args.out / "recon_cgsense_brainweb_tikhonov.png"
        write_tikhonov_comparison_figure(figure_path, document)
        print(
            "λ {lam:.1e}  iterations unregularized {u_it}  tikhonov {t_it}  "
            "NRMSE unregularized {unregularized:.6f}  tikhonov {tikhonov:.6f}".format(
                lam=document["lambda"],
                u_it=document["unregularized"]["iterations"],
                t_it=document["tikhonov"]["iterations"],
                unregularized=document["unregularized"]["nrmse_magnitude_inside_brain"],
                tikhonov=document["tikhonov"]["nrmse_magnitude_inside_brain"],
            )
        )
        json_path.write_text(json.dumps(document, indent=2) + "\n")
        print(f"wrote {figure_path}")
        print(f"wrote {json_path}")
        return 0
    elif args.phantom == "brainweb-radial":
        result = run_brainweb_radial(seed=args.seed)
        document = brainweb_radial_document(result)
        json_path = args.out / "recon_radial_brainweb.json"
        figure_path = args.out / "recon_radial_brainweb.png"
        write_radial_brainweb_figure(figure_path, result, document)
        nrmse = document["nrmse_magnitude_inside_brain"]
        print(
            "NRMSE gridding {radial_gridding:.6f}  radial CG {radial_cg_sense:.6f}  "
            "iteration {iteration}  residual {residual:.3e}".format(
                iteration=document["cg"]["recorded_iteration"],
                residual=document["cg"]["relative_residual"],
                **nrmse,
            )
        )
        json_path.write_text(json.dumps(document, indent=2) + "\n")
        print(f"wrote {figure_path}")
        print(f"wrote {json_path}")
        return 0
    elif args.phantom == "rrsg-brain":
        if not args.h5.is_file():
            print(
                f"The RRSG brain file is not at {args.h5}.\n"
                "Fetch it with: python scripts/fetch_rrsg_brain.py\n"
                f"URL: {FILE_URL}\n"
                f"md5: {FILE_MD5}\n"
                "This command does not download the file."
            )
            return 2
        result = run_rrsg_brain(args.h5)
        document = rrsg_brain_document(result)
        json_path = args.out / "recon_rrsg_brain.json"
        figure_path = args.out / "recon_rrsg_brain.png"
        write_rrsg_brain_figure(figure_path, result, document)
        print(
            "unofficial RRSG brain  iteration {iteration}  "
            "hit tolerance {hit}  residual {residual:.6e}  "
            "no ground truth  no NRMSE".format(
                iteration=document["cg"]["recorded_iteration"],
                hit=document["cg"]["hit_tolerance"],
                residual=document["cg"]["relative_residual"],
            )
        )
        json_path.write_text(json.dumps(document, indent=2) + "\n")
        print(f"wrote {figure_path}")
        print(f"wrote {json_path}")
        return 0
    else:
        raise ValueError(args.phantom)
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
