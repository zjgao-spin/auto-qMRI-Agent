#!/usr/bin/env python3
"""One excitation pulse, then the free induction decay of one isochromat.

The sequence is pypulseq. The samples are MRzero-Core ``isochromat_sim``
(seed 42 by default, ``spin_count=1``). The figure is those ADC samples
versus time. This is an educational digital-phantom demo. It is not a
clinical diagnostic tool, not in-vivo or scanner validation, and not a
paper reproduction. It does not encode k-space and it does not fit a map.

  python scripts/run_fid_demo.py --seed 42

The ``.seq`` written next to the figure is gitignored.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import matplotlib

matplotlib.use("Agg")

from auto_qmri.fid import (  # noqa: E402
    DEMO_SEED,
    render_fid_figure,
    run_teaching_fid,
    teaching_fid_document,
    write_teaching_fid_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs",
        help="Directory for the FID figure, the JSON record, and the .seq",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    figure_path = args.out / "fid_teaching.png"
    json_path = args.out / "fid_teaching.json"
    seq_path = args.out / "fid_teaching.seq"
    result = run_teaching_fid(seed=args.seed, seq_path=seq_path)
    render_fid_figure(figure_path, result)
    document = teaching_fid_document(result)
    write_teaching_fid_json(json_path, document)
    summary = document["summary"]
    print(
        f"samples {summary['n_samples']}  "
        f"first |S| {summary['first_magnitude']:.6f}  "
        f"last |S| {summary['last_magnitude']:.6f}  "
        f"model abs err {document['model_check']['max_abs_error']:.3e}"
    )
    print(f"wrote {figure_path}")
    print(f"wrote {json_path}")
    print(f"wrote {seq_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
