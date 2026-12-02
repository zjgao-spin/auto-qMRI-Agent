#!/usr/bin/env python3
"""Centric Cartesian k-space filling on the BrainWeb hero slice.

One MRzero-Core phase-graph simulation (point isochromats) of a 2D spoiled
GRE. The figure and the GIF show the pypulseq waveform of that .seq, the
grayscale k-space in acquisition order, and the partial Cartesian IFFT.

The object is BrainWeb subject 04, mid-axial z=182, on the 216×180 processed
hero grid (1.0 mm, no further stride, no interpolation). It is not the native
0.5 mm volume. Each WM, GM, or CSF channel above 0.01 is its own point
isochromat, and a mixed voxel is their sum. A single-channel voxel keeps that
class's one T1 and T2. It is a digital phantom. It is not in-vivo and not a
patient. Gz is not played. This is not a quantitative fit and not an MT, MTR,
MTsat, or qMT path.

Pillow writes the GIF. It is not in requirements.txt. The committed GIF was
written with the Pillow that was installed for that run.

  pip install pillow
  python scripts/run_kspace_process.py --seed 42
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

from auto_qmri.kspace_process import (  # noqa: E402
    DEMO_FACTOR,
    DEMO_N_DUMMY,
    DEMO_SEED,
    metrics_document,
    render_gif,
    render_keyframe,
    run_brainweb_kspace_process,
    write_metrics,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument("--factor", type=int, default=DEMO_FACTOR)
    parser.add_argument("--n-dummy", type=int, default=DEMO_N_DUMMY)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo_outputs",
        help="Directory for the GIF, the key-frame PNG, and the metrics JSON",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq_path = args.out / "kspace_process_brainweb.seq"
    started = time.perf_counter()
    result = run_brainweb_kspace_process(
        factor=args.factor,
        n_dummy=args.n_dummy,
        seed=args.seed,
        seq_path=seq_path,
    )
    simulated = time.perf_counter()
    key_path = args.out / "kspace_process_brainweb_keyframes.png"
    gif_path = args.out / "kspace_process_brainweb.gif"
    json_path = args.out / "kspace_process_brainweb_metrics.json"
    captions = render_keyframe(key_path, result)
    render_gif(gif_path, result)
    document = metrics_document(result, captions)
    document["runtime_s"] = {
        "simulation": simulated - started,
        "total": time.perf_counter() - started,
    }
    write_metrics(json_path, document)
    processing = document["processing"]
    print(
        f"grid {processing['matrix_ny']}×{processing['matrix_nx']}  "
        f"voxel {processing['voxel_mm']} mm  "
        f"voxels {document['mrzero']['n_voxels']}  "
        f"dummy {document['protocol']['n_dummy']}"
    )
    print(
        f"played TR {document['protocol']['played_tr_s'] * 1e3:.2f} ms  "
        f"TE {document['protocol']['te_s'] * 1e3:.2f} ms  "
        f"kx err {document['trajectory']['kx_err_per_m']:.3e}"
    )
    print(f"wrote {gif_path}")
    print(f"wrote {key_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
