"""MRzero simulation of pypulseq sequences on compartment phantoms.

MRzero does not model magnetization transfer (see MRzero FAQ). Single-pool
spoiled GRE and spin-echo contrasts use ``isochromat_sim`` here; MT-weighted
data are generated in ``twopool.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import MRzeroCore as mr0
import numpy as np
import pypulseq as pp

from auto_qmri.sequences.pypulseq_protocols import spoiled_gre


def _prep_sim_data(phantom: mr0.CustomVoxelPhantom) -> mr0.SimData:
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
    return data


def simulate_spgr_scalar(
    flip_deg: float,
    tr: float,
    te: float,
    pd: float,
    t1: float,
    t2: float,
    seq_path: Optional[Path] = None,
    spin_count: int = 64,
) -> float:
    """Spoiled GRE steady-state signal at ADC (one compartment) via MRzero."""
    if seq_path is not None and seq_path.is_file():
        seq = mr0.Sequence.import_file(str(seq_path))
    else:
        seq_pulseq = spoiled_gre(flip_deg, tr, te)
        tmp = Path("/tmp") / "auto_qmri_gre.seq"
        seq_pulseq.write(str(tmp))
        seq = mr0.Sequence.import_file(str(tmp))

    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, 0.0]],
        PD=pd,
        T1=t1,
        T2=t2,
    )
    data = _prep_sim_data(phantom)
    sig = mr0.isochromat_sim(seq, data, spin_count=spin_count, print_progress=False)
    return float(np.abs(sig.cpu().numpy()).max())


def se_echo_signal(pd: float, t2: float, te: float) -> float:
    """Classic mono-exponential spin-echo (used with pypulseq MESE timing)."""
    return pd * np.exp(-te / t2)