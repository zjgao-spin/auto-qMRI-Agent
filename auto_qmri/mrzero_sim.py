"""MRzero simulation of pypulseq sequences on compartment phantoms.

MRzero does not model magnetization transfer (see MRzero FAQ). MT-weighted
synthetic data use ``auto_qmri.qmrlab.spgr_sledpike`` (Sled & Pike RP), not MRzero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import MRzeroCore as mr0
import numpy as np
import pypulseq as pp

from auto_qmri.sequences.pypulseq_protocols import spoiled_gre, spin_echo


def _prep_sim_data(phantom: mr0.CustomVoxelPhantom) -> mr0.SimData:
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
    return data


def _import_seq(seq_pulseq: pp.Sequence, seq_path: Path) -> mr0.Sequence:
    seq_pulseq.write(str(seq_path))
    return mr0.Sequence.import_file(str(seq_path))


def simulate_spgr_scalar(
    flip_deg: float,
    tr: float,
    te: float,
    pd: float,
    t1: float,
    t2: float,
    seq_path: Optional[Path] = None,
    spin_count: int = 80,
) -> float:
    """Spoiled GRE steady-state signal at ADC (one compartment) via MRzero ``isochromat_sim``."""
    if seq_path is not None and seq_path.is_file():
        seq = mr0.Sequence.import_file(str(seq_path))
    else:
        tmp = Path("/tmp") / "auto_qmri_gre.seq"
        seq = _import_seq(spoiled_gre(flip_deg, tr, te), tmp)

    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, 0.0]],
        PD=pd,
        T1=t1,
        T2=t2,
    )
    data = _prep_sim_data(phantom)
    sig = mr0.isochromat_sim(seq, data, spin_count=spin_count, print_progress=False)
    return float(np.abs(sig.cpu().numpy()).max())


def simulate_spin_echo_scalar(
    te: float,
    pd: float,
    t1: float,
    t2: float,
    seq_path: Optional[Path] = None,
    spin_count: int = 120,
) -> float:
    """Spin-echo signal at echo time ``te`` (one compartment) via MRzero."""
    if seq_path is not None and seq_path.is_file():
        seq = mr0.Sequence.import_file(str(seq_path))
    else:
        tmp = Path("/tmp") / "auto_qmri_se.seq"
        seq = _import_seq(spin_echo(te), tmp)

    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, 0.0]],
        PD=pd,
        T1=t1,
        T2=t2,
    )
    data = _prep_sim_data(phantom)
    sig = mr0.isochromat_sim(seq, data, spin_count=spin_count, print_progress=False)
    return float(np.abs(sig.cpu().numpy()).max())