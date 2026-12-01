"""MRzero simulation of pypulseq sequences on compartment phantoms.

MRzero does not model magnetization transfer (see MRzero FAQ). MT-weighted
synthetic data use ``auto_qmri.qmrlab.spgr_sledpike`` (Sled & Pike RP), not MRzero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import MRzeroCore as mr0
import numpy as np

from auto_qmri.sequences.pypulseq_protocols import spoiled_gre, spin_echo, tr_repetitions_for_t1

# Time from the instantaneous RF to the ADC sample of ``spoiled_gre(..., te=4e-3)``.
# Measured as ``-T2 * log(S_mrzero / S_ernst)``; it is the same for WM, GM, and CSF.
GRE_SAMPLE_TIME_S = 3.845e-3


def _prep_sim_data(phantom: mr0.CustomVoxelPhantom) -> mr0.SimData:
    data = phantom.build()
    data.voxel_pos = data.voxel_pos.float()
    return data


def _steady_gre_signal(
    flip_deg: float,
    tr: float,
    te: float,
    pd: float,
    t1: float,
    t2: float,
    *,
    spin_count: int = 1,
) -> float:
    """Spoiled GRE steady-state magnitude via multi-TR sequence + perfect spoiling.

    ``spin_count=1`` is the single-isochromat Ernst probe. A random intra-voxel cloud
    (the previous default of 48) changes the T2' scale from flip to flip and biases VFA T1.
    Perfect spoiling already removes transverse magnetization between TRs.
    """
    n_tr = tr_repetitions_for_t1(t1, tr)
    n_adc = 4
    ppseq = spoiled_gre(flip_deg, tr, te, n_adc=n_adc, n_tr=n_tr, steady_state=True)
    tmp = Path("/tmp") / f"auto_qmri_gre_{flip_deg}_{n_tr}.seq"
    ppseq.write(str(tmp))
    seq = mr0.Sequence.import_file(str(tmp))

    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, 0.0]],
        PD=pd,
        T1=t1,
        T2=t2,
        T2dash=1.0,
    )
    data = _prep_sim_data(phantom)
    sig = mr0.isochromat_sim(
        seq, data, spin_count=spin_count, perfect_spoiling=True, print_progress=False
    )
    arr = np.abs(sig.detach().cpu().numpy().reshape(-1)).astype(np.float64)
    if arr.size < n_adc:
        return float(np.max(arr) if arr.size else 0.0)
    return float(np.max(arr[-n_adc:]))


def simulate_spgr_scalar(
    flip_deg: float,
    tr: float,
    te: float,
    pd: float,
    t1: float,
    t2: float,
    seq_path: Optional[Path] = None,
    spin_count: int = 1,
) -> float:
    """Spoiled GRE steady-state ADC signal (one compartment) via MRzero."""
    del seq_path  # Runtime rebuild with T1-dependent TR count (exported .seq is illustrative only).
    return _steady_gre_signal(
        flip_deg, tr, te, pd, t1, t2, spin_count=spin_count
    )


def simulate_spin_echo_scalar(
    te: float,
    pd: float,
    t1: float,
    t2: float,
    seq_path: Optional[Path] = None,
    spin_count: int = 64,
) -> float:
    """Spin-echo signal at echo time ``te`` (one compartment) via MRzero."""
    if seq_path is not None and seq_path.is_file():
        seq = mr0.Sequence.import_file(str(seq_path))
    else:
        tmp = Path("/tmp") / "auto_qmri_se.seq"
        spoiled = spin_echo(te)
        spoiled.write(str(tmp))
        seq = mr0.Sequence.import_file(str(tmp))

    phantom = mr0.CustomVoxelPhantom(
        pos=[[0.0, 0.0, 0.0]],
        PD=pd,
        T1=t1,
        T2=t2,
    )
    data = _prep_sim_data(phantom)
    sig = mr0.isochromat_sim(
        seq, data, spin_count=spin_count, perfect_spoiling=True, print_progress=False
    )
    arr = np.abs(sig.detach().cpu().numpy().reshape(-1)).astype(np.float64)
    return float(np.max(arr)) if arr.size else 0.0