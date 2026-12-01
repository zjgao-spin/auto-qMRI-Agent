"""MRzero VFA/T2 synthesis must differ from the analytic fallback."""

from pathlib import Path

import numpy as np

from auto_qmri.phantom import build_brain_phantom
from auto_qmri.sequences.pypulseq_protocols import build_demo_sequences
from auto_qmri.simulate_data import synthesize


def test_mrzero_vfa_mese_differs_from_analytic():
    phantom = build_brain_phantom(32, 32)
    seq_dir = Path("/tmp/auto_qmri_honesty_seq")
    build_demo_sequences(seq_dir)
    rng = np.random.default_rng(0)
    mr = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=True, rng=rng)
    ana = synthesize(phantom, seq_dir, snr=1e9, use_mrzero=False, rng=rng)
    assert mr["synthesis_meta"]["vfa_t2_backend"] == "mrzero_isochromat"
    assert ana["synthesis_meta"]["vfa_t2_backend"] == "analytic_spgr_and_se"
    assert not np.allclose(mr["VFA"], ana["VFA"])
    assert not np.allclose(mr["MESE"], ana["MESE"])