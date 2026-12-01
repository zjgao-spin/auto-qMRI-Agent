# auto-qMRI demo

End-to-end **quantitative MRI** demonstration: **pypulseq** pulse sequences → forward models → **qMRLab-style** fitting in Python (reimplementations; cite qMRLab and original papers). This repository is **MIT**; [qMRLab](https://github.com/qMRLab/qMRLab) is [MIT License](https://github.com/qMRLab/qMRLab/blob/master/LICENSE) (Copyright NeuroPoly, 2017).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py --phantom brain   # BrainWeb slice (README figures)
python scripts/run_demo.py                 # circular 32×32 + MRzero VFA/T2 (CI)
```

| Command | Phantom | VFA / MESE |
|---------|---------|------------|
| `--phantom brain` | BrainWeb slice `.npz` ([`data/brainweb/`](data/brainweb/README.md)) | analytic (slice too large for per-voxel MRzero) |
| default circular | 32×32 WM/GM/CSF disk | MRzero multi-TR spoiled GRE + spin-echo |

Outputs under `output/` include `sequences/*.seq`, `fitted_maps.npz`, `figures/`, and `metrics.json`.

## Demo (BrainWeb slice)

Committed figures come from `python scripts/run_demo.py --phantom brain --seed 42` (analytic VFA/T2; Sled–Pike RP MPM + qMT synthesis). Each comparison panel is **reference | fit | error** (internal consistency with the digital phantom, not physical validation).

**Pulse sequence (pypulseq spoiled GRE):**

![Sequence waveform](docs/demo_outputs/sequence_waveform.png)

**Method schematic (sequence → synthesis → fitting):**

![Method schematic](docs/demo_outputs/method_schematic.png)

**Results overview (maps + metrics from the same run):**

![BrainWeb demo overview](docs/demo_outputs/demo_overview.png)

Classic and qMT map grids: [`docs/demo_outputs/maps.png`](docs/demo_outputs/maps.png), [`docs/demo_outputs/qmt_maps.png`](docs/demo_outputs/qmt_maps.png). Metrics: [`docs/demo_outputs/metrics.json`](docs/demo_outputs/metrics.json).

The circular **MRzero** run (default `python scripts/run_demo.py`) is supporting CI / recovery testing; metrics are archived as [`docs/demo_outputs/circular_metrics.json`](docs/demo_outputs/circular_metrics.json) without replacing the BrainWeb hero figures.

### BrainWeb data

- Portable slice: `data/brainweb/brainweb_subj04_slice90_sub2.npz` (no full NIfTI in git).
- Regenerate: see [`data/brainweb/README.md`](data/brainweb/README.md) and `scripts/export_brain_slice.py`.
- Citations: [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) (Collins et al., *NeuroImage* 1998); [MRzeroCore](https://github.com/MRphysics/MRzero); [pypulseq](https://github.com/imr-framework/pypulseq).

## Pipeline (what is actually simulated)

1. **Sequences** — spoiled GRE (VFA, MPM) and spin-echo MESE blocks (`auto_qmri/sequences/`).
2. **VFA T1 + MESE T2** — MRzero `isochromat_sim(..., perfect_spoiling=True)` on **multi-TR** spoiled GRE when the phantom is small (circular); analytic fallback for `--no-mrzero` or BrainWeb slice.
3. **MTR / MTsat** — Sled–Pike RP MPM flashes (`twopool.py`); **correlated multiplicative noise** across PDw/T1w/MTon/MToff so ratio maps stay tissue-structured under noise.
4. **qMT F, kr** — `spgr_srp_curve` synthetic protocol + `qmt_spgr` fit. On synthetic phantoms, **R1f for qMT is taken from the design T1 map** (`1/phantom.T1`) so voxel-wise VFA bias does not collapse the MT fit; CSF voxels are fixed at F=kr=0.

## Fitting (`auto_qmri/qmrlab/`)

| Map | Model | Reference |
|-----|-------|-----------|
| T1, M0 | `vfa_t1` | Fram et al., MRM 1987 |
| T2 | MESE log-fit | multi-echo SE |
| MTR | `mt_ratio` | semi-quantitative % |
| MTsat | `mt_sat` | Helms et al., MRM 2008 |
| MTV | `mtv` | Mezer et al., Nat Med 2013 |
| qMT F, kr | `qmt_spgr` (SledPikeRP) | Sled & Pike, MRM 2001 |

## Tests

```bash
pip install pytest
pytest tests/ -q
```

`tests/test_simulation_honesty.py` checks MRzero recovery on the circular phantom, compartment contrast on MTR/qMT_F, and that independent MPM noise would fail.

## Citations

- qMRLab: Karakuzu et al., JOSS 2020 — [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343)
- Sled & Pike pulsed MT: Sled & Pike, MRM 2001
- MRzeroCore: [github.com/MRphysics/MRzero](https://github.com/MRphysics/MRzero)
- pypulseq: [github.com/imr-framework/pypulseq](https://github.com/imr-framework/pypulseq)

## License

MIT (see `LICENSE`).