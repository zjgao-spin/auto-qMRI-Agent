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

The circular **MRzero** run (default `python scripts/run_demo.py`) is supporting CI / recovery testing. It does not replace the BrainWeb hero figures. Its maps are kept separately: [`circular_maps.png`](docs/demo_outputs/circular_maps.png), [`circular_qmt_maps.png`](docs/demo_outputs/circular_qmt_maps.png), [`circular_metrics.json`](docs/demo_outputs/circular_metrics.json).

### BrainWeb data

- Portable slice: `data/brainweb/brainweb_subj04_slice182_sub2.npz` — anatomical **axial** plane, **z = 182** on the MRzero subject-04 volume (Z superior, about 0–361 at 0.5 mm). In-plane subsample 2 only. This is a mid-axial cut (lateral ventricles and basal ganglia), not the inferior posterior-fossa slice at z=90.
- Regenerate: see [`data/brainweb/README.md`](data/brainweb/README.md) and `scripts/export_brain_slice.py`. Full NIfTI volumes are not in git.
- Citations: [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) (Collins et al., *NeuroImage* 1998); [MRzeroCore](https://github.com/MRphysics/MRzero); [pypulseq](https://github.com/imr-framework/pypulseq).

## Pipeline (what is actually simulated)

1. **Sequences** — spoiled GRE (VFA, MPM) and spin-echo MESE blocks (`auto_qmri/sequences/`).
2. **VFA T1 + MESE T2** — On the circular phantom, MRzero `isochromat_sim(..., perfect_spoiling=True)` of a **multi-TR** spoiled GRE whose block lengths sum to the nominal TR (single isochromat; perfect spoiling already removes transverse magnetization), plus a spin-echo. `--phantom brain` and `--no-mrzero` use the analytic Ernst spoiled GRE and a mono-exponential SE.
3. **MTR / MTsat** — Sled–Pike RP MPM flashes (`twopool.py`). Noise on PDw/T1w/MTon/MToff is **only partially correlated** (a shared factor plus an independent draw per contrast), so ratios do not cancel. Metrics compare the fits to **design** values of that two-pool model, not to a noiseless copy of the simulated volumes.
4. **qMT F, kr** — `spgr_srp_curve` + `qmt_spgr`, with **R1f = 1/T1 from the VFA fit**. CSF is fitted; it is not overwritten to F=kr=0. The acquisition is 15 preparations: qMRLab's five offsets (443, 1088, 2732, 6862, 17235 Hz) at 142° and 426°, plus a 1000° pulse at those same offsets (10.2 ms rectangular pulse, TR 25 ms, readout 7°). Two powers leave F and kr nearly collinear at the demo SNR, and kr is not identified; the third power is what separates them. Every masked voxel is fit (`--qmt-step 1`). A larger stride fits one voxel per tissue in each block. Painting only the corner tissue, which is what stride 6 used to do, left about a quarter of BrainWeb white matter at F = kr = 0. R1r is fixed equal to R1f. BrainWeb WM uses R1r = 1 s⁻¹ and R1f = 0.9 s⁻¹, so kr keeps a small positive bias from that assumption. Design R1f plus a CSF clamp exists only as `fit_qmt_spgr_map_ablation_design_r1_csf_clamp` and is not what the figures or recovery tests report.
5. **MTV** — the number in `metrics.json` is against a **noiseless self-reference** of the same `mtv` fit. **PD** is CSF-calibrated M0 versus phantom PD normalized to CSF=1. On the MRzero path, M0 is first divided by the GRE T2 weight at the ADC (3.845 ms). A negative R² is a scale failure and is shown in the overview, not dropped. qMT kr is still a little noisier than F. WM R² for F and kr is undefined when those reference maps are constant inside WM and the fit is not exact. A few percent of CSF voxels can still reach the F or kr bound, because a null MT curve is only weakly informative; WM and GM do not, and the CSF median stays near 0 without a clamp.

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

`tests/test_simulation_honesty.py` checks MRzero recovery on the circular phantom (T1 in the analytic range, tight MTV), that qMT CSF F is low **without** a clamp, and that a shared-scale self-copy of MTR does not pass the ratio gate.

## Citations

- qMRLab: Karakuzu et al., JOSS 2020 — [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343)
- Sled & Pike pulsed MT: Sled & Pike, MRM 2001
- MRzeroCore: [github.com/MRphysics/MRzero](https://github.com/MRphysics/MRzero)
- pypulseq: [github.com/imr-framework/pypulseq](https://github.com/imr-framework/pypulseq)

## License

MIT (see `LICENSE`).