# auto-qMRI demo

End-to-end **quantitative MRI** demonstration: **pypulseq** pulse sequences → **MRzero** (single-pool) + **two-pool MT** forward model → **qMRLab-style** fitting in Python (MIT-licensed reimplementations; cite qMRLab, no GPL source copied).

One shared **brain-like digital phantom** (WM / GM / CSF) is ground truth for every map.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py
```

Outputs under `output/`:

| Path | Content |
|------|---------|
| `output/sequences/*.seq` | Pulseq files from **pypulseq** |
| `output/fitted_maps.npz` | T1, T2, PD, MTR, MTsat, MTV, qMT_F, qMT_kr, CoilGain |
| `output/figures/maps.png` | Ground truth vs fit |
| `output/metrics.json` | NMAE / bias / R² (classic maps + qMT **F/kr on WM**) |
| `output/figures/qmt_maps.png` | qMT and coil-gain comparison |

Use `--no-mrzero` for a fast smoke test (~1 s). The default path runs **MRzero** `isochromat_sim` on each tissue compartment (CPU-friendly; ~15 s on this repo’s CI VM).

## Demo results (from `python3 scripts/run_demo.py`)

These files are committed under `docs/demo_outputs/` from an actual run on branch `cursor/qmri-qmt-spgr-mtv-097d` (MRzero enabled, default `--qmt-step 2`). Each comparison figure has three columns per row: **truth** (phantom or noise-free pipeline reference), **fit** (qMRLab-style Python fitter), **error**.

**Classic relaxometry + MT + MTV** (`auto_qmri.viz.save_map_comparison` → `run_demo.py`):

![Classic maps: T1, T2, PD, MTR, MTsat, MTV](docs/demo_outputs/maps.png)

**qMT (SledPikeRP) and coil gain** — fitted `qMT_F`, `qMT_kr`, and estimated receive profile vs synthetic ground-truth coil gain used in simulation:

![qMT F, qMT kr, coil gain](docs/demo_outputs/qmt_maps.png)

**Animated fitted maps** — one frame per map, built from `output/fitted_maps.npz` immediately after the same run (no synthetic anatomy):

![Fitted maps GIF](docs/demo_outputs/demo_maps.gif)

Ground-truth column in `maps.png` uses the shared digital phantom (T1/T2/PD/MTR) or noise-free references for MTsat/MTV as in `scripts/run_demo.py`. qMT rows compare to phantom **F** / **kr** on WM and simulated **CoilGain_true**.

## Pipeline

1. **Sequences (`auto_qmri/sequences/`)** — spoiled GRE for VFA T1, MPM (PDw/T1w/MTw), and MESE echo times (pypulseq → `.seq`).
2. **Simulation**
   - **MRzero**: spoilt GRE per compartment via `CustomVoxelPhantom` + `isochromat_sim` (MT not supported in MRzero; see [MRzero FAQ](https://mrsources.github.io/MRzero-Core/faq.html)).
   - **Two-pool forward model** (`auto_qmri/twopool.py`): MT-on/off for MTR / MTsat (qMRLab `qmt_spgr` / Sled & Pike lineage).
3. **Fitting (`auto_qmri/qmrlab/`)** — Python ports of qMRLab models:

| Map | qMRLab module | Reference |
|-----|---------------|-----------|
| T1, M0 | `vfa_t1` | Fram et al., 1987 |
| T2 | MESE log-fit | classic multi-echo SE |
| MTR | `mt_ratio` | semi-quantitative MTR |
| MTsat | `mt_sat` / `MTSAT_exec` | Helms et al., MRM 2008 |
| MTV | `mtv` | Mezer et al., Nat Med 2013 (k-means seg + smoothed receive profile) |
| qMT F, kr | `qmt_spgr` (SledPikeRP) | Sled & Pike, MRM 2001; qMRLab `SPGR_Srp_fun` |

## Phantom parameters

Built in `auto_qmri/phantom.py`:

- **WM** two-pool defaults follow qMRLab `qmt_spgr` starting vector: `F=0.16`, `kr=30 s⁻¹`, `R1f=1 s⁻¹`, `R1r=1 s⁻¹`, `T2f=30 ms`.
- **GM / CSF** use labeled example brain values (T1/T2/PD) consistent with qMRLab tutorial ranges.
- **MTV ground truth**: `1 − PD` after CSF calibration (final step of qMRLab `mtv.fit`).

## Tests

```bash
pip install pytest
pytest tests/ -q
```

## Citations

- qMRLab: Karakuzu et al., JOSS 2020, [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343) — [github.com/qMRLab/qMRLab](https://github.com/qMRLab/qMRLab)
- MRzeroCore: [github.com/MRphysics/MRzero](https://github.com/MRphysics/MRzero)
- pypulseq: [github.com/imr-framework/pypulseq](https://github.com/imr-framework/pypulseq)

## Increment 2 (this branch)

- **`qmt_spgr`** voxel fitting (SledPikeRP) on a 6-point protocol from qMRLab defaults; synthetic qMT data from the same Sled–Pike forward model.
- **`mtv`** with erosion, k-means-style segmentation, Gaussian-smoothed coil gain, CSF PD=1 calibration.

Optional flags: `--qmt-step 2` (default) speeds fitting; `--no-mrzero` for CI.

## Next increments

- SledPikeCW, Yarnykh, Ramani; full spline `mtv_fit3dsplinemodel`
- `qmt_sirfse` / `qmt_bssfp`, ihMT, spin-lock

## License

MIT (see `LICENSE`).