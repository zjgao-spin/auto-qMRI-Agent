# auto-qMRI demo

End-to-end **quantitative MRI** demonstration: **pypulseq** pulse sequences → forward models → **qMRLab-style** fitting in Python (reimplementations; cite qMRLab and original papers). This repository is **MIT**; [qMRLab](https://github.com/qMRLab/qMRLab) is [MIT License](https://github.com/qMRLab/qMRLab/blob/master/LICENSE) (Copyright NeuroPoly, 2017).

The default **circular brain-like phantom** (WM / GM / CSF in `auto_qmri/phantom.py`) supplies **design/reference map values** for consistency checks—not independent physical validation.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py
```

Outputs under `output/`:

| Path | Content |
|------|---------|
| `output/sequences/*.seq` | Pulseq files from **pypulseq** (spoiled GRE + spin-echo MESE) |
| `output/fitted_maps.npz` | T1, T2, PD, MTR, MTsat, MTV, qMT_F, qMT_kr |
| `output/figures/maps.png` | Phantom vs fit (internal consistency) |
| `output/metrics.json` | NMAE / bias / R² + synthesis backend metadata |

Use `--no-mrzero` for a fast smoke test (~1 s) with **analytic** spoiled-GRE VFA and mono-exponential spin-echo T2. The default circular run uses **MRzero** `isochromat_sim` for VFA and MESE (CPU; ~15–30 s). Large `--phantom brain` forces analytic VFA/T2 (slice too large for per-voxel MRzero).

## Demo results (circular phantom)

Files under `docs/demo_outputs/` are regenerated when you run `python scripts/run_demo.py` with MRzero enabled (default circular). Each row is **phantom/reference | fit | error**—consistency with the built-in maps, not a physical gold standard.

![Classic maps: T1, T2, PD, MTR, MTsat, MTV](docs/demo_outputs/maps.png)

![qMT F, qMT kr, coil gain](docs/demo_outputs/qmt_maps.png)

Optional BrainWeb slice: `python scripts/run_demo.py --phantom brain` (experimental; not used for README figures until the full pipeline is reviewed).

## Pipeline (what is actually simulated)

1. **Sequences** — spoiled GRE (VFA, MPM flashes) and **90°–180° spin-echo** blocks per MESE TE (`auto_qmri/sequences/`).
2. **VFA T1 + MESE T2**
   - **Default (circular, MRzero on):** multi-TR spoiled GRE (block RF, spoiler gradients, T1-dependent TR train) simulated with MRzero `isochromat_sim(..., perfect_spoiling=True)`; exported `.seq` snippets are shortened for inspection.
   - **`--no-mrzero` or large brain slice:** analytic spoiled GRE + `PD·exp(−TE/T2)`.
3. **MTR / MTsat (MPM flashes)** — two-pool **Sled & Pike RP** steady-state GRE (`spgr_sledpike.calc_mxy`) with rectangular MT prep; not simulated in MRzero (MT unsupported there).
4. **qMT F, kr** — separate **qmt_spgr** fit on `spgr_srp_curve` synthetic protocol (same Sled–Pike RP forward model).

## Fitting (`auto_qmri/qmrlab/`)

| Map | Model | Reference |
|-----|-------|-----------|
| T1, M0 | `vfa_t1` | Fram et al., MRM 1987 |
| T2 | MESE log-fit | multi-echo SE (fitted to data above) |
| MTR | `mt_ratio` | semi-quantitative ratio |
| MTsat | `mt_sat` | Helms et al., MRM 2008 |
| MTV | `mtv` | Mezer et al., Nat Med 2013 |
| qMT F, kr | `qmt_spgr` (SledPikeRP) | Sled & Pike, MRM 2001 |

## Tests

```bash
pip install pytest
pytest tests/ -q
```

## Citations

- qMRLab: Karakuzu et al., JOSS 2020 — [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343)
- Sled & Pike pulsed MT: Sled & Pike, MRM 2001
- MRzeroCore: [github.com/MRphysics/MRzero](https://github.com/MRphysics/MRzero)
- pypulseq: [github.com/imr-framework/pypulseq](https://github.com/imr-framework/pypulseq)

## License

MIT (see `LICENSE`).