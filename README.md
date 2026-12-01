# auto-qMRI demo

Open-source educational demo of a Pulseq → simulation → qMRLab-style fitting loop on a digital phantom; not a clinical diagnostic tool and not in-vivo or scanner validation.

End-to-end **quantitative MRI** demonstration: **pypulseq** pulse sequences → **MRzero** (single-pool) + **two-pool MT** forward model → **qMRLab-style** fitting in Python. Cite qMRLab. No qMRLab, hMRI, or other GPL source is copied. This repository is MIT; the MRzero-Core dependency is AGPL-3.0 (see [License](#license)).

One shared **circular digital phantom with WM / GM / CSF compartments** supplies the reference maps for every fit.

## Limits

- **Phantom.** Circular digital phantom with WM / GM / CSF compartments. This is not a brain or a brain-like image.
- **Metrics.** NMAE, bias, and R² are internal-consistency checks against this phantom. T1, T2, PD, and MTV use the phantom maps. MTR and MTsat use a noise-free run of the same forward model, and MTsat has no separate absolute ground truth here. They are not physical, in-vivo, or scanner validation.
- **MTV.** Simplified implementation (`MTV = 1 − PD` after CSF calibration). Full k-means segmentation and spline receive-profile correction are deferred.
- **qMT.** Full quantitative MT voxel fitting is not in this demo. It stays under [Next increments](#next-increments-not-in-this-demo).

## Where this demo sits

This repository is a thin Python end-to-end educational demo. It is not a replacement for qMRLab, Pulseq, pypulseq, or MRzero. hMRI, QUIT, and QSMxT are neighboring tools, not substitutes.

| Tool | Role | Relation to this repo |
|------|------|------------------------|
| [Pulseq](https://github.com/pulseq/pulseq) | Open `.seq` pulse-sequence standard | Demo sequences are written in that format. They have not been run on a scanner. |
| [pypulseq](https://github.com/pulseq/pypulseq) | Python package for Pulseq sequence design | Used to write the `.seq` files. |
| [MRzero-Core](https://github.com/MRsources/MRzero-Core) | Isochromat simulation of Pulseq sequences (AGPL-3.0) | Single-pool spoilt GRE on the circular phantom. MRzero does not model MT ([FAQ](https://mrsources.github.io/MRzero-Core/faq.html)). |
| [qMRLab](https://github.com/qMRLab/qMRLab) | Quantitative MRI simulation, fitting, and protocols | Fitting style for a few models, reimplemented in Python. Not qMRLab's qMT toolbox. |
| [hMRI](https://github.com/hMRI-group/hMRI-toolbox) | SPM toolbox for MPM / MTsat | Neighboring tool. GPL-2.0 source is not copied. |
| [QUIT](https://github.com/spinicist/QUIT) | C++ quantitative MRI tools | Neighboring tool. |
| [QSMxT](https://github.com/QSMxT/QSMxT) | Quantitative susceptibility mapping pipeline | Neighboring tool. |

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
| `output/fitted_maps.npz` | T1, T2, PD, MTR, MTsat, MTV |
| `output/figures/maps.png` | Phantom maps vs fit |
| `output/metrics.json` | NMAE / bias / R² |

Use `--no-mrzero` for a fast smoke test (~1 s). The default path runs **MRzero** `isochromat_sim` on each tissue compartment (CPU-friendly; ~1–2 min).

## Pipeline

1. **Sequences (`auto_qmri/sequences/`)** — spoiled GRE for VFA T1, MPM (PDw/T1w/MTw), and MESE echo times (pypulseq → `.seq`).
2. **Simulation**
   - **MRzero**: spoilt GRE per compartment via `CustomVoxelPhantom` + `isochromat_sim` (MRzero does not model MT; see [MRzero FAQ](https://mrsources.github.io/MRzero-Core/faq.html)).
   - **Two-pool forward model** (`auto_qmri/twopool.py`): phenomenological MT-on/off signal scale for MTR / MTsat. Not full quantitative MT voxel fitting.
3. **Fitting (`auto_qmri/qmrlab/`)** — Python reimplementations in the style of qMRLab models:

| Map | qMRLab module | Reference |
|-----|---------------|-----------|
| T1, M0 | `vfa_t1` | Fram et al., 1987 |
| T2 | MESE log-fit | classic multi-echo SE |
| MTR | `mt_ratio` | semi-quantitative MTR |
| MTsat | `mt_sat` / `MTSAT_exec` | Helms et al., MRM 2008 |
| MTV | `mtv` (simplified) | Mezer et al., Nat Med 2013; full k-means + spline B1− deferred |

## Phantom parameters

Built in `auto_qmri/phantom.py`:

- **WM** two-pool defaults follow qMRLab `qmt_spgr` starting vector: `F=0.16`, `kr=30 s⁻¹`, `R1f=1 s⁻¹`, `R1r=1 s⁻¹`, `T2f=30 ms`.
- **GM / CSF** use labeled example compartment values (T1/T2/PD) consistent with qMRLab tutorial ranges.
- **MTV ground truth**: `1 − PD` after CSF calibration (final step of qMRLab `mtv.fit`).

## Tests

```bash
pip install pytest
pytest tests/ -q
```

## Citations

- Pulseq: Layton KJ, Kroboth S, Jia F, et al. *Pulseq: A rapid and hardware-independent pulse sequence prototyping framework.* Magnetic Resonance in Medicine, 2017, 77(4):1544–1552. [doi:10.1002/mrm.26235](https://doi.org/10.1002/mrm.26235). Code: [pulseq/pulseq](https://github.com/pulseq/pulseq).
- PyPulseq: Ravi KS, Geethanath S, Vaughan JT. *PyPulseq: A Python Package for MRI Pulse Sequence Design.* Journal of Open Source Software, 2019, 4(42):1725. [doi:10.21105/joss.01725](https://doi.org/10.21105/joss.01725). Code: [pulseq/pypulseq](https://github.com/pulseq/pypulseq).
- MRzero: Loktyushin A, Herz K, Dang N, et al. *MRzero – Automated discovery of MRI sequences using supervised learning.* Magnetic Resonance in Medicine, 2021, 86(2):709–724. [doi:10.1002/mrm.28727](https://doi.org/10.1002/mrm.28727). Code: [MRsources/MRzero-Core](https://github.com/MRsources/MRzero-Core).
- qMRLab: Karakuzu A, Boudreau M, Duval T, et al. *qMRLab: Quantitative MRI analysis, under one umbrella.* Journal of Open Source Software, 2020, 5(53):2343. [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343). Code: [qMRLab/qMRLab](https://github.com/qMRLab/qMRLab). Style reimplementation only; no upstream source is copied. Upstream qMRLab is MIT; the citation remains required.
- MTsat: Helms G, Dathe H, Kallenberg K, Dechent P. *High-resolution maps of magnetization transfer with inherent correction for RF inhomogeneity and T1 relaxation obtained from 3D FLASH MRI.* Magnetic Resonance in Medicine, 2008, 60(6):1396–1407. [doi:10.1002/mrm.21732](https://doi.org/10.1002/mrm.21732).
- MTV: Mezer A, et al. *Quantifying the local tissue volume and composition in individual brains with magnetic resonance imaging.* Nature Medicine, 2013, 19(12):1667–1672. [doi:10.1038/nm.3390](https://doi.org/10.1038/nm.3390). This demo uses the simplified `1 − PD` step, not the full pipeline.

## Related work from our group

These papers are from the same research group. **Neither method is implemented in this demo.** This repository does not contain pulsed spin-lock macromolecular proton fraction imaging, off-resonance extended-EPG modeling, or the experiments reported in those abstracts and papers. [June-phy/off-resonance-EPG-MT](https://github.com/June-phy/off-resonance-EPG-MT) is a separate repository and is not part of this project.

- Shan Q, Yu Z, Jiang B, Hou J, Shen Q, Chu WCW, Wong VWS, Chen W. *Quantitative macromolecular proton fraction imaging using pulsed spin-lock.* Magnetic Resonance in Medicine, 2025, 94(6):2492–2507. [doi:10.1002/mrm.70021](https://doi.org/10.1002/mrm.70021).
- Qianxue Shan, Vincent Wong, Ziqiang Yu, Zijian GAO, Qiuyi Shen, Chun Liu, Queenie Chan, Winnie Chu, Weitian Chen. *Pulsed Off-Resonance MT with Intrinsic Blood Suppression: Modeling with an Extended EPG Framework and Experimental Results.* ISMRM & ISMRT Annual Meeting, Cape Town, 9–14 May 2026. Abstract 569-06-005, digital poster, session Magnetization Transfer and Relaxometry (Wednesday 13 May 2026, 16:55–17:50, digital posters row J). Public page: <https://echo.ismrm.org/abstracts/view/f94dacda-c309-4b52-bbe3-99373e5f3fa8>. Session: <https://echo.ismrm.org/program/ISMRM2026/at-a-glance/session/812>. Meeting: <https://www.ismrm.org/26m/>. The full text becomes freely available to the public on 13 May 2028. Only the public title, authors, and session information are cited here.

## Learning resources

Community Pulseq material. This repository is not course content.

- Pulseq news: <https://pulseq.github.io/news.html>
- ISMRM Virtual Meeting, 24–26 February 2026, *Vendor-Agnostic Pulse Sequence Programming with Pulseq II*: <https://www.ismrm.org/virtual_meetings/2026-02-24-UM/>. Materials: [pulseq/ISMRM-Virtual-Meeting--February-24-26-2026](https://github.com/pulseq/ISMRM-Virtual-Meeting--February-24-26-2026).

## Next increments (not in this demo)

- Full `qmt_spgr` (SledPikeRP/CW, Yarnykh, Ramani) voxel fitting ([Sled and Pike, JMR 2000](https://doi.org/10.1006/jmre.2000.2059))
- Full `mtv` segmentation + spline receive profile (`mtv_mrQ_Seg_kmeans_simple`)
- `qmt_sirfse` / `qmt_bssfp`, ihMT, spin-lock

## License

This repository is MIT (see `LICENSE`).

The MRzero-Core dependency (`MRzeroCore`) is AGPL-3.0: <https://github.com/MRsources/MRzero-Core>. Using or distributing that dependency follows its own license. The combined stack is not MIT.

Fitting routines are an independent Python reimplementation in the style of qMRLab (Karakuzu et al., JOSS 2020, [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343)). No qMRLab source was copied. Current upstream qMRLab is MIT; the citation remains required. No hMRI (GPL-2.0) or other GPL source is copied into this repository.
