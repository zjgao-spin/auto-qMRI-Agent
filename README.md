# auto-qMRI demo

[![tests](https://github.com/zjgao-spin/auto-qMRI-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/zjgao-spin/auto-qMRI-Agent/actions/workflows/tests.yml)

Educational digital-phantom demo of a Pulseq → simulation → qMRLab-style fitting loop. It is not a clinical diagnostic tool, and it is not in-vivo or scanner validation.

The Demo figures are BrainWeb subject 04, mid-axial **z = 182**. Official quantitative maps are fitted to a non-exchanging multi-compartment signal sum on that slice, not to winner-take-all paint, not to the circular disk, and not to a redraw of the k-space path. Single-compartment voxels keep the original class parameters, so deep white matter and ventricular CSF that are only one channel stay uniform in T1 and T2. At mixed boundaries the fitted values are effective parameters, not a new tissue class and not invented intra-tissue texture. Sequences are written with **pypulseq**. Hero VFA / T2 uses an analytic spoiled-GRE and spin-echo signal plus a **Sled–Pike RP** two-pool model. Fitting is **qMRLab-style** Python (T1, T2, PD, MTR, MTsat, qMT, and MTV). Cite qMRLab. No qMRLab, hMRI, or other GPL source is copied. This repository is MIT; the MRzero-Core dependency is AGPL-3.0 (see [License](#license)).

## Demo

Committed figures come from `python scripts/run_demo.py --phantom brain --seed 42` (analytic VFA/T2; Sled–Pike RP MPM + qMT synthesis; R1f from VFA; `clamp_csf=false`; `--qmt-step 1`). Each map row is **reference | fit | error**. Truth and error for T1, T2, MTR, MTsat, and qMT F/kr use single-compartment voxels only; mixed voxels are left blank there and must not be read as recovery error or fit failure. Official qMT nmae in the table still reports single-compartment white matter only. PD and MTV truth and error use the full brain mask. The fit column is always on brain voxels. These are internal-consistency checks on a digital phantom, not physical validation. The slice is the mid-axial BrainWeb hero (subject 04, **z = 182**). Non-exchanging multi-compartment mixing is a model assumption. Intermediate values at tissue boundaries are effective parameters, not a new tissue class and not invented intra-tissue texture. Deep white matter and ventricular CSF that are only one channel remain uniform in T1 and T2. Bright ventricles on the T1 and T2 maps follow the design values (CSF T1 = 4.0 s, T2 ≈ 0.33 s), the opposite of T1-weighted anatomy, not a fit failure.

The preview below plays the pulse-sequence waveform, the method, and the results in that order. It is an educational digital-phantom demo, not a clinical diagnostic tool, and not in-vivo or scanner validation. Each frame is the committed PNG, scaled to one canvas. Maps are not redrawn. Regenerate with `python scripts/make_demo_preview.py` (install Pillow first). The script reads only those three PNGs and does not refit.

![Educational digital-phantom preview: spoiled-GRE waveform, then the fitting method, then the BrainWeb results](docs/demo_outputs/demo_preview.gif)

Still frames from the same run (not repeated below): [`sequence_waveform.png`](docs/demo_outputs/sequence_waveform.png), [`method_schematic.png`](docs/demo_outputs/method_schematic.png), [`demo_overview.png`](docs/demo_outputs/demo_overview.png). Map grids: [`maps.png`](docs/demo_outputs/maps.png), [`qmt_maps.png`](docs/demo_outputs/qmt_maps.png). Exact values: [`metrics.json`](docs/demo_outputs/metrics.json).

The same run as a signal-and-model walkthrough: [`fitting_walkthrough.gif`](docs/demo_outputs/fitting_walkthrough.gif) ([keyframes](docs/demo_outputs/fitting_walkthrough_keyframes.png)). The committed GIF is still the unreplaced official asset. Measured points are the mean non-exchanging multi-compartment signal in three locked tissue ROIs (white matter, gray matter, and CSF) on winner-take-all labels, then the model curve is fitted to each mean curve; not an optimizer trace. The ROIs do not overlap. On the stored 217×181 hero slice they are radius-4 disks of 49 voxels each with centers WM (row 67, col 111), GM (57, 45), and CSF (91, 85). WM has 44 single-compartment and 5 mixed (with GM) voxels; GM has 4 single-compartment and 45 mixed (with CSF); CSF is 49/49 single-compartment. At the CSF ROI (isolated seed-42 compartment-sum run), fitted F is 0.00085, near the lower bound of 0.0001, so kr is weakly constrained (fit 0.16 /s; design kr 0 /s).

![Signal and model walkthrough at the white-matter, gray-matter, and CSF ROIs](docs/demo_outputs/fitting_walkthrough.gif)

Hero summary (seed 42), rounded from that JSON. The table and the printed R² cells below are still the committed official record in [`metrics.json`](docs/demo_outputs/metrics.json) (unreplaced hero assets). They are not yet updated to the non-exchanging compartment-sum forward model. When those assets are replaced, the table and the sentences that quote it will be updated together from the new JSON and must not keep “about 0.007” as a result of the new object. The overview prints R² to four decimal places. MTsat R² is **0.9996** (JSON **0.999559**), not 1.000.

| Map | nmae | bias | R² |
|-----|------|------|-----|
| T1 | 0.0090 | +0.00035 s | 0.9980 |
| T2 | 0.0110 | +9.3×10⁻⁵ s | 0.9904 |
| PD | 0.0128 | +0.0070 | 0.9932 |
| MTR | 0.0059 | −0.00088 | 0.9975 |
| MTsat | 0.0077 | +1.9×10⁻⁵ | 0.9996 |
| MTV | 0.0231 | −0.0071 | 0.9886 |
| qMT F (WM) | 0.0233 | −0.0023 | undefined |
| qMT kr (WM) | 0.0518 | +0.556 s⁻¹ | undefined |

PD and MTV still disagree with the design array by about 0.007 in that unreplaced JSON. [Limits](docs/limits.md) states what that residual is, why MTsat R² is not a perfect score, and the qMT kr floor. That “about 0.007” line is not a result of the new forward object. Hero `mtv_nontrivial` is true under the existing bounds (nmae ≤ 0.20 and |bias| ≤ 0.02). Those bounds were not loosened. The bias is not zero.

The circular **MRzero** run is supporting recovery testing. It does not replace these figures. Its maps are [`circular_maps.png`](docs/demo_outputs/circular_maps.png), [`circular_qmt_maps.png`](docs/demo_outputs/circular_qmt_maps.png), and [`circular_metrics.json`](docs/demo_outputs/circular_metrics.json). On that disk the same MTV comparison is nmae 0.162, bias +0.0094, R² 0.593, and `mtv_nontrivial` is true. Every CSF voxel there has one proton density, so the median and the mean match.

Cartesian CG-SENSE (circular disk and this BrainWeb slice) and the k-space filling path are documented under [Reconstruction](docs/reconstruction.md) and [K-space filling](docs/kspace-filling.md). They are not additional quantitative maps.

## Limits

- **Scope.** Educational digital-phantom demo. Not a clinical diagnostic tool, and not physical, in-vivo, or scanner validation. Every number below is internal consistency on this phantom.
- **Phantom.** Hero data are `data/brainweb/brainweb_subj04_slice182_sub2.npz` (anatomical axial, z = 182, in-plane subsample 2). `python scripts/run_demo.py` with no flag runs the circular 32×32 disk through MRzero. That path is for recovery checks. It does not replace the hero figures. That disk is not a brain, and it is not the source of the quantitative hero maps.
- **Partial volume.** Official signals use a non-exchanging multi-compartment sum, not winner-take-all paint. Winner-take-all paint is still used for display, ROI rules, and locked recon paths, and is not the forward model for the official quantitative signals. Single-compartment voxels keep the original class parameters. Fitted values at mixed boundaries are effective parameters, not a new tissue class. See [Limits](docs/limits.md).
- **Hero VFA / T2.** Analytic Ernst spoiled GRE and a mono-exponential spin echo, because the slice is too large for per-voxel MRzero. The circular path runs MRzero `isochromat_sim`. The [k-space filling](docs/kspace-filling.md) section runs one MRzero-Core phase graph on the processed 216×180 slice (further downsample factor 1, voxel 1.0 mm, no interpolation). It does not replace the hero VFA/T2 fit.
- **MTsat R² and residual kr.** The overview prints MTsat R² as **0.9996** (JSON **0.999559**), not 1.000. Those MTsat figures are still the unreplaced official record in `docs/demo_outputs/metrics.json`, not results of the new forward model. White-matter kr bias is about **+0.56 s⁻¹** because R1r is fixed equal to the VFA R1f. At the CSF ROI on the compartment-sum run (same locked geometry as the walkthrough), fitted F is 0.00085, near the lower bound of 0.0001, so kr is weakly constrained (fit 0.16 /s; design kr 0 /s).
- **PD / MTV.** Hero PD and MTV still disagree with the design array by about 0.007 in the committed `docs/demo_outputs/metrics.json` (unreplaced hero assets). Those figures are not results of the new compartment-sum forward model. The bias is not zero.

The full limits, including what each metric is compared to, the qMT protocol, coil gain, and the CSF-median MTV scale, are in [Limits](docs/limits.md).

## K-space filling

The animation below is a separate path: the waveform of the simulated sequence, log k-space, and the partial IFFT, from one MRzero-Core phase-graph run on the processed 216×180 BrainWeb grid. It is not the source of the quantitative maps, not the CG-SENSE path, and not the circular disk. It is an educational digital-phantom demo, not in-vivo, and not a clinical diagnostic tool. The record and the long description are in [K-space filling](docs/kspace-filling.md).

![Centric k-space filling on the BrainWeb digital phantom: waveform of the simulated sequence, log k-space, and the partial IFFT](docs/demo_outputs/kspace_process_brainweb.gif)

Key frames: [`kspace_process_brainweb_keyframes.png`](docs/demo_outputs/kspace_process_brainweb_keyframes.png).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py --phantom brain   # BrainWeb slice (README figures)
python scripts/run_demo.py                   # circular 32×32 + MRzero VFA/T2
python scripts/run_recon_demo.py             # Cartesian CG-SENSE on the circular disk
python scripts/run_recon_demo.py --phantom brainweb --seed 42  # same path, BrainWeb hero slice
python scripts/run_kspace_process.py --seed 42  # centric k-space fill; pip install pillow
pip install pytest && pytest tests/ -q
```

| Command | Phantom | VFA / MESE |
|---------|---------|------------|
| `--phantom brain` | BrainWeb slice `.npz` ([`data/brainweb/`](data/brainweb/README.md)) | analytic (slice too large for per-voxel MRzero) |
| default circular | 32×32 WM/GM/CSF disk | MRzero multi-TR spoiled GRE + spin-echo |

Outputs under `output/` include `sequences/*.seq`, `fitted_maps.npz` (T1, T2, PD, MTR, MTsat, MTV, qMT F, qMT kr), `figures/`, and `metrics.json` (NMAE / bias / R²). Honesty checks and the test list are in [Tests](docs/tests.md).

## Documentation

- [Reconstruction](docs/reconstruction.md) — Cartesian CG-SENSE on the circular disk and on this BrainWeb slice
- [K-space filling](docs/kspace-filling.md) — MRzero-Core phase graph on the processed 216×180 grid
- [Where this demo sits](docs/where-this-demo-sits.md)
- [Pipeline](docs/pipeline.md)
- [Fitting](docs/fitting.md)
- [Phantom parameters](docs/phantom-parameters.md)
- [Limits](docs/limits.md)
- [Tests](docs/tests.md)
- [Next increments](docs/next-increments.md)
- [Learning resources](docs/learning-resources.md)
- [Related work](docs/related-work.md)
- [Citations](docs/citations.md)

## How to cite

Cite this repository as educational software, using [`CITATION.cff`](CITATION.cff). That file is not a journal article and does not add a paper or DOI.

## License

This repository is MIT (see `LICENSE`).

The MRzero-Core dependency (`MRzeroCore`) is AGPL-3.0: <https://github.com/MRsources/MRzero-Core>. Using or distributing that dependency follows its own license. The combined stack is not MIT.

Fitting routines are an independent Python reimplementation in the style of qMRLab (Karakuzu et al., JOSS 2020, [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343)). No qMRLab source was copied. Current upstream qMRLab is MIT; the citation remains required. No hMRI (GPL-2.0) or other GPL source is copied into this repository.
