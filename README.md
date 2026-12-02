# auto-qMRI demo

[![tests](https://github.com/zjgao-spin/auto-qMRI-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/zjgao-spin/auto-qMRI-Agent/actions/workflows/tests.yml)

## What this is

Educational digital-phantom demo of a Pulseq → simulation → qMRLab-style fitting loop. It is not a clinical diagnostic tool, and it is not in-vivo or scanner validation. Every number below is internal consistency on this phantom.

The loop is **pypulseq** sequences, a single-pool signal (MRzero on the circular disk, analytic spoiled GRE on the BrainWeb hero) plus a **Sled–Pike RP** two-pool model, and **qMRLab-style** fitting in Python. The maps are T1, T2, PD, MTR, MTsat, qMT, and MTV. Cite qMRLab. No qMRLab, hMRI, or other GPL source is copied. This repository is MIT; the MRzero-Core dependency is AGPL-3.0 (see [License](#license)).

The figures in [Demo](#demo) are BrainWeb subject 04, mid-axial **z = 182** (oval outline, lateral ventricles, basal ganglia). The circular WM / GM / CSF disk is the MRzero recovery-test path (`isochromat_sim`). That disk is not a brain. The [reconstruction](#reconstruction) section is Cartesian CG-SENSE on that disk and, separately, on this same BrainWeb slice. That section is not another quantitative map, and it does not call MRzero. The BrainWeb recon slice is a digital phantom, not in-vivo and not a patient. The [k-space filling](#k-space-filling) section is a separate MRzero-Core phase graph on the full processed 216×180 grid of that slice (voxel 1.0 mm, further downsample factor 1, no interpolation). Each WM, GM, or CSF channel above 0.01 is its own isochromat, and a mixed voxel is their sum. It is a digital phantom, not in-vivo and not a patient.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py --phantom brain   # BrainWeb slice (README figures)
python scripts/run_demo.py                   # circular 32×32 + MRzero VFA/T2
python scripts/run_recon_demo.py             # Cartesian CG-SENSE on the circular disk
python scripts/run_recon_demo.py --phantom brainweb --seed 42  # same path, BrainWeb hero slice
python scripts/run_kspace_process.py --seed 42  # centric k-space fill; pip install pillow
```

| Command | Phantom | VFA / MESE |
|---------|---------|------------|
| `--phantom brain` | BrainWeb slice `.npz` ([`data/brainweb/`](data/brainweb/README.md)) | analytic (slice too large for per-voxel MRzero) |
| default circular | 32×32 WM/GM/CSF disk | MRzero multi-TR spoiled GRE + spin-echo |

Outputs under `output/` include `sequences/*.seq`, `fitted_maps.npz` (T1, T2, PD, MTR, MTsat, MTV, qMT F, qMT kr), `figures/`, and `metrics.json` (NMAE / bias / R²).

## Demo

Committed figures come from `python scripts/run_demo.py --phantom brain --seed 42` (analytic VFA/T2; Sled–Pike RP MPM + qMT synthesis; R1f from VFA; `clamp_csf=false`; `--qmt-step 1`). Each comparison panel is **reference | fit | error**. These are internal-consistency checks on a digital phantom, not physical validation. The slice is the mid-axial BrainWeb hero (subject 04, **z = 182**).

The preview below plays those three committed figures in order: the pulse-sequence waveform, the method, then the results. It is an educational digital-phantom demo, not a clinical diagnostic tool, and not in-vivo or scanner validation. Each frame is the committed PNG, scaled to one canvas. Maps are not redrawn. Regenerate with `python scripts/make_demo_preview.py` (install Pillow first). The script reads only those three PNGs and does not refit.

![Educational digital-phantom preview: spoiled-GRE waveform, then the fitting method, then the BrainWeb results](docs/demo_outputs/demo_preview.gif)

**1. Pulse sequence (pypulseq spoiled GRE):**

![Sequence waveform](docs/demo_outputs/sequence_waveform.png)

**2. Method schematic (sequence → synthesis → fitting):**

![Method schematic](docs/demo_outputs/method_schematic.png)

**3. Results overview (maps + metrics from the same run):**

![BrainWeb demo overview](docs/demo_outputs/demo_overview.png)

Classic and qMT map grids: [`docs/demo_outputs/maps.png`](docs/demo_outputs/maps.png), [`docs/demo_outputs/qmt_maps.png`](docs/demo_outputs/qmt_maps.png). Exact values: [`docs/demo_outputs/metrics.json`](docs/demo_outputs/metrics.json).

Hero summary (seed 42), rounded from that JSON. The overview prints R² to four decimal places. MTsat R² is **0.9996** (JSON **0.999559**), not 1.000.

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

PD and MTV still disagree with the design array by about 0.007. [Limits](#limits) states what that residual is, why MTsat R² is not a perfect score, and the qMT kr floor. Hero `mtv_nontrivial` is true under the existing bounds (nmae ≤ 0.20 and |bias| ≤ 0.02). Those bounds were not loosened. The bias is not zero.

The circular **MRzero** run is supporting recovery testing. It does not replace these figures. Its maps are [`circular_maps.png`](docs/demo_outputs/circular_maps.png), [`circular_qmt_maps.png`](docs/demo_outputs/circular_qmt_maps.png), and [`circular_metrics.json`](docs/demo_outputs/circular_metrics.json). On that disk the same MTV comparison is nmae 0.162, bias +0.0094, R² 0.593, and `mtv_nontrivial` is true. Every CSF voxel there has one proton density, so the median and the mean match.

## Limits

- **Scope.** Educational digital-phantom demo. Not a clinical diagnostic tool, and not physical, in-vivo, or scanner validation. Every number below is internal consistency on this phantom.
- **Phantom.** Hero data are `data/brainweb/brainweb_subj04_slice182_sub2.npz` (anatomical axial, z = 182, in-plane subsample 2). `python scripts/run_demo.py` with no flag runs the circular 32×32 disk through MRzero. That path is for recovery checks. It does not replace the hero figures.
- **Hero VFA / T2.** Analytic Ernst spoiled GRE and a mono-exponential spin echo, because the slice is too large for per-voxel MRzero. The circular path runs MRzero `isochromat_sim`. The [k-space filling](#k-space-filling) section runs one MRzero-Core phase graph on the processed 216×180 slice (further downsample factor 1, voxel 1.0 mm, no interpolation). It does not replace the hero VFA/T2 fit.
- **What each metric is compared to.** T1, T2, PD, qMT F/kr, and MTV use phantom design maps. MTR and MTsat are scored against the two-pool design, with only partially correlated noise across contrasts. They are not a noiseless copy of the same simulated volumes. MTV is the phantom's `1 − PD` array after the shared CSF median (`csf_pd_scale`), not a noiseless rerun of `fit_mtv`. VFA noise on that fit is independent across voxels. A self-copy of the fit does not pass the MTV gate.
- **MTsat R².** `docs/demo_outputs/metrics.json` has **0.999559**. The overview prints R² to four decimal places, so that cell reads **0.9996**. Three decimal places would have printed 1.000. The JSON is not rounded. The value is high-SNR agreement with the two-pool design, not a perfect score.
- **qMT.** The reported fit is Sled–Pike RP `qmt_spgr`: 15 preparations (qMRLab offsets 443, 1088, 2732, 6862, 17235 Hz at 142° and 426°, plus 1000° at those offsets; pulse 10.2 ms, TR 25 ms, readout 7°). R1f is 1/T1 from the VFA fit, `clamp_csf=false`, `--qmt-step 1`. It is not a phenomenological MT-on/off scale.
- **Residual kr bias.** White-matter kr bias on the hero is about **+0.56 s⁻¹** (JSON bias `+0.556`). R1r is fixed equal to the VFA R1f. The phantom's white matter is R1r = 1 s⁻¹ and R1f = 0.9 s⁻¹, so that assumption leaves a positive floor. White-matter F and kr R² stay undefined: the reference is constant inside the mask and the fit is not exact. A few percent of CSF voxels still hit the F or kr bound. Those voxels set the kr error-map color scale. White matter and gray matter do not, and the CSF median of fitted F and kr stays near 0 without a clamp.
- **Coil gain.** The coil-gain panel in `qmt_maps.png` is systematically low. The estimate is a smooth of white-matter M0, and that M0 still carries proton density, so the fit sits below the true multiplicative coil. The error panel is negative across the slice.
- **MTV and the CSF scale.** The map is still the simplified `MTV = 1 − PD` step after CSF calibration (Mezer et al., 2013), not the full pipeline. The fit uses a k-means tissue split and a Gaussian smooth of white-matter M0. Design and fit both call `csf_pd_scale`, the median of the CSF sample. Mezer et al. set CSF water to 1 on ventricular CSF after partial volume is removed. This mask does not: a voxel is CSF when its CSF fraction exceeds 0.01 and it is not already white or gray matter. On this slice that sample is 2045 voxels. About 17% have PD below 0.95 and about 78% sit above 0.99. The median is 0.996 (the pure-CSF mode). The mean is 0.948, pulled down by the tail. The median is the robust location for this mask. It is not a claim that the 2013 paper names the median, and it was not chosen to shrink the error or to flip `mtv_nontrivial`. The fit finds CSF from its T1 threshold and does not read the design labels. On this slice those two masks differ by one voxel. The circular disk assigns PD 1 to every CSF voxel, so the median and the mean match and this choice does not move that comparison. The Mezer spline is not in this demo. White matter here is one T1, so an R1 slope inside WM is singular and is not fit. A WM-only smoothing spline did not reduce error against the design array. A two-tissue quadratic lowered that error on the circular disk and increased coil-shape error on this BrainWeb slice, so the Gaussian remains.
- **Residual PD / MTV bias after the shared median.** Hero PD bias is about **+0.007** (nmae 0.0128, R² 0.9932). Hero MTV bias is about **−0.007** (nmae 0.0231, R² 0.9886). The signs are opposite because MTV is `1 − PD`. They are not the same to the last digit: voxels whose design MTV is 0 are left out of the MTV ratio. `mtv_nontrivial` is true because nmae is under 0.20 and |bias| is under 0.02. The bias is still there. A same-seed check that divides M0 by the true coil and then applies this same median leaves PD bias about +0.0027 and MTV bias about −0.0026. That check is not a new coil model and it is not the number in `metrics.json`. Most of the hero residual is the Gaussian coil estimate. A smaller piece remains with the true coil (noise, the simplified `1 − PD` step, and the one-voxel mask difference).

## Where this demo sits

This repository is a thin Python end-to-end educational demo. It is not a replacement for qMRLab, Pulseq, pypulseq, or MRzero. hMRI, QUIT, and QSMxT are neighboring tools, not substitutes.

| Tool | Role | Relation to this repo |
|------|------|------------------------|
| [Pulseq](https://github.com/pulseq/pulseq) | Open `.seq` pulse-sequence standard | Demo sequences are written in that format. They have not been run on a scanner. |
| [pypulseq](https://github.com/pulseq/pypulseq) | Python package for Pulseq sequence design | Used to write the `.seq` files. |
| [MRzero-Core](https://github.com/MRsources/MRzero-Core) | Isochromat simulation of Pulseq sequences (AGPL-3.0) | Single-pool spoilt GRE and spin echo on the circular phantom (`isochromat_sim`). The BrainWeb hero VFA/T2 fit does not use it. The Cartesian CG-SENSE path does not call it. The [k-space filling](#k-space-filling) section does: `TissueDict.build` of partial-volume point isochromats, then one `compute_graph` + `execute_graph`, on the full processed 216×180 grid (voxel 1.0 mm, further downsample factor 1, no interpolation). MRzero does not model MT ([FAQ](https://mrsources.github.io/MRzero-Core/faq.html)). |
| [qMRLab](https://github.com/qMRLab/qMRLab) | Quantitative MRI simulation, fitting, and protocols | Python reimplementation of a few models, including Sled–Pike RP `qmt_spgr`. Not qMRLab's qMT toolbox, and no upstream source is copied. |
| [hMRI](https://github.com/hMRI-group/hMRI-toolbox) | SPM toolbox for MPM / MTsat | Neighboring tool. GPL-2.0 source is not copied. |
| [QUIT](https://github.com/spinicist/QUIT) | C++ quantitative MRI tools | Neighboring tool. |
| [QSMxT](https://github.com/QSMxT/QSMxT) | Quantitative susceptibility mapping pipeline | Neighboring tool. |

### BrainWeb data

- Portable slice: `data/brainweb/brainweb_subj04_slice182_sub2.npz` — anatomical **axial** plane, **z = 182** on the MRzero subject-04 volume (Z superior, about 0–361 at 0.5 mm). In-plane subsample 2 only. This is a mid-axial cut (lateral ventricles and basal ganglia), not the inferior posterior-fossa slice at z=90.
- Regenerate: see [`data/brainweb/README.md`](data/brainweb/README.md) and `scripts/export_brain_slice.py`. Full NIfTI volumes are not in git.
- Citations: [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) (Collins et al., *NeuroImage* 1998); [MRzero-Core](https://github.com/MRsources/MRzero-Core) (Loktyushin et al., MRM 2021); [pypulseq](https://github.com/pulseq/pypulseq) (Ravi et al., JOSS 2019).

## Pipeline (what is actually simulated)

1. **Sequences** — spoiled GRE (VFA, MPM) and spin-echo MESE blocks (`auto_qmri/sequences/`), written with pypulseq.
2. **VFA T1 + MESE T2** — On the circular phantom, MRzero `isochromat_sim(..., perfect_spoiling=True)` of a **multi-TR** spoiled GRE whose block lengths sum to the nominal TR (single isochromat; perfect spoiling already removes transverse magnetization), plus a spin-echo. `--phantom brain` and `--no-mrzero` use the analytic Ernst spoiled GRE and a mono-exponential SE. MRzero does not model MT ([FAQ](https://mrsources.github.io/MRzero-Core/faq.html)).
3. **MTR / MTsat** — Sled–Pike RP MPM flashes (`twopool.py`). Noise on PDw/T1w/MTon/MToff is **only partially correlated** (a shared factor plus an independent draw per contrast), so ratios do not cancel. Metrics compare the fits to **design** values of that two-pool model, not to a noiseless copy of the simulated volumes.
4. **qMT F, kr** — `spgr_srp_curve` + `qmt_spgr`, with **R1f = 1/T1 from the VFA fit**. CSF is fitted; it is not overwritten to F=kr=0. The acquisition is 15 preparations: qMRLab's five offsets (443, 1088, 2732, 6862, 17235 Hz) at 142° and 426°, plus a 1000° pulse at those same offsets (10.2 ms rectangular pulse, TR 25 ms, readout 7°). Two powers leave F and kr nearly collinear at the demo SNR, and kr is not identified; the third power is what separates them. Every masked voxel is fit (`--qmt-step 1`). A larger stride fits one voxel per tissue in each block and paints that tissue. Painting only the corner tissue of a block leaves about a quarter of BrainWeb white matter at F = kr = 0. R1r is fixed equal to R1f. BrainWeb WM uses R1r = 1 s⁻¹ and R1f = 0.9 s⁻¹, so kr keeps a residual bias of about +0.56 s⁻¹. Design R1f plus a CSF clamp exists only as `fit_qmt_spgr_map_ablation_design_r1_csf_clamp` and is not what the figures or recovery tests report.
5. **MTV and PD** — MTV in `metrics.json` is the fit versus the phantom design array (`MTV = 1 − PD` after `csf_pd_scale`, the CSF median, is set to 1), not a noiseless self-reference of the same fit. The fit uses that same median on the CSF voxels its T1 threshold finds. **PD** is that calibration of M0 versus phantom PD divided by the same median. On the MRzero path, M0 is first divided by the GRE T2 weight at the ADC (3.845 ms). A negative R² is a scale failure and is shown in the overview, not dropped. The coil-gain fit is systematically low, as described under [Limits](#limits).

## Fitting (`auto_qmri/qmrlab/`)

| Map | Model | Reference |
|-----|-------|-----------|
| T1, M0 | `vfa_t1` | Fram et al., 1987 |
| T2 | MESE log-fit | multi-echo SE |
| MTR | `mt_ratio` | semi-quantitative MTR |
| MTsat | `mt_sat` | Helms et al., MRM 2008 |
| MTV | `mtv` (simplified `1 − PD`, Gaussian WM coil, shared CSF median) | Mezer et al., Nat Med 2013; not the spline pipeline |
| qMT F, kr | `qmt_spgr` (SledPikeRP) | Sled & Pike, MRM 2001 |

## Reconstruction

This is not another quantitative map. It is Cartesian conjugate-gradient SENSE. The first result is the circular WM/GM/CSF disk (`build_brain_phantom`, 64×64). That disk is not a brain, and it is not the BrainWeb hero. The two dark spots in the disk figure are the disk's CSF compartments. At this flip and TR the long CSF T1 makes them dark. They are not ventricles in a brain. The [BrainWeb hero slice](#brainweb-hero-slice) below is a separate run on the digital phantom.

The figure is one run of `python scripts/run_recon_demo.py` (seed 42). It shows the pypulseq waveform, the method, and the results together. Regenerate with that command. The waveform draws four of the 32 played TRs, ky rows 0, 32, 16, and 62, so the DC line and both edges are visible. Consecutive early lines would have almost the same phase-encode area. The acquisition itself plays every even ky row.

![Cartesian CG-SENSE on the circular disk: spoiled-GRE waveform, method, and results](docs/demo_outputs/recon_cgsense_overview.png)

The sequence is a non-selective 2D Cartesian spoiled GRE (flip 20°, requested TR 15 ms). The played TR is 14.99 ms because the TR fill is floored to the gradient raster. The echo time in the contrast is 2.43 ms, measured from the RF center to the ADC sample nearest kx = 0. Four synthetic complex coil maps multiply an Ernst-weighted image, `PD * sin(alpha) * Ernst(Mz) * exp(-TE/T2)`, with the same Ernst factor as the analytic VFA path. k-space is the orthonormal DFT of those coil images (`norm="ortho"`, DC at the centre). Noise is circular complex Gaussian, independent across coils and samples, at k-space SNR 30 (`rms(|k|) / sigma`, with `sigma**2 = E[|noise|**2]`). Sampled rows are every second ky row (R = 2), including DC. This is not an MRzero isochromat simulation. There is no off-resonance, no decay during the readout, and no noise correlation between coils.

Both reconstructions use those synthetic sensitivities as known maps. The maps are not estimated from k-space.

- **Zero-filled Roemer.** Missing lines stay zero. Each coil image is the inverse DFT, then the Roemer combination. On this Cartesian grid that is the adjoint with a sum-|S|² intensity correction. It is not the gridded initial image in Pruessmann et al. 2001, because this sampling needs no gridding.
- **CG-SENSE.** Conjugate gradients solve EᴴE x = Eᴴ y with no Tikhonov term, no density compensation, and no preconditioner (Pruessmann et al., MRM 2001). The 1999 per-voxel SENSE unfold is not the code path.

NRMSE is the magnitude error inside the disk, divided by the noiseless object magnitude. The JSON is not rounded. The figure prints four decimal places.

| Reconstruction | NRMSE |
|----------------|-------|
| Fully sampled Roemer | 0.0085 |
| Zero-filled Roemer | 0.3327 |
| CG-SENSE | 0.0218 |

The JSON values are 0.008493088363597611, 0.3327131589371365, and 0.02183518797733361. CG-SENSE meets the residual tolerance in 32 iterations, relative residual 3.57×10⁻⁹ (JSON `3.57e-09`). The CG NRMSE is about 2.6 times the fully sampled noise. That gap is noise amplification from these coils on this disk. It is not an in-vivo g-factor. Zero-filling leaves the R = 2 aliasing.

At R = 3 with these coils and this noise, unregularized CG is semi-convergent. A stop at 40 iterations keeps the magnitude NRMSE below 0.2. The same normal equations at 200 iterations have an error above 1. No Tikhonov term was added to hold that case down. The figure is R = 2, where the tolerance is reached and the error stays put.

This reconstruction path does not call MRzero. The repository stays MIT; the MRzero-Core dependency stays AGPL-3.0.

This is an educational digital-phantom demo, not a clinical diagnostic tool, and not in-vivo or scanner validation. It is not a reproduction of Pruessmann et al., MRM 2001. It is not a reproduction of Maier et al., MRM 2021 (*CG-SENSE revisited*, the first ISMRM reproducibility challenge). That challenge reconstructed radial multi-coil in-vivo brain and heart data. Submissions differed on density compensation, Tikhonov regularization, and early stopping. This demo does not use that data, does not implement a NUFFT or gridding, and does not claim those error tables.

Exact record: [`docs/demo_outputs/recon_cgsense_metrics.json`](docs/demo_outputs/recon_cgsense_metrics.json).

### BrainWeb hero slice

The same Cartesian path also runs on the official BrainWeb hero geometry: subject 04, mid-axial **z = 182** (oval outline, lateral ventricles, basal ganglia). The object is `build_digital_brain_phantom` on `data/brainweb/brainweb_subj04_slice182_sub2.npz`, Ernst-weighted at the measured echo, with the same synthetic coil maps, k-space SNR 30, flip 20°, requested TR 15 ms, R = 2 sampling, zero-filled Roemer baseline, and unregularized CG-SENSE. The slice is a digital phantom. It is not in-vivo, and it is not a patient. It is not the circular disk.

The stored hero slice is **217×181** after the loader's anterior-up flip. That file is already an in-plane subsample 2 of the native 362×434×362 volume. The 0.5 mm spacing is the one documented in [`data/brainweb/README.md`](data/brainweb/README.md); the npz has no voxel-size field. Both stored lengths are odd. The trailing row and the trailing column are empty background, so they are dropped and the recon grid is **216×180**. Kept voxels are stored rows 0 through 215 and columns 0 through 179, copied with no interpolation. The further downsample factor is **1**. Voxel size on this grid is 1.0 mm. The field of view is 216 mm × 180 mm (JSON `fov_y_m` 0.216, `fov_x_m` 0.18). Magnitude NRMSE is inside the brain mask on this 216×180 processed grid. It is not a score on the native 0.5 mm volume, and it is not a score on the 217×181 stored slice. The qMRI hero figures stay on that stored slice. They are not redrawn here.

The npz `source` string names the export that wrote the file. This reconstruction does not import or call that package. It is not an MRzero isochromat simulation.

The figure is one run of `python scripts/run_recon_demo.py --phantom brainweb --seed 42`. It shows the pypulseq waveform, the method, and the results together. Regenerate with that command. The waveform draws four of the 108 played TRs, ky rows 0, 108, 54, and 214, so the DC line and both edges are visible. The acquisition plays every second ky row, including DC.

![Cartesian CG-SENSE on the processed BrainWeb slice: spoiled-GRE waveform, method, and results](docs/demo_outputs/recon_cgsense_brainweb_overview.png)

The played TR is 14.99 ms. The echo time is 2.47 ms. ADC samples sit `1.74e-05` cycles/m off the kx FFT bin (JSON `1.736304915311848e-05`), which is `3.13e-06` of a bin, and `5.84e-11` cycles/m off ky (JSON `5.837819117004983e-11`). That offset is gradient-raster rounding. The reconstruction uses the ideal orthonormal DFT, the same encoding as the disk. It does not grid these waveform samples.

| Reconstruction | NRMSE |
|----------------|-------|
| Fully sampled Roemer | 0.0085 |
| Zero-filled Roemer | 0.3468 |
| CG-SENSE | 0.0218 |

The JSON is not rounded. The figure prints four decimal places. The JSON values are 0.008464269998723996, 0.34683586309761816, and 0.021831810735084306. CG-SENSE meets the residual tolerance in 32 iterations, relative residual 4.98×10⁻⁹ (JSON `4.98e-09`). The CG NRMSE is about 2.6 times the fully sampled noise. That gap is noise amplification from these coils on this slice. It is not an in-vivo g-factor. Zero-filling leaves the R = 2 aliasing. No Tikhonov term was added.

There is no off-resonance, no decay during the readout, and no noise correlation between coils. Sensitivities are the known synthetic maps. They are not estimated from k-space.

This is an educational digital-phantom demo, not a clinical diagnostic tool, and not in-vivo or scanner validation. It is not a reproduction of Pruessmann et al., MRM 2001. It is not a reproduction of Maier et al., MRM 2021. The current path is only the Cartesian FFT case with known sensitivities.

Exact record: [`docs/demo_outputs/recon_cgsense_brainweb_metrics.json`](docs/demo_outputs/recon_cgsense_brainweb_metrics.json).

## Phantom parameters

Circular disk (`auto_qmri/phantom.py`): WM follows the qMRLab `qmt_spgr` starting vector `F=0.16`, `kr=30 s⁻¹`, `R1f=1 s⁻¹`, `R1r=1 s⁻¹`, `T2f=30 ms`. GM and CSF use labeled example compartment values. Every CSF voxel has PD 1, so the CSF median and the CSF mean are the same.

BrainWeb hero (`auto_qmri/brainweb_phantom.py`): WM `F=0.15`, `kr=25 s⁻¹`, `R1f=0.9 s⁻¹`, `R1r=1 s⁻¹`; GM `F=0.07`, `kr=16 s⁻¹`, `R1f=0.6 s⁻¹`, `R1r=1 s⁻¹`; CSF `F=0`, `kr=0`. The phantom MTV array is `1 − PD` after the shared CSF median. The reported MTV metric uses that array.

## K-space filling

This is not another quantitative map, and it is not the CG-SENSE path. It is one MRzero-Core spatial simulation of a centric Cartesian spoiled GRE on BrainWeb subject 04, mid-axial **z = 182**. The object is a digital phantom. It is not in-vivo, not a patient, not a patient-specific digital twin, and not a clinical diagnostic tool. The circular WM / GM / CSF disk is not this object. That disk is not a brain.

The stored hero slice is **217×181** after in-plane subsample 2. `processed_brainweb_phantom` drops the empty trailing row and column. That is the **216×180** grid used by the BrainWeb CG-SENSE section and by this section. The further downsample factor here is **1**. Every voxel of that grid is kept. Nothing is averaged, and there is no interpolation. Voxel size is 1.0 mm. The field of view is 216 mm × 180 mm (JSON `fov_y_m` 0.216, `fov_x_m` 0.18). The k-space and the IFFT are on this 216×180 processed grid. They are not the native 0.5 mm volume, and they are not images of the 217×181 stored slice. The qMRI hero figures stay on that stored slice.

The qMRI hero `build_digital_brain_phantom` still paints one T1 and one T2 onto the winning label. That paint is what the hero figures and the BrainWeb CG-SENSE object use, and those hero files are not changed here. This k-space object does not use that paint. Each stored WM, GM, or CSF channel above 0.01 is its own point isochromat. The cutoff is the same 0.01 the hero uses before it assigns a label. Proton density of an isochromat is the stored channel times 0.85 (WM), 0.80 (GM), or 1 (CSF), the same product the hero's proton-density sum uses. The stored channel already includes the MRzero 3T density (WM 0.7, GM 0.8, CSF 1). T1 and T2 are the hero constants: WM 1/0.9 s and 1/14 s, GM 1/0.6 s and 0.1 s, CSF 4 s and 1/3 s. MRzero-Core `TissueDict.build` concatenates the three maps. A voxel with more than one channel above 0.01 holds more than one isochromat at the same center, and the signal is their sum. That is partial volume of non-exchanging compartments. It is not `TissueDict.combine`, which averages T1 and T2 and which MRzero describes as no partial volume. The sum is the weighting the BrainWeb MRI simulator uses (Kwan, Evans, and Pike, IEEE TMI 1999). This demo is not a reproduction of that simulator.

On this grid there are **33412** isochromats: WM 11394, GM 13427, CSF 8591. 7300 voxels have one compartment, 11616 have two, and 960 have three. Six voxels have a stored channel above 0 and none above 0.01. They are not isochromats and they are not given an invented T1.

A voxel with only one channel above 0.01 still has that class's single T1 and single T2. BrainWeb subject 04 does not store a within-class relaxation map, and none was added. Of the WM isochromats, 4404 are the only compartment in their voxel. The proton-density coefficient of variation inside those voxels is `0.00791177712380886`. That spread is the stored fuzzy channel, not a T1 distribution. Single-compartment GM is 851 of 13427 GM isochromats (proton-density CV `0.05788568779826164`). The other GM isochromats share a voxel with white matter or CSF, which is why the cortical ribbon is not one gray level. Single-compartment CSF is 2045 voxels (proton-density CV `0.14354196190834045`). Ventricular CSF that is only the CSF channel is still one T1 and one T2.

Fat, muscle, skin, skull, vessels, glial matter, and connective tissue are not simulated. The committed npz has WM, GM, and CSF only. MRzero's 3T json also lists fat and vessels. Fat is omitted because its short T1 would set the 0-to-max window, and that json shifts fat by −440 Hz, which this on-grid IFFT does not model. No synthetic B0 or B1 map was added. F, kr, and R1r stay the painted hero constants and are not used. This path is not MT.

The sequence is a non-selective 2D Cartesian spoiled GRE (flip 30°, requested TR 15 ms, quadratic RF spoiling of 117°). The played TR is 14.99 ms (JSON `0.014990000000000146`) because the TR fill is floored to the gradient raster. The echo time is 2.45 ms (JSON `0.002447000000000088`), from the RF center to the ADC sample nearest kx = 0. Phase encoding is centric: ky = 0, +1, −1, +2, … and the last imaging line is ky = −108. Readout is x (columns, left-right). Phase encode is y (rows, anterior-up). After the readout and phase-encode rewinds, an unbalanced Gx spoiler of two full readout widths is not rewound. On this 1.0 mm grid that moment does not fit in 1.2 ms, so the lobe is the shortest trapezoid that can carry it, 1.81 ms (JSON `0.0018100000000000002`). The extra time comes out of the TR delay. The requested TR stays 15 ms. **Gz is not played.** There is no slice selection.

MRzero-Core **1.6.1** (AGPL-3.0) imports that same `.seq` (`backend="pulseq_rs"`, `exact_trajectories=True`, one on-resonance sample). The call is `TissueDict.build` of those point isochromats, then `compute_graph` + `execute_graph`. The RF in the `.seq` is a 200 µs block. MRzero treats that block as one instantaneous rotation and does not select a slice. Diffusion was set to 0. MRzero clamps D to 1e-6 in its 10^-3 mm^2/s units. B0 is 0. T2' is 10 s. There is no noise. Seed 42 is set on NumPy and PyTorch. The phase graph itself draws no noise. The prepass recorded no warnings. The committed run stored 140199 states.

**433** dummy TRs are the DC line (ky = 0), with an ADC. They are simulated and then discarded. They are not in the animation. A point isochromat has no width, so the crusher only adds a phase k·r. At the isocenter that phase is zero. MRzero still keeps transverse states past the phase-graph Nyquist frequency, and the point-isochromat dephasing factor is 1 at every k, so those states still emit. Residual transverse magnetization dies by T2 and by the quadratic RF spoil. It is not an instantaneous null. CSF T2 is about 0.33 s. 72 dummy TRs leave that echo moving. That is why this run uses 433.

The steady-state probe is a separate one-voxel run with the same block timings and ky = 0 on every TR. The voxel sits at the isocenter. PD, T1, and T2 are the medians of that winner-take-all label on the painted grid. The imaging object is the compartment list, not this one voxel. The window is the 216 imaging TRs after the 433 dummies. From the JSON, not rounded, the magnitude peak-to-peak divided by the mean, the phase peak-to-peak in degrees, and the ratio of the mean echo to `PD * sin(alpha) * (1-E1)/(1-E1*cos(alpha)) * exp(-TE/T2)` are: GM `6.537324679811718e-06`, `0.00039785850094631314`, `1.014281057623395`; WM `3.654632564575877e-06`, `0.00015709434228483588`, `1.0186747031059211`; CSF `0.001105338684283197`, `0.04444745182991028`, `0.9341944873573168`. Each of those echoes changes by less than 1% in magnitude and less than 1 degree in phase across the imaging train. The CSF ratio is not 1. The phase-graph steady state sits below that perfect-spoiling expression. T2 decay during the readout stays in the signal. The IFFT does not remove it. This is a single contrast. It is not MT, MTR, MTsat, or qMT, and it is not a quantitative fit.

The phase-graph Nyquist frequency is 1/(2 × voxel size). On this 1.0 mm grid that is the edge of the Cartesian k-space, 500 cycles/m. States past it are kept.

ADC samples of the imaging lines sit `6.60e-04` cycles/m off the kx FFT bin (JSON `0.0006595199876073821`), which is `1.19e-04` of a bin, and `4.00e-04` cycles/m off ky (JSON `0.0004000000258770342`), which is `8.64e-05` of a bin. kz during the ADC is 0. The reconstruction is `ifftshift(ifft2(fftshift(K)))` with `norm="backward"`. There is no roll. Image row 0 is anterior, the same orientation as the qMRI hero loader. k-space row 0 is ky = −Ny/2. The matrix is not smoothed, denoised, or interpolated after the IFFT.

Each GIF frame keeps the first n acquired lines in that order, zero-fills the rest, and uses one fixed window taken from the full acquisition. k-space is grayscale `log10|K|`, nearest-neighbour. The floor is the smallest non-zero magnitude of the full acquisition (JSON `0.0003921579918824136`). Unacquired lines stay on that floor. The image is grayscale magnitude, nearest-neighbour, from 0 to the full-recon maximum (JSON `0.02696334756910801`). Frames are not autoscaled. The waveform panel is `waveforms_and_times` of the `.seq` that was simulated: the last dummy TR, then ky = 0, +1, −1. It is not [`docs/demo_outputs/sequence_waveform.png`](docs/demo_outputs/sequence_waveform.png). That file is the qMRI hero sequence, and it plays a Gz.

Mean magnitude on this grid, from the JSON, not rounded: background `1.7984704988598388e-06`, GM `0.01856436511565041`, WM `0.024750936341553544`, CSF `0.011972349685230258`. CSF is lower than GM, and GM is lower than WM. The ventricles are darker than gray matter, and gray matter is darker than white matter. That ordering is the simulated steady state. It was not painted in afterwards. Inside the winner-take-all label the coefficient of variation is GM `0.12600435324041062`, WM `0.11276837090493758`, CSF `0.1435348329066584`. The 5th to 95th percentile of white matter is `0.020013430807739496` to `0.026853180211037397`. That spread is partial volume plus the fuzzy proton density. It is not a within-class T1 map. Deep white matter that is only the WM channel stays one relaxation.

The analytic perfect-spoiling map is the sum of the compartment echoes at the played TR and TE. It is a comparison and is not the committed image. Its means are background `0.0`, GM `0.018487540897221884`, WM `0.024331156929358826`, CSF `0.012817995403733302`. The magnitude NRMSE of the IFFT against that sum, inside the brain mask, is `0.021564405574932152`. The magnitude SHA-256 of the complex image is `b8226a79c503feae8fd47d8702277cfb68b410e6201f073ed391ea28e3627aaa`. The magnitude SHA-256 of the full k-space is `2a14a0c6f86a0633c228a26a7c6fa817cbf99f33a0de5241dc96d0ed19501744`.

Regenerate with `python scripts/run_kspace_process.py --seed 42`. Install Pillow first. Pillow is not in `requirements.txt`. Pillow 13.0.0 wrote the committed GIF. The `.seq` is written next to the figures and is gitignored. The run simulates every dummy TR on the 216×180 grid.

![Centric k-space filling on the BrainWeb digital phantom: waveform of the simulated sequence, log k-space, and the partial IFFT](docs/demo_outputs/kspace_process_brainweb.gif)

Key frames from the same run (1 line, then 27, 108, and 216 imaging lines):

![Key frames of the centric fill, with the pypulseq waveform of the simulated sequence](docs/demo_outputs/kspace_process_brainweb_keyframes.png)

Exact record: [`docs/demo_outputs/kspace_process_brainweb_metrics.json`](docs/demo_outputs/kspace_process_brainweb_metrics.json).

This is an educational digital-phantom demo. It is not a reproduction of a paper. The repository stays MIT. MRzero-Core stays AGPL-3.0.

## Tests

```bash
pip install pytest
pytest tests/ -q
```

`tests/test_simulation_honesty.py` checks MRzero recovery on the circular phantom (T1 in the analytic range, MTV against the design array), that qMT CSF F is low **without** a clamp, that a shared-scale self-copy of MTR does not pass the ratio gate, that a noiseless self-copy of MTV does not pass the MTV gate, that design and fit share the CSF median, and that an R² of 0.999559 is not printed as 1.000. White matter on both phantoms is one T1, so the Mezer R1 slope is rank 1. GitHub Actions runs `pytest tests/` on pushes to `main` and on pull requests into `main`. `pytest` is the check.

## How to cite

Cite this repository as educational software, using [`CITATION.cff`](CITATION.cff). That file is not a journal article and does not add a paper or DOI.

## Citations

- Pulseq: Layton KJ, Kroboth S, Jia F, et al. *Pulseq: A rapid and hardware-independent pulse sequence prototyping framework.* Magnetic Resonance in Medicine, 2017, 77(4):1544–1552. [doi:10.1002/mrm.26235](https://doi.org/10.1002/mrm.26235). Code: [pulseq/pulseq](https://github.com/pulseq/pulseq).
- PyPulseq: Ravi KS, Geethanath S, Vaughan JT. *PyPulseq: A Python Package for MRI Pulse Sequence Design.* Journal of Open Source Software, 2019, 4(42):1725. [doi:10.21105/joss.01725](https://doi.org/10.21105/joss.01725). Code: [pulseq/pypulseq](https://github.com/pulseq/pypulseq).
- MRzero: Loktyushin A, Herz K, Dang N, et al. *MRzero – Automated discovery of MRI sequences using supervised learning.* Magnetic Resonance in Medicine, 2021, 86(2):709–724. [doi:10.1002/mrm.28727](https://doi.org/10.1002/mrm.28727). Code: [MRsources/MRzero-Core](https://github.com/MRsources/MRzero-Core).
- BrainWeb: Collins et al., *NeuroImage* 1998. [brainweb.bic.mni.mcgill.ca](https://brainweb.bic.mni.mcgill.ca/). The k-space object weights each tissue by its fuzzy fraction and sums the compartment signals, which is the partial-volume step in Kwan RKS, Evans AC, Pike GB. *MRI simulation-based evaluation of image-processing and classification methods.* IEEE Transactions on Medical Imaging, 1999, 18(11):1085–1097. [doi:10.1109/42.816072](https://doi.org/10.1109/42.816072). This demo is not a reproduction of that simulator.
- qMRLab: Karakuzu A, Boudreau M, Duval T, et al. *qMRLab: Quantitative MRI analysis, under one umbrella.* Journal of Open Source Software, 2020, 5(53):2343. [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343). Code: [qMRLab/qMRLab](https://github.com/qMRLab/qMRLab). Style reimplementation only; no upstream source is copied. Upstream qMRLab is MIT; the citation remains required.
- qMT: Sled JG, Pike GB. *Quantitative imaging of magnetization transfer exchange and relaxation properties in vivo using MRI.* Magnetic Resonance in Medicine, 2001, 46(5):923–931. [doi:10.1002/mrm.1278](https://doi.org/10.1002/mrm.1278). Spoiled-GRE signal equation: Sled JG, Pike GB, Journal of Magnetic Resonance, 2000. [doi:10.1006/jmre.2000.2059](https://doi.org/10.1006/jmre.2000.2059).
- MTsat: Helms G, Dathe H, Kallenberg K, Dechent P. *High-resolution maps of magnetization transfer with inherent correction for RF inhomogeneity and T1 relaxation obtained from 3D FLASH MRI.* Magnetic Resonance in Medicine, 2008, 60(6):1396–1407. [doi:10.1002/mrm.21732](https://doi.org/10.1002/mrm.21732).
- MTV: Mezer A, et al. *Quantifying the local tissue volume and composition in individual brains with magnetic resonance imaging.* Nature Medicine, 2013, 19(12):1667–1672. [doi:10.1038/nm.3390](https://doi.org/10.1038/nm.3390). This demo uses the simplified `1 − PD` step, not the full pipeline.
- CG-SENSE: Pruessmann KP, Weiger M, Börnert P, Boesiger P. *Advances in sensitivity encoding with arbitrary k-space trajectories.* Magnetic Resonance in Medicine, 2001, 46(4):638–651. [doi:10.1002/mrm.1241](https://doi.org/10.1002/mrm.1241). The reconstruction section is the Cartesian FFT case with known sensitivities and no gridding. It is not a reproduction of the paper.
- CG-SENSE challenge: Maier O, et al. *CG-SENSE revisited: Results from the first ISMRM reproducibility challenge.* Magnetic Resonance in Medicine, 2021, 85(4):1821–1839. [doi:10.1002/mrm.28569](https://doi.org/10.1002/mrm.28569). Not run here. The challenge data are radial in-vivo brain and heart scans.
- Cartesian SENSE unfold, not the code path: Pruessmann KP, Weiger M, Scheidegger MB, Boesiger P. *SENSE: Sensitivity encoding for fast MRI.* Magnetic Resonance in Medicine, 1999, 42(5):952–962. [doi:10.1002/(SICI)1522-2594(199911)42:5<952::AID-MRM16>3.0.CO;2-S](https://doi.org/10.1002/(SICI)1522-2594(199911)42:5%3C952::AID-MRM16%3E3.0.CO;2-S).

## Related work from our group

These papers are from the same research group. **Neither method is implemented in this demo.** This repository does not contain pulsed spin-lock macromolecular proton fraction imaging, off-resonance extended-EPG modeling, or the experiments reported in those abstracts and papers. [June-phy/off-resonance-EPG-MT](https://github.com/June-phy/off-resonance-EPG-MT) is a separate repository and is not part of this project.

- Shan Q, Yu Z, Jiang B, Hou J, Shen Q, Chu WCW, Wong VWS, Chen W. *Quantitative macromolecular proton fraction imaging using pulsed spin-lock.* Magnetic Resonance in Medicine, 2025, 94(6):2492–2507. [doi:10.1002/mrm.70021](https://doi.org/10.1002/mrm.70021).
- Qianxue Shan, Vincent Wong, Ziqiang Yu, Zijian GAO, Qiuyi Shen, Chun Liu, Queenie Chan, Winnie Chu, Weitian Chen. *Pulsed Off-Resonance MT with Intrinsic Blood Suppression: Modeling with an Extended EPG Framework and Experimental Results.* ISMRM & ISMRT Annual Meeting, Cape Town, 9–14 May 2026. Abstract 569-06-005, digital poster, session Magnetization Transfer and Relaxometry (Wednesday 13 May 2026, 16:55–17:50, digital posters row J). Public page: <https://echo.ismrm.org/abstracts/view/f94dacda-c309-4b52-bbe3-99373e5f3fa8>. Session: <https://echo.ismrm.org/program/ISMRM2026/at-a-glance/session/812>. Meeting: <https://www.ismrm.org/26m/>. The full text becomes freely available to the public on 13 May 2028. Only the public title, authors, and session information are cited here.

## Learning resources

Community Pulseq material. This repository is not course content.

- Pulseq news: <https://pulseq.github.io/news.html>
- ISMRM Virtual Meeting, 24–26 February 2026, *Vendor-Agnostic Pulse Sequence Programming with Pulseq II*: <https://www.ismrm.org/virtual_meetings/2026-02-24-UM/>. Materials: [pulseq/ISMRM-Virtual-Meeting--February-24-26-2026](https://github.com/pulseq/ISMRM-Virtual-Meeting--February-24-26-2026).

## Next increments (not in this demo)

Reported qMT is the Sled–Pike RP `qmt_spgr` voxel fit above. Cartesian R = 2 CG-SENSE with known synthetic sensitivities is the [reconstruction](#reconstruction) section, on the circular disk and on the processed BrainWeb hero slice (216×180 even crop of the 217×181 stored slice; further downsample factor 1). The [k-space filling](#k-space-filling) section is in this demo: one MRzero-Core phase graph of partial-volume WM/GM/CSF isochromats on that same 216×180 processed grid (further downsample factor 1, voxel 1.0 mm, no interpolation). A single-channel voxel on that grid is still one T1. Still not in this demo:

- Continuous-wave, Ramani, `qmt_sirfse`, `qmt_bssfp`, ihMT, and spin-lock. A Yarnykh option exists in the fitter and is not the reported path.
- The Mezer spline receive profile (`mtv_mrQ` spline B1−). White matter here is a single T1, so an R1 regression inside WM is singular. A WM-only smoothing spline did not reduce design-referenced MTV error relative to the Gaussian smooth of white-matter M0, and that smooth still runs low. A two-tissue quadratic improved the circular disk and increased coil-shape error on the BrainWeb slice, so it is not used.
- Radial and spiral CG-SENSE, gridding, density compensation, Tikhonov regularization, sensitivity estimation, and the Maier et al. 2021 radial in-vivo challenge data.

## License

This repository is MIT (see `LICENSE`).

The MRzero-Core dependency (`MRzeroCore`) is AGPL-3.0: <https://github.com/MRsources/MRzero-Core>. Using or distributing that dependency follows its own license. The combined stack is not MIT.

Fitting routines are an independent Python reimplementation in the style of qMRLab (Karakuzu et al., JOSS 2020, [doi:10.21105/joss.02343](https://doi.org/10.21105/joss.02343)). No qMRLab source was copied. Current upstream qMRLab is MIT; the citation remains required. No hMRI (GPL-2.0) or other GPL source is copied into this repository.
