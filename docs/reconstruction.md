## Reconstruction

This is not another quantitative map. It is Cartesian conjugate-gradient SENSE. The first result is the circular WM/GM/CSF disk (`build_brain_phantom`, 64×64). That disk is not a brain, and it is not the BrainWeb hero. The two dark spots are the disk's CSF compartments: at this flip and TR the long CSF T1 makes them dark. They are not ventricles in a brain. The [BrainWeb hero slice](#brainweb-hero-slice) below is a separate run on the digital phantom. [Radial sampling](#radial-sampling-on-the-same-brainweb-slice) uses that same BrainWeb object and does not replace the Cartesian records. The [unofficial RRSG radial brain](#unofficial-rrsg-radial-brain) file is a second test object with no ground truth. It does not replace the BrainWeb phantom or these records.

The figure is one run of `python scripts/run_recon_demo.py` (seed 42). It shows the pypulseq waveform, the method, and the results together. The waveform draws four of the 32 played TRs (ky rows 0, 32, 16, and 62).

![Cartesian CG-SENSE on the circular disk: spoiled-GRE waveform, method, and results](demo_outputs/recon_cgsense_overview.png)

Path: `docs/demo_outputs/recon_cgsense_overview.png`.

The sequence is a non-selective 2D Cartesian spoiled GRE (flip 20°, requested TR 15 ms; played TR 14.99 ms; echo time 2.43 ms). Four synthetic coil maps multiply an Ernst-weighted image. k-space is the orthonormal DFT of those coil images. Noise is circular complex Gaussian, independent across coils and samples, at k-space SNR 30. Sampled rows are every second ky row (R = 2), including DC. This is not an MRzero isochromat simulation. There is no off-resonance, no decay during the readout, and no noise correlation between coils. Sensitivities are the known synthetic maps; they are not estimated from k-space.

- **Zero-filled Roemer.** Missing lines stay zero. Each coil image is the inverse DFT, then the Roemer combination (the adjoint with a sum-|S|² intensity correction). This sampling needs no gridding.
- **CG-SENSE.** Conjugate gradients solve EᴴE x = Eᴴ y with no Tikhonov term, no density compensation, and no preconditioner (Pruessmann et al., MRM 2001). The 1999 per-voxel SENSE unfold is not the code path.

NRMSE is the magnitude error inside the disk, divided by the noiseless object magnitude. The JSON is not rounded. The figure prints four decimal places.

| Reconstruction | NRMSE |
|----------------|-------|
| Fully sampled Roemer | 0.0085 |
| Zero-filled Roemer | 0.3327 |
| CG-SENSE | 0.0218 |

The JSON values are 0.008493088363597611, 0.3327131589371365, and 0.02183518797733361. CG-SENSE meets the residual tolerance in 32 iterations, relative residual 3.57×10⁻⁹ (JSON `3.57e-09`). The CG NRMSE is about 2.6 times the fully sampled noise. That gap is noise amplification from these coils on this disk. It is not an in-vivo g-factor. Zero-filling leaves the R = 2 aliasing. At R = 3 with these coils on this circular disk, unregularized CG is semi-convergent; the figure is R = 2, where the tolerance is reached. That R = 3 record is not a measurement on the BrainWeb 216×180 grid.

This path does not call MRzero. It is an educational digital-phantom demo, not a clinical diagnostic tool, and not in-vivo or scanner validation. It is not a reproduction of Pruessmann et al., MRM 2001. It is not a reproduction of Maier et al., MRM 2021 (radial in-vivo challenge data). Exact record: [`docs/demo_outputs/recon_cgsense_metrics.json`](demo_outputs/recon_cgsense_metrics.json).

### BrainWeb hero slice

The same Cartesian path also runs on the official BrainWeb hero geometry: subject 04, mid-axial **z = 182**. The object is `build_digital_brain_phantom` on `data/brainweb/brainweb_subj04_slice182_sub2.npz`, Ernst-weighted at the measured echo, with the same synthetic coil maps, k-space SNR 30, flip 20°, requested TR 15 ms, R = 2 sampling, zero-filled Roemer baseline, and unregularized CG-SENSE. The slice is a digital phantom. It is not in-vivo, not a patient, and not the circular disk.

The stored hero slice is **217×181** after the loader's anterior-up flip (already an in-plane subsample 2). The trailing empty row and column are dropped, so the recon grid is **216×180**, copied with no interpolation. The further downsample factor is **1**. Voxel size is 1.0 mm. FOV is 216 mm × 180 mm. Magnitude NRMSE is inside the brain mask on this processed grid. The qMRI hero figures stay on the stored 217×181 slice and are not redrawn here. This is not an MRzero isochromat simulation.

The figure is one run of `python scripts/run_recon_demo.py --phantom brainweb --seed 42`. It shows the pypulseq waveform, the method, and the results together. The waveform draws four of the 108 played TRs (ky rows 0, 108, 54, and 214).

![Cartesian CG-SENSE on the processed BrainWeb slice: spoiled-GRE waveform, method, and results](demo_outputs/recon_cgsense_brainweb_overview.png)

Path: `docs/demo_outputs/recon_cgsense_brainweb_overview.png`.

The played TR is 14.99 ms. The echo time is 2.47 ms. ADC samples sit `1.74e-05` cycles/m off the kx FFT bin (JSON `1.736304915311848e-05`), which is `3.13e-06` of a bin, and `5.84e-11` cycles/m off ky (JSON `5.837819117004983e-11`). That offset is gradient-raster rounding. The reconstruction uses the ideal orthonormal DFT, the same encoding as the disk. It does not grid the waveform samples.

| Reconstruction | NRMSE |
|----------------|-------|
| Fully sampled Roemer | 0.0085 |
| Zero-filled Roemer | 0.3468 |
| CG-SENSE | 0.0218 |

The JSON values are 0.008464269998723996, 0.34683586309761816, and 0.021831810735084306. CG-SENSE meets the residual tolerance in 32 iterations, relative residual 4.98×10⁻⁹ (JSON `4.98e-09`). The CG NRMSE is about 2.6 times the fully sampled noise on this slice. It is not an in-vivo g-factor. Zero-filling leaves the R = 2 aliasing. No Tikhonov term was added. Sensitivities are the known synthetic maps.

This is an educational digital-phantom demo, not a clinical diagnostic tool, and not in-vivo or scanner validation. It is not a reproduction of Pruessmann et al., MRM 2001. It is not a reproduction of Maier et al., MRM 2021. The current path is only the Cartesian FFT case with known sensitivities. Exact record: [`docs/demo_outputs/recon_cgsense_brainweb_metrics.json`](demo_outputs/recon_cgsense_brainweb_metrics.json).

### Identity Tikhonov on the same BrainWeb slice

Later reconstruction increments cite [`partial-volume-freeze.md`](partial-volume-freeze.md) first (SHA-256 `1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9`). This section does not change that freeze. Official quantitative maps, scoring rules, recovery gates, and official nmae stay as in that note and on current `main`. Recon magnitude NRMSE below is not official qMRI nmae.

The comparison uses the unregularized acquisition above: one noise draw, seed 42, R = 2, k-space SNR 30, known synthetic sensitivities, orthonormal DFT, winner-take-all Ernst-weighted object. `cg_sense` then solves (EᴴE + λ I) x = Eᴴ y on that same undersampled array. λ = 0 is the unregularized path. The normal equation is the identity-Tikhonov form in Maier et al., MRM 2021 ([doi:10.1002/mrm.28569](https://doi.org/10.1002/mrm.28569)), Equation (3). Using that form is not a reproduction of the paper.

Agreed mismatches, also stored in the JSON:

- This comparison is still Cartesian, not radial.
- Sensitivities are known synthetic maps, not estimated.
- The object is a digital phantom with ground truth, not the no-ground-truth in-vivo challenge data in Maier et al., MRM 2021.
- Locked recon is still winner-take-all paint from build_digital_brain_phantom, not the official quantitative mixed-compartment non-exchange sum.
- No density-compensation weights are applied. Do not describe this Cartesian line mask as having reproduced Maier et al.'s DCF.
- This is not a reproduction of Pruessmann et al., MRM 2001.
- This is not a reproduction of Maier et al., MRM 2021.
- Choosing λ on the phantom NRMSE grid is not a reproduction of Maier et al., MRM 2021.
- Choosing the residual tolerance as the stopping rule is not a reproduction of Maier et al., MRM 2021.

R = 3 unregularized semi-convergence is documented only in the circular-disk section above. That disk record has not been measured on this BrainWeb 216×180 grid. This comparison is R = 2.

**λ.** The grid is 1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4, 8e-4, 9e-4, 1e-3. The chosen value is the grid point with the smallest magnitude NRMSE inside the brain mask against the known Ernst-weighted object. A tie would keep the smaller λ. There is no tie. The chosen λ is **5e-4** (JSON `0.0005`). That choice uses the phantom ground truth. It is not a no-ground-truth rule.

**Stopping rule.** Stop when ||Eᴴ y − (EᴴE + λ I) x|| / ||Eᴴ y|| falls below 1e-8, or at 80 iterations. The unregularized path uses the same rule with λ = 0. Both paths hit that tolerance.

| Path | λ | Iterations | Relative residual | Recon NRMSE |
|------|---|------------|-------------------|-------------|
| Unregularized | 0 | 32 | 4.98×10⁻⁹ | 0.021831810735084306 |
| Tikhonov | 5e-4 | 32 | 4.65×10⁻⁹ | 0.021778424124173714 |

The JSON residuals are `4.975770807053076e-09` and `4.647957202629079e-09`. Both `hit_tolerance` values are true. The recon NRMSE difference is `5.3386610910591964e-05`. Printed to four decimal places, both are 0.0218. Fully sampled Roemer NRMSE on this slice remains 0.008464269998723996, so both paths stay about 2.6 times that fully sampled noise. The Tikhonov term does not close that gap.

The unrounded recon-NRMSE digits in the table are the recorded run. They are not a cross-runner identity. Both paths have hit the residual tolerance, so another x86-64 kernel moves only the last bits. One GitHub-hosted recompute of this same tree produced an unregularized recon NRMSE of 0.021831810735084296. The absolute gap from the recorded 0.021831810735084306 is 1e-17. Fresh recon NRMSE is compared with the record at an absolute tolerance of 1e-12. A residual whose absolute value is below 1e-6 is compared at 1e-18. That recompute passes both. Printed to four decimal places, the recorded unregularized value and that recompute are both 0.0218. The recorded digits are not replaced by the recompute. The Cartesian JSON and PNG stay the bytes of the recorded run.

Data residual ||E x − y|| is 0.10190688127949664 unregularized and 0.10196875625114812 at λ = 5e-4. For white complex noise and a full-column-rank encoding, the expected least-squares residual is σ √(N − n). Here σ is 0.0005168408284138458, N is 77760 sampled coil samples, n is 38880 pixels, and that product is 0.10191073693029133. The unregularized residual already matches it. This is why a larger λ is not indicated. It is not how λ was chosen.

![Identity Tikhonov compared with unregularized Cartesian CG-SENSE on the BrainWeb 216×180 slice](demo_outputs/recon_cgsense_brainweb_tikhonov.png)

Path: `docs/demo_outputs/recon_cgsense_brainweb_tikhonov.png`. The left panel is the grid, in absolute recon NRMSE. The right panel is the relative normal-equation residual versus iteration for both paths, including the zero image at iteration 0. The two residual curves overlie at this scale. Both magnitude-NRMSE histories are in the JSON under `nrmse_magnitude_history`. Exact record: [`docs/demo_outputs/recon_cgsense_brainweb_tikhonov.json`](demo_outputs/recon_cgsense_brainweb_tikhonov.json).

### Radial sampling on the same BrainWeb slice

This section cites [`partial-volume-freeze.md`](partial-volume-freeze.md) first (SHA-256 `1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9`). It does not change that freeze. Official quantitative maps, scoring rules, recovery gates, and official nmae stay as in that note and on current `main`. Recon magnitude NRMSE below is not official qMRI nmae.

The object is the Cartesian BrainWeb Ernst image: subject 04, mid-axial z = 182, winner-take-all paint from `build_digital_brain_phantom`. The stored slice is 217×181. The processed grid is 216×180. Voxel size is 1.0 mm. The echo time in that image is the Cartesian path's echo time, JSON `0.0024671111111111113` (2.47 ms). The radial waveform's own echo time is JSON `0.0024659259259259257` (also 2.47 ms when printed to two decimal places). The difference is `1.1851851851856637e-06` seconds. The object was not rebuilt at the radial echo time, so the comparison is the trajectory. Known synthetic coil maps, seed 42. `sigma` is the Cartesian fully sampled multi-coil value at k-space SNR 30, JSON `0.0005168408284138458`. The radial samples do not recompute it.

The figure is one run of `python scripts/run_recon_demo.py --phantom brainweb-radial --seed 42`.

![Golden-angle radial sampling on the processed BrainWeb slice, compared with the existing Cartesian records](demo_outputs/recon_radial_brainweb.png)

Path: `docs/demo_outputs/recon_radial_brainweb.png`. Exact record: [`docs/demo_outputs/recon_radial_brainweb.json`](demo_outputs/recon_radial_brainweb.json).

**Trajectory.** Ninety spokes, 216 samples each, 19440 complex samples per coil. That is the Cartesian R = 2 count (108 phase encodes × 180 readout samples). The readout length is the even image height, and the spoke count is the sample count divided by 216. The spoke count was set by matching the Cartesian R = 2 sample count. It was not chosen by the phantom NRMSE. Spoke `s` is at `(s * π * (√5 − 1) / 2)` modulo π. The golden-angle value is JSON `1.9416110387254666`. Spoke 0 is angle 0, along +kx. `kmax` is `1 / (2 * 1.0 mm)` = 500 cycles/m (JSON `500.0`). Sample `i` is at `(i - 108) * Δk` along the spoke, with `Δk` JSON `4.62962962962963` cycles/m. Sample 0 is −500 cycles/m, sample 108 is the origin, and sample 215 is one step short of +500 cycles/m. The spokes cover that disk. Cartesian k-space corners lie outside it. The waveform draws spokes 0, 45, 22, and 89.

The pypulseq ADC samples sit `1.88e-05` cycles/m off the ideal spokes (JSON `kx` `1.8807870532100424e-05`, `ky` `1.880802244613733e-05`). That is `4.06e-06` of the radial step `Δk`. The gap is gradient-raster rounding. The NUFFT encodes the ideal spokes. It does not encode the waveform samples. The played TR is 14.99 ms (JSON `0.014989999999999979`).

**NUFFT.** Samples and the reconstruction use finufft 2.6.0. The forward plan is type 2 with isign −1. The adjoint plan is type 1 with isign +1. Both are divided by `sqrt(216 * 180)`. Requested `eps` is 1e-9. Coordinates are `2π` times the cycles-per-FOV index, over the matrix length. finufft grids those sums. This NUFFT is the encoding of both the simulated k-space and the solver. It is not the Cartesian FFT. On Cartesian FFT nodes the same scaling matches `fft2c` to about the requested tolerance; the unit test checks that.

**Density compensation.** For `|ρ| > 0` the weight is `|ρ| Δk Δθ / (Δkx Δky)`, with `Δθ = π / 90`. The origin sample on each spoke uses `π (Δk/2)^2 / 90 / (Δkx Δky)`. `Δkx Δky` is one Cartesian cell, so a weight near 1 has the area of one Cartesian sample. These weights are used only in the gridding baseline, before the Roemer combination with the known maps. The CG normal equation does not include those density weights and does not include a Tikhonov term. The weights were not scaled to the brain phantom. A constant image of 1, passed through the same coils and weights, has gridding mean JSON real `0.987620930512763` and imag `0.00017580773254162157`. That mean is a check. The weights were not divided by it. This ramp is not an iterative density compensation, and it is not Maier et al.'s DCF.

**Noise.** The radial draw is circular complex Gaussian, independent across coils and samples, at the Cartesian `sigma`, seed 42. `rms(|radial k-space|)` is JSON `0.1717980484459399`. That rms divided by `sigma` is JSON `332.40030392563614`. The ratio is larger than 30 because the spokes oversample the center of k-space. It is not the protocol SNR.

**Stopping rule.** Stop when ||E^H y - E^H E x|| / ||E^H y|| falls below 1e-8, or at 80 iterations, whichever comes first. This is the same tolerance and iteration cap as the Cartesian BrainWeb path. The normal equation has no Tikhonov term and no density weights. On this radial operator the tolerance is not what selects the image when it has not been reached by iteration 80: the recorded image is then iteration 80. Magnitude NRMSE is not the stopping rule. The iteration with the smallest magnitude NRMSE uses the phantom ground truth. That iteration is not the recorded image. A continuation to 200 iterations on the same samples is a diagnostic. It is not the recorded image. Choosing this stopping rule is not a reproduction of Maier et al., MRM 2021.

The tolerance is not reached. The recorded image is iteration 80, relative residual JSON `1.9471877095258704e-05` (the figure note prints `1.95e-05`). `hit_tolerance` is false. Magnitude NRMSE inside the brain mask is lowest at iteration 62, JSON `0.05768058848287285`. That index uses the phantom ground truth. It is not the recorded image. At iteration 200 the relative residual is JSON `6.749921245900282e-06` and the NRMSE is JSON `0.08628593920265665`, higher than at iteration 80. The data residual of the recorded image is JSON `0.11649903002171136`. The Cartesian white-noise expression `σ √(N − n)` with this sample count and the shared sigma is JSON `0.10191073693029133`. This radial encoding was not shown to have full column rank, and iteration 80 is not claimed to be the least-squares minimizer. The expression is not how the spoke count or the stopping rule was chosen.

| Reconstruction | Role | NRMSE |
|----------------|------|-------|
| Fully sampled Roemer | existing Cartesian record | 0.0085 |
| Unregularized CG-SENSE | existing Cartesian record | 0.0218 |
| Identity Tikhonov, λ = 5e-4 | existing Cartesian record | 0.0218 |
| Radial gridding + ramp DCF | this run | 0.1109 |
| Radial CG, iteration 80 | this run, the recorded image | 0.0585 |

The JSON values are 0.008464269998723996, 0.021831810735084306, 0.021778424124173714, 0.11090885464724475, and 0.058545119097041215. Printed to four decimal places, the recorded iteration-62 NRMSE is 0.0577 and the recorded iteration-200 NRMSE is 0.0863. The recorded radial CG value is about 2.68 times the unregularized Cartesian CG value and about 6.92 times the fully sampled Roemer value. Cartesian zero-filled Roemer on the R = 2 lines remains 0.34683586309761816. Radial gridding is lower than that zero-fill because it does not leave the R = 2 line alias; blur and streaking from one adjoint step remain. No λ was chosen on this radial path.

Those unrounded radial digits are the recorded run. They are not a cross-runner identity. On one 4-thread AVX-512 host the default finufft plan (every available thread, FFTW_ESTIMATE) reproduced the recorded digits, including both histories, and finufft `nthreads` 2 did so again. `nthreads` 1 on that host moved the iteration-80 magnitude NRMSE by 2.51e-5 and moved one later NRMSE history entry by 6.99e-4. Leaving finufft on its default thread count and setting OpenBLAS to one thread moved the iteration-80 NRMSE by 1.43e-5 and a history entry by 3.49e-4. A GitHub-hosted runner on this same tree recomputed the iteration-80 value as 0.058530569689064726, an absolute gap of 1.45e-5 from the recorded 0.058545119097041215, and kept the gridding NRMSE on the recorded digits. Iteration 80 has not hit the 1e-8 residual tolerance, so that iterate is not pinned the way the Cartesian solution is. The recorded digits are not replaced by any of these recomputes. A fresh CG history entry may differ from the record by at most 2e-3 in absolute value. The recorded iteration-80 NRMSE, the recorded data residual, and the recorded and final relative residuals may differ by at most 1e-4. Those bands sit above the gaps just stated. The 2e-3 history band is wider than the recorded gap from iteration 62 to iteration 80 (about 8.6e-4). It does not, by itself, separate those two iterations from the record. The fresh run still has to place its own magnitude-NRMSE minimum at iteration 62, and that fresh minimum has to sit at least 5e-4 below the fresh iteration-80 value. The 2e-3 band stays below the recorded rise from iteration 80 to iteration 200 (about 0.028). Recon NRMSE is not official qMRI nmae. Printed to four decimal places, the recorded gridding, iteration-80, iteration-62, and iteration-200 values are 0.1109, 0.0585, 0.0577, and 0.0863. Those four-decimal prints, including the figure, are the recorded run. The recorded iteration-80 value is about 4.9e-6 below the boundary that would print 0.0586, which is smaller than the iteration-80 gaps above, so a fresh run is not claimed to print 0.0585.

The circular-disk R = 3 note is still not a measurement on the Cartesian BrainWeb grid. The rise in radial NRMSE from iteration 62 to iteration 200 is this spoke encoding, not that disk record.

Agreed mismatches, also stored in the JSON:

- This radial record is not a reproduction of Pruessmann et al., MRM 2001.
- This radial record is not a reproduction of Maier et al., MRM 2021.
- Sensitivities are the known synthetic maps, not estimated from k-space.
- The object is the winner-take-all Ernst-weighted image from build_digital_brain_phantom, not the official mixed-compartment non-exchange sum.
- The object is a digital phantom with ground truth, not the no-ground-truth in-vivo challenge data in Maier et al., MRM 2021.
- Density compensation is an analytical polar-cell ramp divided by the Cartesian cell area. It is used only in the gridding baseline. It is not Maier et al.'s DCF.
- The CG normal equation does not include those density weights and does not include a Tikhonov term.
- The spoke count was set by matching the Cartesian R = 2 sample count. It was not chosen by the phantom NRMSE.
- The recorded image follows the residual rule at iteration 80 when that rule has not hit the tolerance. The earlier NRMSE minimum uses the phantom ground truth and is not that rule.
- This is not a clinical diagnostic tool, not in-vivo or scanner validation, and not a patient-specific digital twin.
- k-space is a finufft NUFFT of the coil images, not an MRzero isochromat simulation and not the Cartesian FFT.

This is an educational digital-phantom demo, not a clinical diagnostic tool, and not in-vivo or scanner validation. It is not a patient-specific digital twin. It does not call MRzero. It is not a reproduction of Pruessmann et al., MRM 2001. It is not a reproduction of Maier et al., MRM 2021.

### Unofficial RRSG radial brain

This section cites [`partial-volume-freeze.md`](partial-volume-freeze.md) first (SHA-256 `1e57b757c36badd0f82ad6baae26175b37ba98194c2f8174b191f61f1b595aa9`). It does not change that freeze. Official quantitative maps, scoring rules, recovery gates, and official nmae stay as in that note. Magnitude values below are not official qMRI nmae. This file has no ground-truth image. No NRMSE is reported.

The object is the public file `rawdata_brain_radial_96proj_12ch.h5` from the CC-BY-4.0 dataset [doi:10.5281/zenodo.3975887](https://doi.org/10.5281/zenodo.3975887), released with Maier et al., MRM 2021 ([doi:10.1002/mrm.28569](https://doi.org/10.1002/mrm.28569)). Creators on the Zenodo record are Maier, Oliver; Baete, Steven H.; Fyrdahl, Alexander; Hammernik, Kerstin; Harrevelt, Seb; Kasper, Lars; Karakuzu, Agah; Loecher, Michael; Patzig, Franz; Tian, Ye; Wang, Ke; Gallichan, Daniel; Uecker, Martin; and Knoll, Florian. The md5 is `6d52f9fd01c0441f3e680811a6839824` and the size is 53762112 bytes. Fetch it with `python scripts/fetch_rrsg_brain.py`. The URL is `https://zenodo.org/records/3975887/files/rawdata_brain_radial_96proj_12ch.h5`. The HDF5 is not in git. The heart, cardiac, and spiral files from that record are not fetched and are not used. Fetch instructions are in [`data/rrsg/README.md`](../data/rrsg/README.md).

The figure is one run of `python scripts/run_recon_demo.py --phantom rrsg-brain`. That command does not download the file. `--seed` is not used. No noise is added.

![Unofficial RRSG radial brain reconstruction: stored spokes, an estimated coil, gridding, and unregularized CG, with no ground truth](demo_outputs/recon_rrsg_brain.png)

Path: `docs/demo_outputs/recon_rrsg_brain.png`. Exact record: [`docs/demo_outputs/recon_rrsg_brain.json`](demo_outputs/recon_rrsg_brain.json).

**Layout.** h5py reads rawdata as (1, 512, 96, 12) and trajectory as (3, 512, 96). That matches the BART layout named on the RRSG challenge page. This reader does not reverse axes. The page is [challenge one](https://ismrm.github.io/rrsg/challenge_one/). kz is zero. The challenge page's small example file is not this Zenodo file.

**Grid.** Trajectory coordinates are the stored kx and ky in units of 1/FOV. The matrix is 300 because the stored coordinates span ±150. The file does not store a millimetre FOV. There are 96 spokes and 512 samples on each spoke, 49152 samples per coil, 12 coils. Δk is 300/511, JSON `0.5870841487279843`. Δθ is π/96, JSON `0.032724923474893676`. The nearest sample to the origin has radius JSON `0.2935420582675467`. The largest stored step error against 300/511 is JSON `2.0043954907178474e-05`. The largest spoke-angle step error against π/96 is JSON `4.43465853275371e-08`. Samples at exactly ±150 sit on N/2 for this even matrix. The positive DFT bin of length 300 stops at 149. Those samples are not dropped or folded. No rotation or flip was applied to match a published figure.

**NUFFT.** The library is finufft 2.6.0. The forward plan is type 2 with isign −1. The adjoint plan is type 1 with isign +1. Both are divided by `sqrt(300 * 300)`. Requested eps is 1e-9. Coordinates are `2π` times the stored 1/FOV value, divided by 300. The NUFFT is finufft. It is not the challenge repository's gridding kernel.

**Coils.** Sensitivities are estimated from acquired samples inside a disk of radius 8 cycles/FOV. They are not the known synthetic BrainWeb coil maps. That disk contains 2688 samples. Each low-resolution coil image is divided by the square root of the sum of squares where that root is at least 0.15 times its 99th percentile. The 99th percentile is JSON `0.00012161216202251528`. The threshold is JSON `1.8241824303377292e-05`. The support has 37652 pixels, fraction JSON `0.41835555555555554`. Enclosed holes in that support: 0. The mean of sum |S|² inside the support is 1. The HDF5 dataset Coils is shape (12, 680, 680). It is not used as the encoding map. The mask dataset on that same 680 grid is not used. The HDF5 dataset InScale is shape (1, 300, 300). It is not a reference reconstruction and not ground truth. A calibration radius of 16 cycles/FOV left enclosed holes in this sum-of-squares support at the same fraction. Radius 8 did not. That check is not an error against a reference image. This estimate is not ESPIRiT and not NLINV.

**Density compensation.** Density compensation is a polar-cell ramp |ρ| Δk Δθ with Δk = 300/511 and Δθ = π/96, divided by one Cartesian cell of area 1. It is used for gridding and for the coil estimate only. It is not in the CG normal equation. It is not Maier et al.'s DCF. No sample lies at the origin, so the origin-disk weight used on the BrainWeb radial spokes is not used here. A constant image of 1, passed through the estimated coils and these weights, has gridding mean JSON real `1.0195268537099116` and imag `-1.7361609393904498e-16`. The weights were not divided by that mean.

**Stopping rule.** Stop when ||E^H y - E^H E x|| / ||E^H y|| falls below 1e-8, or at 80 iterations, whichever comes first. The normal equation has no Tikhonov term and no density weights. On this file the tolerance is not reached, so the recorded image is iteration 80. The residual need not be monotone: the NUFFT is not an exact symmetric positive-definite matrix. The iteration with the smallest relative residual is reported and is not the recorded image. That index uses only the normal residual. It is not an image error, and there is no reference image. Choosing this stopping rule is not a reproduction of Maier et al., MRM 2021.

The tolerance is not reached. `hit_tolerance` is false. The recorded relative residual is JSON `0.00015014992507885467`. The smallest residual in that history is at iteration 75, JSON `6.802837280923211e-05`. That index is not the recorded image. The data residual of the recorded image is JSON `0.033848461053260434`. Before outside-support pixels were set to zero, their maximum absolute value was 0. The CG normal equation has no Tikhonov term.

Magnitude inside the estimated support is a scale check, not accuracy and not NRMSE. Gridding p50, p99, and max are JSON `8.514648335477029e-05`, `0.00014344158725645244`, and `0.000273703841593414`. Recorded CG p50, p99, and max are JSON `8.404139291036096e-05`, `0.00014892738792569063`, and `0.0003624088314750092`. The figure uses nearest-neighbor pixels. The upper window is the 99.5 percentile of magnitude inside the estimated support. That window is a display scale, not a quantitative unit and not a quantitative map.

The unrounded residual and magnitude percentiles are the recorded run. They are not a cross-runner identity. Iteration 80 has not hit the 1e-8 residual tolerance. A fresh run may differ from the recorded relative residual, from each residual-history entry, and from the recorded minimum residual by at most 5e-4 in absolute value. A fresh gridding magnitude percentile inside the estimated support may differ by at most 1e-6 relative. A fresh CG magnitude percentile inside the support (50, 99, and the maximum) may differ by at most 5e-2 relative. The recorded digits are not replaced by a fresh run. A fresh run is not required to place its residual minimum at the recorded iteration 75. On the recording host, finufft nthreads 1 produced an iteration-80 relative residual of 6.387302447304308e-05, an absolute gap of 8.627690060581159e-05 from the recorded 0.00015014992507885467, and placed the residual minimum at iteration 80. The recorded CG maximum inside the support is 0.0003624088314750092. That one-thread plan produced 0.0003669428867311283, a relative gap of 0.012510885117411167. Gridding percentiles on that plan stayed within 1e-10 relative. Those checks are not a second record.

`nrmse` in the JSON is null. This in-vivo file has no ground-truth image. No phantom-style NRMSE is computed, and no reference reconstruction is treated as truth.

Agreed mismatches, also stored in the JSON:

- This record is an unofficial second test object. It is not an official qMRI figure and not official nmae.
- This file has no ground-truth image. No NRMSE is reported. Nothing here is phantom-style accuracy.
- This is not a reproduction of Pruessmann et al., MRM 2001.
- This is not a reproduction of Maier et al., MRM 2021.
- This is not a reproduction of the ISMRM RRSG challenge and not a challenge submission.
- This is not in-vivo or scanner validation of the official quantitative maps.
- This is not a clinical diagnostic tool and not a patient-specific digital twin.
- The BrainWeb digital phantom remains the official demo object. This file does not replace it.
- Sensitivities are estimated from acquired samples inside a disk of radius 8 cycles/FOV. They are not the known synthetic BrainWeb coil maps.
- The HDF5 dataset Coils is shape (12, 680, 680). It is not used as the encoding map. The mask dataset on that same 680 grid is not used.
- The HDF5 dataset InScale is shape (1, 300, 300). It is not a reference reconstruction and not ground truth.
- h5py reads rawdata as (1, 512, 96, 12) and trajectory as (3, 512, 96). That matches the BART layout named on the RRSG challenge page. This reader does not reverse axes.
- Trajectory coordinates are the stored kx and ky in units of 1/FOV. kz is zero. The matrix is 300 because the stored coordinates span ±150. The file does not store a millimetre FOV.
- Samples at exactly ±150 sit on N/2 for this even matrix. The positive DFT bin of length 300 stops at 149. Those samples are not dropped or folded.
- Density compensation is a polar-cell ramp |ρ| Δk Δθ with Δk = 300/511 and Δθ = π/96, divided by one Cartesian cell of area 1. It is used for gridding and for the coil estimate only. It is not in the CG normal equation. It is not Maier et al.'s DCF.
- No sample lies at the origin, so the origin-disk weight used on the BrainWeb radial spokes is not used here.
- The CG normal equation has no Tikhonov term.
- The recorded image is iteration 80 because the relative residual did not fall below 1e-8. That iteration was not chosen by an image error. There is no reference image to score.
- The NUFFT is finufft. It is not the challenge repository's gridding kernel.
- No rotation or flip was applied to match a published figure.

This is an educational demo path beside the BrainWeb phantom, not a clinical diagnostic tool, and not in-vivo or scanner validation of the official quantitative maps. It is not a patient-specific digital twin. It does not call MRzero. It is not a reproduction of Pruessmann et al., MRM 2001. It is not a reproduction of Maier et al., MRM 2021. It is not a reproduction of the ISMRM RRSG challenge.

## Phantom parameters

Tissue values for the circular disk and the BrainWeb hero are in [Phantom parameters](phantom-parameters.md).
