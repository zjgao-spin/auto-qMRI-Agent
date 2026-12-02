## Reconstruction

This is not another quantitative map. It is Cartesian conjugate-gradient SENSE. The first result is the circular WM/GM/CSF disk (`build_brain_phantom`, 64×64). That disk is not a brain, and it is not the BrainWeb hero. The two dark spots are the disk's CSF compartments: at this flip and TR the long CSF T1 makes them dark. They are not ventricles in a brain. The [BrainWeb hero slice](#brainweb-hero-slice) below is a separate run on the digital phantom.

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

The JSON values are 0.008493088363597611, 0.3327131589371365, and 0.02183518797733361. CG-SENSE meets the residual tolerance in 32 iterations, relative residual 3.57×10⁻⁹ (JSON `3.57e-09`). The CG NRMSE is about 2.6 times the fully sampled noise. That gap is noise amplification from these coils on this disk. It is not an in-vivo g-factor. Zero-filling leaves the R = 2 aliasing. At R = 3 with these coils, unregularized CG is semi-convergent; the figure is R = 2, where the tolerance is reached.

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

## Phantom parameters

Tissue values for the circular disk and the BrainWeb hero are in [Phantom parameters](phantom-parameters.md).
