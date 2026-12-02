## Next increments (not in this demo)

- Continuous-wave, Ramani, `qmt_sirfse`, `qmt_bssfp`, ihMT, and spin-lock. A Yarnykh option exists in the fitter and is not the reported path.
- The Mezer spline receive profile (`mtv_mrQ` spline B1−). White matter here is a single T1, so an R1 regression inside WM is singular. A WM-only smoothing spline did not reduce design-referenced MTV error relative to the Gaussian smooth of white-matter M0, and that smooth still runs low. A two-tissue quadratic improved the circular disk and increased coil-shape error on the BrainWeb slice, so it is not used.
- Radial and spiral CG-SENSE, gridding, density compensation, Tikhonov regularization, sensitivity estimation, and the Maier et al. 2021 radial in-vivo challenge data.
