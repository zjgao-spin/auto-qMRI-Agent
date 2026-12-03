## Next increments (not in this demo)

- Continuous-wave, Ramani, `qmt_sirfse`, `qmt_bssfp`, ihMT, and spin-lock. A Yarnykh option exists in the fitter and is not the reported path.
- The Mezer spline receive profile (`mtv_mrQ` spline B1−). White matter here is a single T1, so an R1 regression inside WM is singular. The receive field in this demo is a degree-2 polynomial of eroded white-matter M0, scaled by the CSF median. A higher-order polynomial fit the WM samples more tightly and extrapolated worse. A two-tissue spatial quadratic was not better than the WM-only quadratic on design-referenced PD, so it is not used.
- Radial and spiral CG-SENSE, gridding, density compensation, Tikhonov regularization, sensitivity estimation, and the Maier et al. 2021 radial in-vivo challenge data. Later reconstruction increments on this path should cite [`partial-volume-freeze.md`](partial-volume-freeze.md) first.
