## Fitting (`auto_qmri/qmrlab/`)

| Map | Model | Reference |
|-----|-------|-----------|
| T1, M0 | `vfa_t1` | Fram et al., 1987 |
| T2 | MESE log-fit | multi-echo SE |
| MTR | `mt_ratio` | semi-quantitative MTR |
| MTsat | `mt_sat` | Helms et al., MRM 2008 |
| MTV | `mtv` (simplified `1 − PD`, degree-2 WM polynomial coil, shared CSF median) | Mezer et al., Nat Med 2013; not the spline pipeline |
| qMT F, kr | `qmt_spgr` (SledPikeRP) | Sled & Pike, MRM 2001 |
