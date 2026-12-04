## Tests

```bash
pip install pytest
pytest tests/ -q
```

`tests/test_cgsense_brainweb_tikhonov.py` checks the identity-Tikhonov comparison on the processed BrainWeb slice against `docs/demo_outputs/recon_cgsense_brainweb_tikhonov.json`. That recon NRMSE is not official qMRI nmae. `tests/test_radial_brainweb.py` checks golden-angle radial sampling on that slice against `docs/demo_outputs/recon_radial_brainweb.json`. The NUFFT is finufft. The ramp weights are only on the gridding baseline. That recon NRMSE is not official qMRI nmae. Unrounded radial CG digits in that JSON are the recorded run and are not a cross-runner identity. A fresh run may differ by at most 2e-3 on a CG history entry and by at most 1e-4 on the recorded iteration-80 NRMSE and its residuals. The recorded digits are not replaced by a later runner. The identity-Tikhonov documentation quotes the recorded recon-NRMSE digits. A fresh recon NRMSE is compared at 1e-12, not by requiring `json.dumps` of the fresh value in the markdown. `tests/test_simulation_honesty.py` checks MRzero recovery on the circular phantom (T1 in the analytic range, MTV against the design array), that qMT CSF F is low **without** a clamp, that a shared-scale self-copy of MTR does not pass the ratio gate, that a noiseless self-copy of MTV does not pass the MTV gate, that design and fit share the CSF median, and that an R² of 0.999559 is not printed as 1.000. White matter on both phantoms is one T1, so the Mezer R1 slope is rank 1. GitHub Actions runs `pytest tests/` on pushes to `main` and on pull requests into `main`.
