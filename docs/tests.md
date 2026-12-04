## Tests

```bash
pip install pytest
pytest tests/ -q
```

`tests/test_cgsense_brainweb_tikhonov.py` checks the identity-Tikhonov comparison on the processed BrainWeb slice against `docs/demo_outputs/recon_cgsense_brainweb_tikhonov.json`. That recon NRMSE is not official qMRI nmae. `tests/test_radial_brainweb.py` checks golden-angle radial sampling on that slice against `docs/demo_outputs/recon_radial_brainweb.json`. The NUFFT is finufft. The ramp weights are only on the gridding baseline. That recon NRMSE is not official qMRI nmae. `tests/test_simulation_honesty.py` checks MRzero recovery on the circular phantom (T1 in the analytic range, MTV against the design array), that qMT CSF F is low **without** a clamp, that a shared-scale self-copy of MTR does not pass the ratio gate, that a noiseless self-copy of MTV does not pass the MTV gate, that design and fit share the CSF median, and that an R² of 0.999559 is not printed as 1.000. White matter on both phantoms is one T1, so the Mezer R1 slope is rank 1. GitHub Actions runs `pytest tests/` on pushes to `main` and on pull requests into `main`.
