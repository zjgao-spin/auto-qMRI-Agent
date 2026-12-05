# Free induction decay

This is a teaching simulation of one free induction decay. A later series can go from this curve to 1D, 2D, and 3D encoding and then to reconstruction. None of that encoding, reconstruction, or quantitative fitting is in this demo.

The figure below is the ADC samples from one deterministic MRzero-Core run. It is not a schematic drawn from a formula.

![Simulated free induction decay of one isochromat: real, imaginary, and magnitude versus time after the RF center](demo_outputs/fid_teaching.png)

Path: `docs/demo_outputs/fid_teaching.png`. Record: [`docs/demo_outputs/fid_teaching.json`](demo_outputs/fid_teaching.json).

## What is simulated

`python scripts/run_fid_demo.py --seed 42` writes one Pulseq sequence with pypulseq and simulates it with MRzero-Core `isochromat_sim`. The sequence is one non-selective 90° block pulse (200 µs, the same hard pulse as the spoiled GRE) and then one ADC: 200 samples over 200 ms, dwell 1 ms. There is no second radiofrequency pulse and no imaging gradient. `build_demo_sequences` does not call this builder, so the quantitative demo's `.seq` files are unchanged.

MRzero-Core **1.6.1** imports that `.seq` with `backend="pulseq_rs"`, `exact_trajectories=True`, and one on-resonance radiofrequency sample. The radiofrequency event is one instantaneous rotation at the pulse center. Sample times in the JSON are seconds after that center. The first sample is 0.62 ms after the center (half of the remaining radiofrequency lobe, the ADC dead time, and half a dwell).

The object is one isochromat at the origin. Proton density is 1. T1 is 1.0 s and T2 is 0.08 s, the example white-matter times in `auto_qmri.phantom`. Proton density is not that compartment's 0.85. This is not a voxel of the circular disk and not a voxel of the BrainWeb slice. Off-resonance `B0` is 50 Hz. Diffusion is 0. B1 is 1. There is no noise. `spin_count` is 1 and `perfect_spoiling` is off. NumPy and PyTorch are seeded with 42 before the call. With one spin and no gradients those draws do not move the samples; the seed is still fixed.

The plotted curves are the simulated real part, imaginary part, and magnitude. The magnitude follows T2 of this one spin. It is not a T2* envelope from a cloud of frequencies. MRzero still places the single spin on the edge of its truncated Cauchy grid. T2' is 10^6 s so that extra phase stays far below the tolerance below. That T2' is not a measured linewidth.

The samples sit close to `PD * sin(flip) * exp(-t/T2) * exp(-i * 2 * π * B0 * t)`. On the recorded run the maximum absolute difference is `1.9549331887660148e-05`. That expression is a check. The stored arrays are the simulator output. The oscillation sign is MRzero's receiver convention (B0 rotation, then an ADC phase of π/2). It is not a claim about a scanner receiver.

## What this is not

Educational digital-phantom demo. Not a clinical diagnostic tool. Not in-vivo or scanner validation. Not a paper reproduction. It is not a quantitative fit, including T1, T2, PD, MT, MTR, MTsat, qMT, and MTV. Not Cartesian, radial, or RRSG reconstruction, and not the k-space filling animation. The official quantitative figures are not produced by this script.

## How to rerun

```bash
python scripts/run_fid_demo.py --seed 42
```

That command rewrites `docs/demo_outputs/fid_teaching.png`, `docs/demo_outputs/fid_teaching.json`, and a gitignored `fid_teaching.seq` in the same directory. The committed PNG and JSON are the seed-42 record.

A fresh `isochromat_sim` is compared with the recorded real and imaginary samples at an absolute tolerance of 1e-4. That comparison is not a cross-runner identity. `json.dumps` of a fresh recompute is not required to match the committed JSON. The recorded digits are not replaced by a later runner.

Tests live in `tests/test_fid.py`. The repository stays MIT. MRzero-Core stays AGPL-3.0.
