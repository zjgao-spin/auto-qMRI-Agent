# FID spectrum teaching path

Locked Chinese title: **自由感应衰减里的频率：采样、混叠和化学位移**.

This page documents a **separate** pulse-acquire + FFT teaching demo. It does
not feed official quantitative maps, reconstruction, or k-space scoring.

## What is plotted

- Sequence: pypulseq hard-pulse pulse-acquire (and a hard-pulse spin echo for
  the TE figure). No imaging gradients.
- Samples: MRzero-Core `isochromat_sim` ADC points on one isochromat per
  chemical-shift singlet (water, lipid –CH₂, NAA, Cr).
- Spectra: NumPy FFT of those ADC samples. No apodization, no zero-filling by
  default.
- Analytical singlets (`single_isochromat_model` summed over peaks) are a
  **check only** and are never used to draw the figures.

## Honesty

Educational simulation, not in-vivo / not scanner measurement. Relative
amplitudes and T2 values are **teaching settings**, not literature values and
not a paper reproduction. ADC means sampler points, not a diffusion
coefficient. Choline is omitted at 3 T because Cr–Cho are too close for a
clean teaching spectrum.

## Field and peaks (3.0 T)

- B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz, water at 4.70 ppm = 0 Hz.
- MRzero `B0` is the rotating-frame offset in **Hz**. Repository FFT
  convention: a term `exp(−i 2π B0 t)` peaks at **−B0** on the `fftfreq` axis.
  The demo sets MRzero `B0 = −Δf` so the line appears at the chemical-shift
  offset Δf from water.

| Peak | ppm | Δf (Hz) | relative PD | T2 (ms) |
|------|-----|---------|-------------|---------|
| water | 4.70 | 0 | 1.00 | 150 |
| lipid –CH₂ | 1.30 | −434.3 | 0.25 | 80 |
| NAA | 2.01 | −343.6 | 0.12 | 200 |
| Cr | 3.03 | −213.3 | 0.08 | 150 |

## Figures (seed 42)

CLI:

```bash
python scripts/run_fid_spectrum_demo.py --seed 42
```

Outputs under `docs/demo_outputs/fid_spectrum/`:

- **F1** `fid_time_multipeak_setA.png` — set A FID (dwell 0.5 ms, N=512, SW=±1000 Hz), Re/Im/|S|
- **F2** `fid_spectrum_setA.png` — FFT of the **same** FID
- **F3** `fid_spectrum_sw_compare.png` — SW ±1000 / ±500 / ±250 Hz, shared ±1000 Hz axis; lipid aliases near +66 Hz at ±250
- **F4** `fid_spectrum_acqdelay.png` — acquisition delays 0.5 / 5 / 20 ms after a 90°-only pulse (**not TE**)
- **F5** `fid_spectrum_flipangle.png` — 30° / 60° / 90° from thermal equilibrium
- **F6** `fid_spectrum_spin_echo.png` — sequence schematic with **90° and 180°**, TE=2τ at 20 / 40 / 80 ms

F0 remains the existing single-isochromat lesson: `docs/demo_outputs/fid_teaching.png`.

## Builders

- No-delay, flip/dwell-only cases may call existing `free_induction_decay(...)`.
- Acquisition delay: new `pulse_acquire` (do not call that delay TE).
- Spin echo: new `pulse_acquire_spin_echo` (hard pulses; TE=2τ). Official
  sinc `spin_echo()` is left unchanged.

## Limits

`samples_onres=1` imports each RF as an instantaneous rotation at the pulse
center. `spin_count=1` and a huge T2′ mean each line is broadened only by its
T2 and the finite ADC window. This path is not 1D/2D/3D spatial encoding.
