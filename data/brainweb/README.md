# BrainWeb slice artifact (subject 04)

This directory holds a **compact 2-D slice** derived from BrainWeb subject 04 via
MRzeroCore `TissueDict.load` of `brainweb-subj04-3T.json` — **not** the full 3-D
NIfTI volumes (~346 MB each). Do not commit `brainweb-subj04.nii.gz`, `_B1+.nii.gz`,
or `_dB0.nii.gz`.

## Files

| File | Description |
|------|-------------|
| `brainweb_subj04_slice182_sub2.npz` | PD channels for WM/GM/CSF. Axial **z=182** (superior axis, 0–361). `subsample=2` is in-plane only. |
| `brainweb-subj04-3T.json` | BIfTI reference config for local regeneration (MRzero) |
| `brainweb-subj04-7T.json` | Optional 7T config |

## Regenerate the `.npz` locally

MRzero stores subject 04 as RAS+ `(X, Y, Z)` with **Z superior** (~362 slices at 0.5 mm). `PD[:, :, z]` is anatomical axial. z≈90 is an inferior cut through cerebellum / posterior fossa. A typical mid-axial section (lateral ventricles, basal ganglia, oval outline) is near **z=182**.

In-plane subsample only — do not treat subsample as a Z downsample.

```bash
# No NIfTI: MRzero downloads raw BrainWeb bytes into the cache (kept off git).
python scripts/export_brain_slice.py --cache-dir /tmp/brainweb_cache --slice-idx 182 \
    -o data/brainweb/brainweb_subj04_slice182_sub2.npz

# Or, if you already have the 3-D NIfTI phantom next to the JSON:
export BRAINWEB_JSON=/path/to/brainweb-subj04-3T.json
python scripts/export_brain_slice.py --slice-idx 182 \
    -o data/brainweb/brainweb_subj04_slice182_sub2.npz
```

Override path at runtime: `AUTO_QMRI_BRAIN_NPZ=/path/to/slice.npz`.

## Citations

- BrainWeb: Collins et al., *NeuroImage* 1998; [brainweb.bic.mni.mcgill.ca](https://brainweb.bic.mni.mcgill.ca/)
- MRzero-Core (AGPL-3.0): [github.com/MRsources/MRzero-Core](https://github.com/MRsources/MRzero-Core) (Loktyushin et al., MRM 2021)