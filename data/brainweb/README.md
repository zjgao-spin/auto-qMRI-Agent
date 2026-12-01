# BrainWeb slice artifact (subject 04)

This directory holds a **compact 2-D slice** derived from BrainWeb subject 04 via
MRzeroCore `TissueDict.load` of `brainweb-subj04-3T.json` — **not** the full 3-D
NIfTI volumes (~346 MB each). Do not commit `brainweb-subj04.nii.gz`, `_B1+.nii.gz`,
or `_dB0.nii.gz`.

## Files

| File | Description |
|------|-------------|
| `brainweb_subj04_slice90_sub2.npz` | PD channels for WM/GM/CSF; `slice_idx=90`, `subsample=2` |
| `brainweb-subj04-3T.json` | BIfTI reference config for local regeneration (MRzero) |
| `brainweb-subj04-7T.json` | Optional 7T config |

## Regenerate the `.npz` locally

With the 3-D BrainWeb data installed next to the JSON (per MRzero BrainWeb docs):

```bash
export BRAINWEB_JSON=/path/to/brainweb-subj04-3T.json
python scripts/export_brain_slice.py -o data/brainweb/brainweb_subj04_slice90_sub2.npz
```

Override path at runtime: `AUTO_QMRI_BRAIN_NPZ=/path/to/slice.npz`.

## Citations

- BrainWeb: Collins et al., *NeuroImage* 1998; [brainweb.bic.mni.mcgill.ca](https://brainweb.bic.mni.mcgill.ca/)
- MRzeroCore: [github.com/MRphysics/MRzero](https://github.com/MRphysics/MRzero)