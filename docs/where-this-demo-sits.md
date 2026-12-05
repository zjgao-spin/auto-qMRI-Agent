## Where this demo sits

This repository is a thin Python end-to-end educational demo. It is not a replacement for qMRLab, Pulseq, pypulseq, or MRzero. hMRI, QUIT, and QSMxT are neighboring tools, not substitutes.

| Tool | Role | Relation to this repo |
|------|------|------------------------|
| [Pulseq](https://github.com/pulseq/pulseq) | Open `.seq` pulse-sequence standard | Demo sequences are written in that format. They have not been run on a scanner. |
| [pypulseq](https://github.com/pulseq/pypulseq) | Python package for Pulseq sequence design | Used to write the `.seq` files. |
| [MRzero-Core](https://github.com/MRsources/MRzero-Core) | Isochromat simulation of Pulseq sequences (AGPL-3.0) | Single-pool spoiled GRE and spin echo on the circular phantom (`isochromat_sim`). The BrainWeb hero VFA/T2 fit does not use it. The Cartesian CG-SENSE path does not call it. The radial teaching path does not call it either. The unofficial RRSG brain path does not call it either. The [k-space filling](kspace-filling.md) section does: `TissueDict.build` of partial-volume point isochromats, then one `compute_graph` + `execute_graph`, on the full processed 216×180 grid (voxel 1.0 mm, further downsample factor 1, no interpolation). A separate one-pulse FID on one isochromat also calls `isochromat_sim` ([Free induction decay](fid.md)). That run has no imaging gradients and no quantitative fit. MRzero does not model MT ([FAQ](https://mrsources.github.io/MRzero-Core/faq.html)). |
| [qMRLab](https://github.com/qMRLab/qMRLab) | Quantitative MRI simulation, fitting, and protocols | Python reimplementation of a few models, including Sled–Pike RP `qmt_spgr`. Not qMRLab's qMT toolbox, and no upstream source is copied. |
| [hMRI](https://github.com/hMRI-group/hMRI-toolbox) | SPM toolbox for MPM / MTsat | Neighboring tool. GPL-2.0 source is not copied. |
| [QUIT](https://github.com/spinicist/QUIT) | C++ quantitative MRI tools | Neighboring tool. |
| [QSMxT](https://github.com/QSMxT/QSMxT) | Quantitative susceptibility mapping pipeline | Neighboring tool. |

### BrainWeb data

- Portable slice: `data/brainweb/brainweb_subj04_slice182_sub2.npz` — anatomical **axial** plane, **z = 182** on the MRzero subject-04 volume (Z superior, about 0–361 at 0.5 mm). In-plane subsample 2 only. This is a mid-axial cut (lateral ventricles and basal ganglia), not the inferior posterior-fossa slice at z=90.
- Regenerate: see [`data/brainweb/README.md`](../data/brainweb/README.md) and `scripts/export_brain_slice.py`. Full NIfTI volumes are not in git.
- Citations: [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) (Collins et al., *NeuroImage* 1998); [MRzero-Core](https://github.com/MRsources/MRzero-Core) (Loktyushin et al., MRM 2021); [pypulseq](https://github.com/pulseq/pypulseq) (Ravi et al., JOSS 2019).
