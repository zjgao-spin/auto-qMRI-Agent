# RRSG radial brain file

This directory is the place to put one public file:

`rawdata_brain_radial_96proj_12ch.h5`

The HDF5 is not in git. Fetch it with:

```bash
python scripts/fetch_rrsg_brain.py
```

- URL: https://zenodo.org/records/3975887/files/rawdata_brain_radial_96proj_12ch.h5
- Record: https://zenodo.org/records/3975887
- DOI: 10.5281/zenodo.3975887
- License: CC-BY-4.0
- md5: `6d52f9fd01c0441f3e680811a6839824`
- Size: 53762112 bytes

The dataset is "ISMRM Reproducible Research Study Group: Data for the paper CG-SENSE revisited: Results from the first ISMRM reproducibility challenge" (Maier et al., Zenodo, 2020). Cite the dataset and the paper: Maier O, et al., *CG-SENSE revisited: Results from the first ISMRM reproducibility challenge*, Magnetic Resonance in Medicine, 2021, 85(4):1821–1839, [doi:10.1002/mrm.28569](https://doi.org/10.1002/mrm.28569). Creators on the Zenodo record: Maier, Oliver; Baete, Steven H.; Fyrdahl, Alexander; Hammernik, Kerstin; Harrevelt, Seb; Kasper, Lars; Karakuzu, Agah; Loecher, Michael; Patzig, Franz; Tian, Ye; Wang, Ke; Gallichan, Daniel; Uecker, Martin; Knoll, Florian.

This increment uses only the brain file above. It does not fetch or use `rawdata_heart_radial_55proj_34ch.h5`, `cardiac_radial_KI.h5`, or `rawdata_spiral_ETH.h5`.

The file has no ground-truth image. A reconstruction that reads it is an unofficial second test object. It is not official qMRI output, not official nmae, and not a substitute for the BrainWeb digital phantom. It is not a reproduction of Maier et al., MRM 2021, of Pruessmann et al., MRM 2001, or of the RRSG challenge. The teaching record is in [Reconstruction](../../docs/reconstruction.md).
