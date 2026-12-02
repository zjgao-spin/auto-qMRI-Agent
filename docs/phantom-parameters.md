## Phantom parameters

Circular disk (`auto_qmri/phantom.py`): WM follows the qMRLab `qmt_spgr` starting vector `F=0.16`, `kr=30 s⁻¹`, `R1f=1 s⁻¹`, `R1r=1 s⁻¹`, `T2f=30 ms`. GM and CSF use labeled example compartment values. Every CSF voxel has PD 1, so the CSF median and the CSF mean are the same.

BrainWeb hero (`auto_qmri/brainweb_phantom.py`): WM `F=0.15`, `kr=25 s⁻¹`, `R1f=0.9 s⁻¹` (T1 ≈ 1.11 s), `R1r=1 s⁻¹`, T2 = 1/14 s ≈ 0.071 s; GM `F=0.07`, `kr=16 s⁻¹`, `R1f=0.6 s⁻¹` (T1 ≈ 1.67 s), `R1r=1 s⁻¹`, T2 = 0.10 s; CSF `F=0`, `kr=0`, `R1f=0.25` (T1 = 4.0 s), T2 = 1/3 s ≈ 0.33 s. The phantom MTV array is `1 − PD` after the shared CSF median. The reported MTV metric uses that array.
