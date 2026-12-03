# Partial-volume model and scoring freeze

This note freezes the official forward model and scoring rules for mixed voxels on the BrainWeb hero slice. Later reconstruction work should cite this document, not an informal reading of a figure or a README table.

The scientific freeze is the partial-volume increment that landed in [PR #23](https://github.com/zjgao-spin/auto-qMRI-Agent/pull/23) at commit [`849e2441065e507bdf46173d7ddfaa843e02fefe`](https://github.com/zjgao-spin/auto-qMRI-Agent/commit/849e2441065e507bdf46173d7ddfaa843e02fefe). Two later increments sit on top of that freeze and do not replace it: [PR #24](https://github.com/zjgao-spin/auto-qMRI-Agent/pull/24) changed only how mixed voxels are drawn, and [PR #25](https://github.com/zjgao-spin/auto-qMRI-Agent/pull/25) changed the coil and qMT `R1r` estimators, and therefore some official numbers on current `main`. Current `main` at the time of writing is [`ab64606f62c11aace321589c70bc7272d6630c07`](https://github.com/zjgao-spin/auto-qMRI-Agent/commit/ab64606f62c11aace321589c70bc7272d6630c07). The official-numbers section records both the freeze-commit stats and the current-`main` stats, and labels which is which. If current-`main` numbers move again, update only the post-#25 table. Do not rewrite the frozen model or scoring as a coil or qMT change, and do not replace the #23/#24 table with later numbers.

## Scope

This is an educational digital-phantom demo. Every official number is an internal-consistency check on this phantom: not a clinical diagnostic tool, not physical, in-vivo, or scanner validation, and not a patient-specific digital twin.

The non-exchange multi-compartment sum is a model assumption. It is the same kind of idea as a fuzzy-fraction weighted tissue-signal sum (Kwan, Evans, and Pike, IEEE TMI 1999). This demo is not a reproduction of that simulator, and the sum must not be described as closer to a real brain.

Hero data are `data/brainweb/brainweb_subj04_slice182_sub2.npz` (BrainWeb subject 04, anatomical axial plane `vol[:, :, z]` at `z = 182`, in-plane subsample 2, stored 217×181). Fat, muscle, skin, skull, vessels, glial matter, and connective tissue are not simulated. The circular WM / GM / CSF disk is a recovery-check path. It is not a brain, and it is not the source of the official quantitative hero maps. The existing teaching Cartesian CG-SENSE path (circular disk and this BrainWeb slice, `R = 2`) is also not a reproduction of a later reconstruction paper.

## Frozen forward model

Official quantitative signals use a non-exchanging multi-compartment sum, not winner-take-all paint, and not `TissueDict.combine`.

- A stored WM, GM, or CSF channel above 0.01 contributes that class’s signal. A mixed voxel is the sum of those compartments. There is no exchange between compartments in the forward signal.
- Single-compartment voxels (exactly one channel above 0.01) keep the original class parameters.
- BrainWeb subject 04 does not store a within-class relaxation map, and none was added. Deep white matter and ventricular CSF that are only one channel therefore stay one T1 and one T2. Do not invent within-class texture or smooth a map to look in-vivo.
- Fitted values at mixed boundaries are effective parameters under the usual single-compartment models, not a new tissue class and not invented texture.
- Winner-take-all paint is still used for display, ROI rules, and locked recon paths. It is not the forward model for the official quantitative signals.

## Frozen official scoring

These rules were set with the PR #23 increment and must not be silently changed.

- Official nmae for T1, T2, MTR, MTsat, and MTV is reported on single-compartment voxels only, against the original literature parameters. MTR and MTsat remain scored against the two-pool design, not a noiseless copy of the simulated volumes.
- Official qMT nmae reports single-compartment white matter only (`qMT_F_WM` / `qMT_kr_WM`). Hero comparison figures may show all single-compartment voxels.
- PD is compared to the existing linear PD design on the full brain mask, after the shared CSF median.
- Mixed-voxel residuals versus winner-take-all paint, when reported, are boundary diagnostics only. They are not official nmae and must not be read as a fit failure. There is no fraction-weighted T1/T2/F/kr reference map to score against.
- Recovery gates must not be loosened to make a later change look better. `mtv_nontrivial` still requires nmae ≤ 0.20 and |bias| ≤ 0.02. Coil gain is not an official recovery gate and is not in the overview table.
- Do not retarget `official_sha256` in the walkthrough metadata to the current five-file lock. That field is an older lock on purpose. `metrics_stats_match_official` means the walkthrough numeric stats line up with official `metrics.json`. It is not permission to retarget `official_sha256`.
- Do not use the simulated coil as the official coil estimate. A same-seed check that divides M0 by the true coil is not the official estimator.
- Do not clamp CSF F or kr, and do not crop official qMT figures to white matter, in order to hide weakly constrained voxels.

## Display of mixed voxels

Scoring does not depend on the fill color. On `849e244`, mixed voxels in the truth and error columns were left blank. [PR #24](https://github.com/zjgao-spin/auto-qMRI-Agent/pull/24) at [`800b3ff5f7c3b2be88dc9b30ec9435ffb901899d`](https://github.com/zjgao-spin/auto-qMRI-Agent/commit/800b3ff5f7c3b2be88dc9b30ec9435ffb901899d) changed only the display: those voxels are filled `#8E8E8E`, with the English legend `not scored (mixed voxels)`. Official nmae definitions and the scored values were unchanged by that increment.

The fit column stays full-brain, including effective parameters on mixed voxels. Official figures must not be cropped to white matter, and CSF must not be clamped, to make the fit look more uniform than it is.

## Later fitting increment (not this freeze)

[PR #25](https://github.com/zjgao-spin/auto-qMRI-Agent/pull/25), squash-merged as [`ab64606f62c11aace321589c70bc7272d6630c07`](https://github.com/zjgao-spin/auto-qMRI-Agent/commit/ab64606f62c11aace321589c70bc7272d6630c07), did not change the forward model or the official scoring rules above. It changed two estimators:

- The receive-field shape is a degree-2 polynomial of eroded white-matter M0, multiplied by the CSF median, so the reported coil is the multiplicative field with CSF water set to 1. It does not read the simulated coil.
- qMT `R1r` is fixed at 1 /s. It is not estimated, and it is not set equal to the VFA free-pool R1. BrainWeb white matter and gray matter use `R1r = 1` /s, while `R1f` is 0.9 /s and 0.6 /s.

T1, T2, MTR, and MTsat official nmae were unchanged by that increment. PD, MTV, and white-matter qMT F and kr moved, and some remaining limits are still visible. Those limits belong in [limits.md](limits.md). They are not a reason to loosen the scoring rules in this note.

## Official numbers at the freeze and on current `main`

The two tables below are both from official `docs/demo_outputs/metrics.json` after `python scripts/run_demo.py --phantom brain --seed 42`, then the published official copies under `docs/demo_outputs/`. The first table is the official scored numbers at this partial-volume freeze. The second is the current reference on `main` after a later fitting increment. Do not cite the second table as a result of this freeze, and do not merge the two into one baseline.

### At PR #23 / `849e244` (unchanged by PR #24)

SHA-256 of official `metrics.json` at [`849e2441065e507bdf46173d7ddfaa843e02fefe`](https://github.com/zjgao-spin/auto-qMRI-Agent/commit/849e2441065e507bdf46173d7ddfaa843e02fefe) is `4bb6159412881df989f1a0f1dbd4b64bbacaf8d26e596a1c1eb8f1751fef87e4`. [PR #24](https://github.com/zjgao-spin/auto-qMRI-Agent/pull/24) at [`800b3ff5f7c3b2be88dc9b30ec9435ffb901899d`](https://github.com/zjgao-spin/auto-qMRI-Agent/commit/800b3ff5f7c3b2be88dc9b30ec9435ffb901899d) did not change any official nmae, bias, or R² in `stats`. Its `metrics.json` hash is `aa2542e4a44b9b78bdd3c5626f6913a333fb95054cd64ddbfaabe272d0dbe78d` only because the metrics note was updated to describe the gray not-scored fill.

| Metric | nmae | bias | R² |
|--------|------|------|----|
| T1 | 0.010889879132145 | +0.0004220848377436808 s | 0.9980721918029676 |
| T2 | 0.013910739874258617 | +0.00025004889458826144 s | 0.9856198638621904 |
| PD | 0.01605334041195895 | +0.005195623751822315 | 0.9874767274432852 |
| MTR | 0.005376857958355192 | −0.0042284249578851615 | 0.9959792471868233 |
| MTsat | 0.007931930960527587 | −0.00010754099068429232 | 0.9997472875833752 |
| MTV | 0.03281731763003634 | −0.011691565159401092 | 0.9841993761541221 |
| qMT F (WM) | 0.024183319223427518 | −0.002308590538955406 | undefined |
| qMT kr (WM) | 0.054350644058795756 | +0.5603197822778686 /s | undefined |

### After PR #25, on current `main` (`ab64606f`)

These numbers are from [`ab64606f62c11aace321589c70bc7272d6630c07`](https://github.com/zjgao-spin/auto-qMRI-Agent/commit/ab64606f62c11aace321589c70bc7272d6630c07). SHA-256 of that official `metrics.json` is `c9b1b2bcf451520c514fc461a95e9df6a5aab4f5bb1519f3857720cbb4624ba9`. T1, T2, MTR, and MTsat are unchanged from the freeze table. PD, MTV, and white-matter qMT F and kr moved because of the later coil and `R1r` estimators, not because the frozen model or scoring changed.

| Metric | nmae | bias | R² |
|--------|------|------|----|
| T1 | 0.010889879132145 | +0.0004220848377436808 s | 0.9980721918029676 |
| T2 | 0.013910739874258617 | +0.00025004889458826144 s | 0.9856198638621904 |
| PD | 0.010844096377601177 | −0.0009630780444403822 | 0.9910458704137219 |
| MTR | 0.005376857958355192 | −0.0042284249578851615 | 0.9959792471868233 |
| MTsat | 0.007931930960527587 | −0.00010754099068429232 | 0.9997472875833752 |
| MTV | 0.013166559974504683 | −0.003712527852669358 | 0.9960394623404351 |
| qMT F (WM) | 0.020971761382138288 | +6.54740037428694×10⁻⁵ | undefined |
| qMT kr (WM) | 0.05124957596573583 | +0.04411629695008821 /s | undefined |

White-matter F and kr R² stay undefined in both tables because the reference is constant inside the official WM mask and the fit is not exact. After PR #25, coil gain versus the simulated multiplicative coil on the full brain mask is nmae 0.010712443598924062, bias −0.01155012908968366, R² 0.5704946698471385. That comparison is recorded in the current `metrics.json` and is not an official recovery gate.

Locked ROI centers on this 217×181 slice are unchanged: WM (67, 111), GM (57, 45), CSF (91, 85), n = 49 each, no overlap. Under this partial-volume object those disks are not three pure single-tissue ROIs: WM has 44 single-compartment voxels and 5 mixed with GM; GM has 4 single-compartment voxels and 45 mixed with CSF; CSF is 49/49 single-compartment. Public walkthrough numbers are fit-of-mean, not map-mean.

## How a later reconstruction increment should use this freeze

Stay on the same BrainWeb subject 04 mid-axial slice and the frozen forward model and scoring above. Write down what matches the chosen method and what does not. Do not describe the existing teaching Cartesian CG-SENSE path as a reproduction of a recent paper. Do not start from MRTwin or BigBrain-MR as a substitute for that first honest increment.

If a later change needs a different mixed-voxel rule, a different official mask, or a looser recovery gate, that is a new, explicit decision. It is not a silent edit to this note.
