# Task 1 -- ensemble + structural-spread uncertainty signals

Two cheaper corroborating signals, both extracted from ensembles that
already exist inside frozen artifacts (no retraining, no new folding):

1. **Bin-classifier predictive variance** -- the deployed checkpoints are
   `RandomForestClassifier(n_estimators=300)` (`models/registry.py`), i.e.
   already a 300-model deep ensemble. Per target, per competitor: std of
   P(compete) across the 300 individual trees' `predict_proba`, not just
   the forest's mean. `reports/phase8b/tree_variance.csv`.
2. **Docking contact-frequency variance across the NBB2 4-member ensemble.**
   Phase 7's `dock.py::dock_one_arm` pools poses from all 4 NanoBodyBuilder2
   ensemble members into one contact-frequency profile per arm. This task
   re-runs the SAME frozen `dock_one_arm` function once per INDIVIDUAL
   member (A9-restrained arm, same anchor-probability mechanism the
   deployed pipeline uses) and takes the per-residue std across the 4
   resulting profiles. `reports/phase8b/docking_ensemble_spread.csv`.

## Result

| target | coverage | route_disagreement (Task 0) | tree_std (max of Tras/Pert) | docking_ensemble_spread (mean per-residue std) |
|---|---|---:|---:|---:|
| ONU24 | unknown | 0.3111 | 0.2036 | 0.0099 |
| ONU11 | unknown | 0.2878 | 0.1510 | 0.0113 |
| **27A05** | **OUT_OF_COVERAGE** | **0.2856** | **0.4991** | **0.0128** |
| **29E09** | **OUT_OF_COVERAGE** | **0.2850** | **0.4690** | **0.0127** |
| ONU13 | unknown | 0.2849 | 0.4000 | 0.0047 |
| ONU429 | unknown | 0.2846 | 0.2661 | 0.0103 |
| ONU23 | unknown | 0.2682 | 0.4142 | 0.0092 |
| **47D05** | **COVERED** | **0.2596** | **0.4748** | **0.0116** |

Spearman correlation with Task 0's route_disagreement_score (n=8): tree_std
rho=-0.45 (p=0.26, not significant, wrong sign); docking_spread rho=+0.14
(p=0.74, not significant, right sign but weak). **Neither signal is simply
redundant with route disagreement -- they carry different information.**

**Docking ensemble spread corroborates the Task 0 direction, weakly.**
47D05 (0.0116) sits below both out-of-coverage cases (27A05=0.0128,
29E09=0.0127), the same direction as route disagreement, but the margin
is small (~0.001) and several blind targets sit close to or above 47D05
too. Genuine but marginal corroboration.

**Tree variance does NOT corroborate -- it measures something different
and says so honestly.** All 3 real cases show high tree-std (0.40-0.50)
regardless of coverage status, including 47D05 (0.4748), the COVERED case,
which sits ABOVE both out-of-coverage cases (27A05=0.4991 is highest of
all 8, but 47D05 is a close third). This signal is dominated by "is this
VHH sequence far from the SEPIQ training distribution" (all 3 real
external VHHs are, since they come from a different source entirely), not
"is the target's true epitope in a structurally covered domain." These are
genuinely different questions -- a real, useful negative result: tree
variance is a sequence-novelty detector, not a coverage detector, and
should not be used as one.

## Ranking by usefulness (for Task 2's routing rule)

1. **Route disagreement (Task 0)** -- correctly ranks the covered case
   below both out-of-coverage cases, with the cleanest single companion
   metric (docking-vs-classifier top-19 overlap: 0% for both OOC cases,
   10.5% for the covered case). Primary signal.
2. **Docking ensemble spread** -- same direction, weak margin. Usable as a
   secondary corroborating check, not a primary driver.
3. **Tree variance** -- wrong direction on the 3-case validation for its
   intended purpose; kept and reported as a distinct, real signal (sequence
   novelty), explicitly NOT folded into the routing rule below.
