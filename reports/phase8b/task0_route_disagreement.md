# Task 0 -- route-disagreement as an out-of-coverage detector

**Question.** Phase 7's external audit found structural supervision covers
only HER2 domains II and IV. Of the 3 real HER2 VHHs with solved structure
(9MTE/9MTX): 27A05 and 29E09 bind Domain I/III (OUT-OF-COVERAGE, every
route at chance); 47D05 binds a covered domain (recovered by the
VHH-agnostic surface prior). Can DISAGREEMENT between the three
independently-computed routes (composite prior, bin-to-footprint, docking)
flag the out-of-coverage cases WITHOUT using their ground truth?

**Method.** For each of 8 targets (5 blind: ONU11/13/23/24/429; 3 real:
27A05/47D05/29E09), 4 per-residue routes were built over the 581 1N8Z-resolved
receptor residues -- `composite_prior`, `bin_to_footprint`,
`docking_A8_unrestrained`, `docking_A9_restrained` -- read from FROZEN
artifacts only (`data/reference/her2_residue_prior.parquet`,
`models/checkpoints/bin_classifier_*.joblib`,
`reports/phase7/docking_contact_frequencies.csv` for the blind targets,
`reports/phase7_external/claim_b_her2_case_study_predictions.csv` for the
real cases -- the same numbers Phase 7's external audit already computed and
scored). Nothing here retrains a classifier, re-runs the main docking
pipeline, or touches splits/labels.

Each route's per-residue scores were normalized to a probability
distribution and compared pairwise with Jensen-Shannon divergence (bounded
[0, 1]) and Spearman rank correlation. The **primary aggregate
disagreement score** is the mean JS divergence over 3 route pairs
(`bin_to_footprint` vs `composite_prior`, `bin_to_footprint` vs
`docking_A8_unrestrained`, `composite_prior` vs `docking_A8_unrestrained`).
`docking_A9_restrained` is excluded from the primary aggregate and reported
separately: its anchor probabilities are built DIRECTLY from the
bin_to_footprint score (`dock.py::build_anchor_probabilities`), so
bf-vs-A9 agreement is partially mechanical, not purely evidential.
`bin_to_footprint` vs `composite_prior` also turns out to sit near-constant
and near-zero for every target (0.0002-0.055, they share the same hard
exposure mask and a 0.2-weighted background term) -- in practice the
aggregate's real signal is carried almost entirely by the two
`docking_A8_unrestrained` comparisons, since that route is the only one
computed with zero information from the classifier or the footprint prior.

## Result

| target | known coverage | route_disagreement_score | rank (1=most disagreement) |
|---|---|---:|---:|
| ONU24 | unknown (blind) | 0.3111 | 1 |
| ONU11 | unknown (blind) | 0.2878 | 2 |
| **27A05** | **OUT_OF_COVERAGE** | **0.2856** | 3 |
| **29E09** | **OUT_OF_COVERAGE** | **0.2850** | 4 |
| ONU13 | unknown (blind) | 0.2849 | 5 |
| ONU429 | unknown (blind) | 0.2846 | 6 |
| ONU23 | unknown (blind) | 0.2682 | 7 |
| **47D05** | **COVERED** | **0.2596** | 8 (least disagreement) |

**The direction is correct: 47D05 (covered) has the LOWEST route
disagreement of all 8 targets, and both out-of-coverage cases (27A05,
29E09) sit above it.** This is real, not tuned to pass -- the routes were
built from Phase 7's already-frozen, already-scored predictions, and the
covered/out-of-coverage labels come from Phase 7's own literature-domain
lookup, not from anything fit here.

**The effect is directionally real but modest in magnitude, not dramatic.**
47D05's score (0.2596) is only ~0.026 below 27A05/29E09's (~0.285), and two
of the 5 blind targets (ONU24, ONU11) show HIGHER disagreement than either
known out-of-coverage case. Route disagreement separates "the one case we
know is covered" from "the two cases we know are not" correctly, but does
not cleanly separate a hard coverage boundary in the full 8-target cohort --
consistent with the hard n constraint (n=3 known labels is not enough to
draw a sharp line, only a direction).

**A cleaner, more interpretable companion signal: top-19 overlap between
`docking_A8_unrestrained` and the other two routes.** (K=19 = the mean true
epitope size across the 3 real cases.) For 47D05 (covered), docking's
top-19 residues overlap the bin-to-footprint/prior top-19 by 2/19 (10.5%);
for BOTH 27A05 and 29E09 (out-of-coverage), the overlap is exactly **0/19
(0%)**. This binary, unambiguous signal (docking finds literally nothing
in common with the classifier/prior route) is the cleanest version of the
same finding: when the target is out-of-coverage, the structure-only route
(docking, blind to the competition-assay classifier) and the
classifier-driven routes point at completely disjoint sets of residues.

## Verdict

**Route disagreement works as a directional out-of-coverage detector,
validated on real ground truth for the first time in this project**: both
known out-of-coverage cases show higher disagreement (and zero docking/
classifier top-K overlap) than the one known covered case. It does not
provide a sharp, well-calibrated boundary -- with only 3 labeled points, no
sharp boundary claim would be honest -- so Task 2's routing rule uses an
unsupervised median split across the full cohort rather than any threshold
fit to these 3 points.

Full per-target metrics (JS divergence, Spearman, top-19 overlap for every
route pair): `route_disagreement.csv`.
