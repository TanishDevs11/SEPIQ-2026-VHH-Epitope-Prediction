# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-15 — Phase 8B: uncertainty estimation, reframed by Phase 7

**What happened.** Phase 7's external audit (2026-08-14) left a sharp,
actionable question: can the pipeline detect, without ground truth, when
a target's true epitope sits outside the 2 HER2 domains this project's
structural supervision covers, so it hedges instead of confidently
mispredicting? With only 3 real labeled cases (27A05/29E09 out-of-coverage
Domain I/III, 47D05 covered Domain II) and 5 blind targets, this phase was
explicitly scoped to RANK and ROUTE, never to CALIBRATE a threshold to
n=3 — the exact overfitting this project has avoided since Phase 6/7.

**Task 0 (route disagreement, the headline).** Built `src/uncertainty.py`:
4 per-residue routes (`composite_prior`, `bin_to_footprint`,
`docking_A8_unrestrained`, `docking_A9_restrained`) for all 8 targets,
read entirely from frozen Phase 7 artifacts (prior parquet, bin-classifier
checkpoints, docking contact frequencies, claim_b predictions) — nothing
retrained. Jensen-Shannon divergence between routes gives a
`route_disagreement_score` per target. **Result, validated on real ground
truth for the first time this project has had labels to validate
against:** the one known covered case (47D05) has the LOWEST disagreement
of all 8 targets; both known out-of-coverage cases sit above it. The
effect is directionally real but modest (2 of 5 blind targets show even
higher disagreement than the known out-of-coverage cases) — reported
honestly as a direction, not oversold as a sharp boundary. A cleaner
companion metric makes the same point unambiguously binary: docking's
top-19 residues overlap the classifier/prior routes' top-19 by exactly 0%
for both out-of-coverage cases vs. 10.5% for the covered case.

**Task 1 (corroborating signals).** Two cheap ensemble-derived signals,
neither requiring retraining: RandomForest per-tree P(compete) variance
(the deployed checkpoints are already 300-tree deep ensembles) and
docking contact-frequency variance across the NBB2 4-member structural
ensemble (re-running `dock.py`'s own frozen `dock_one_arm` once per single
ligand member instead of once per pooled ensemble — no new docking code).
Docking ensemble spread weakly corroborates Task 0's direction (47D05
lowest of the 3 real cases, small margin). Tree variance does NOT
corroborate — a genuine negative result: all 3 real external VHHs show
high tree variance regardless of coverage, because this signal tracks
distance from the SEPIQ training distribution, not structural domain
coverage. Kept and reported as a distinct finding, explicitly excluded
from the routing rule rather than silently discarded.

**Task 2 (the routing rule).** HEDGE/TRUST via an unsupervised MEDIAN
SPLIT of `route_disagreement_score` across the full 8-target cohort — the
split point never looks at the 3 known labels, so the rule is validated
against them, not fit to them. Gets 3/3 real cases right (47D05 TRUST,
27A05/29E09 HEDGE). The hedge counterfactual (PR-AUC on the 3 real cases,
with vs. without the hedge) came back essentially flat (~0.0000 mean
delta) — and the reason is itself the interesting result, not a dead end:
for the 2 correctly-hedged out-of-coverage cases, `composite_prior` and
`bin_to_footprint` are already near-identical predictions (nothing to
trade off when the structural supervision has zero information about the
true domain), while the 1 correctly-trusted covered case is exactly the
one where `composite_prior` (0.1234) beats `bin_to_footprint` (0.0577) by
2x — a gain the TRUST branch misses, because "is this target
out-of-coverage" and "which route has the best PR-AUC here" turn out to
be different questions on this evidence. Recorded plainly as a limit of
what a purely coverage-based routing rule can capture, and flagged for
Phase 9's fusion weighting to account for.

**Task 3 (consolidation).** `reports/phase8b/README.md` ties the three
tasks together; main README status board and top status line updated;
invariants reconfirmed (`her2_numbering.py` untouched, all consumed
artifacts read-only, `pytest -q` 43/43, heavy caches still gitignored).

**Net assessment.** Route disagreement is a real, validated (if modest)
out-of-coverage signal — the first uncertainty method in this project
with actual ground truth behind its validation rather than only internal
CV. The routing rule built from it makes defensible, ground-truth-correct
decisions on all 3 known cases, but does not by itself improve PR-AUC on
them — a genuinely useful negative result about the difference between
"knowing you're uncertain" and "knowing what to do instead," worth
carrying into Phase 9 rather than glossing over.
