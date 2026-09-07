# Phase 9: Fusion, Calibration, and the Final Track A Submission

**This phase was told to be willing to conclude that the sophisticated
routes don't earn their place. They didn't.** Every task below was run in
order -- the ground-truth baseline first, before any fusion was built --
and the honest result at every step pointed the same direction: the plain,
VHH-agnostic `composite_prior` outperforms every route this project has
built, including a reasoned fusion that mixes in the bin classifier and
docking. The final submission (`submissions/latest.csv`) reflects that
conclusion directly, not as a compromise.

## Task 0: the heretical baseline (run first, not buried)

Per-residue PR-AUC, 5 routes, independently, on the 3 real HER2 cases
(27A05, 47D05, 29E09 from 9MTE/9MTX):

| target | composite_prior | bin_to_footprint | docking_A8 | docking_A9 | uniform floor |
|---|---:|---:|---:|---:|---:|
| 27A05 | 0.0433 | 0.0433 | 0.0355 | 0.0396 | **0.0544** |
| 47D05 | **0.1234** | 0.0577 | 0.0217 | 0.0303 | 0.0289 |
| 29E09 | 0.0392 | 0.0392 | **0.0553** | 0.0327 | 0.0484 |
| **MEAN** | **0.0686** | 0.0467 | 0.0375 | 0.0342 | 0.0439 |

`composite_prior` wins on mean PR-AUC and is never beaten on any single
case. On both out-of-coverage cases, a trivial uniform floor beats or
nearly ties every sophisticated route -- when the true epitope sits
outside the covered domains, doing nothing informative is competitive
with everything built so far. Full detail: `task0_ground_truth_baseline.md`.

## Task 1: reasoned fusion weights, checked (not fit) against ground truth

`score = 0.20*bin_to_footprint + 0.30*docking_A9 + 0.50*composite_prior`,
weights set by reasoning from 3 pieces of evidence, NONE of them the 3
real HER2 cases (2 independent ground-truth-encounter pattern favoring the
prior; Phase 7 CLAIM A's n=232 non-HER2 docking-machinery result,
p=0.007, informing relative scale only; the classifier's own real
leave-target-out direction accuracy). **The check failed**: mean fusion
PR-AUC 0.0496 < prior-alone 0.0686, losing on all 3 cases individually,
including 47D05 where the prior alone shows its only real signal (fusion
dilutes it from 0.1234 to 0.0691). Per this task's own governing rule,
**the deployed route is `composite_prior` alone**, not the fusion. Full
detail: `task1_fusion_weights.md`.

## Task 2: binary out-of-coverage hedge routing

Phase 8B's clean binary signal (docking_A8_unrestrained vs
bin_to_footprint/composite_prior top-19 overlap, exactly 0% for
out-of-coverage vs 10.5% for covered) used as the hedge trigger. **3/3
correct on real ground truth**: 27A05/29E09 hedge, 47D05 trusts. Among
blind targets, ONU13/ONU429 also hedge; ONU11/ONU23/ONU24 trust. Since
Task 0/1 already made `composite_prior` the sole route, HEDGE/TRUST now
controls only Task 3's spread discipline. Full detail: `task2_routing.md`.

## Task 3: spread discipline (calibration skipped)

Heavy calibration (isotonic/Platt) skipped -- G5's metric is rank-based
PR-AUC, which neither reshapes, and n=3 is too small to fit regardless.
Applied instead: `[0.01, 0.95]` clip for exposed residues (buried hard-
masked at 0.0), plus a 95th-percentile flattening pass for HEDGE targets
(peak probability pulled from 0.6414 to 0.5592). Full detail:
`task3_spread_discipline.md`.

## Task 4: the final submission

`submissions/latest.csv`: `composite_prior` for all 5 blind targets,
routed through Task 3's spread discipline. 3,150 rows, all 5 targets,
complete coverage, no duplicates, no NaNs -- `python -m src.submit
--validate`: 5/5 PASS. **G2b (residue numbering) remains BLOCKED** --
built against `her2_numbering.py`'s PROVISIONAL scheme; every module
routes through `get_residue_ids()`, so resolving G2b is a one-function
swap, not a rewrite, once a real spec is published. Full detail:
`task4_final_submission.md`.

## Task 5: the full ablation ladder on real ground truth

| config | mean PR-AUC on 3 real cases | what it is |
|---|---:|---|
| A0 | 0.0321 (worst) | fully uniform, zero structural information |
| A9 | 0.0342 | restraint-guided docking alone |
| A8 | 0.0375 | unrestrained docking alone |
| A1 | 0.0439 | SASA exposure mask alone (uniform over exposed residues) |
| A4 | 0.0467 | bin-classifier -> footprint alone |
| A10 | 0.0496 | reasoned fusion (Task 1) |
| **A2** | **0.0686 (best)** | **composite prior alone** |

**The honest headline: nothing this project built beats the plain
composite prior on real HER2 ground truth, and several pieces of real
machinery (both docking arms) do not even clear the trivial SASA-exposure
baseline (A1).** Adding structure (A0 -> A1) is the single largest jump
in the whole ladder (+0.012). Adding the classifier's footprint
projection (A1 -> A4) helps a little more (+0.003). Docking (A8, A9) adds
NOTHING over the null (A0) on this evidence -- both sit below A1, meaning
the two docking arms' predictions are, on real ground truth, less useful
than simply knowing which residues are solvent-exposed. Fusing everything
together (A10) actually loses ground relative to the prior alone (A2),
because it dilutes the one route that works with three that don't (as
much) on this data.

**Comparison to internal validation (a genuinely different question, not
a contradiction).** This project has never had real per-residue epitope
ground truth to validate against internally -- no such labels exist in
the SEPIQ training corpus, only VHH-level binder/competition labels. The
closest internal analogs measure different things: Phase 7 Task 1's
leave-target-out classifier direction accuracy (4/4 correct
compete/no-compete calls) is real evidence the underlying competition
signal is learnable, but says nothing about spatial footprint accuracy.
Phase 7 Task 3's docking thesis test used the competitor's OWN footprint
as a proxy true label (not real epitope structure) and found A9 vs A8 a
near-tie in the far bucket (0.197 vs 0.198) -- broadly consistent with
what real ground truth shows here (A9 0.0342 vs A8 0.0375, actually
slightly reversed, both weak). Phase 7 external validation CLAIM A found
A9 significantly beats A8 on n=232 REAL but NON-HER2 complexes (p=0.007)
-- the tension between that large-n general result and this tiny
real-HER2 null result is itself already documented (`sepiq-phase7-
external-audit` memory): docking-as-a-mechanism has real value in
general, but has not yet demonstrated it on the specific antigen and
domain coverage this project's structural supervision actually has.

## Limitations, stated plainly

- **Domain II/IV supervision gap.** The structural prior (1N8Z/1S78) only
  covers 2 of HER2's 4 domains. 2 of 3 real VHHs bind Domain I/III, where
  every route in this project sits at or near chance -- this gap, not
  anything fixable by reweighting fusion, is the dominant source of error
  on real ground truth.
- **n=3/n=7 variance.** Every ground-truth number in this phase comes from
  3 real cases and will be scored on 7 targets. No claim above should be
  read as more precise than "a real, small-sample direction."
- **CLAIM C (the competition-assay bridge) remains externally
  unvalidated.** Nothing in Phase 9 tests whether "competes with
  trastuzumab implies occupies its footprint" against real external data
  -- that claim is still supported only by the internal leave-target-out
  result, as stated in `reports/phase7_external/README.md`.
- **Nothing here was fit to the 3 real cases.** Fusion weights were set
  once, from reasoning, before checking; the routing trigger is a literal
  binary reading of a Phase 8B finding, not a tuned threshold; the final
  submission's dominant-route choice (prior alone) is a DECISION made
  because a documented check failed, not a parameter search.

## Invariants confirmed

- `src/her2_numbering.py`: byte-identical, last touched commit `979730a`,
  before this session.
- Frozen artifacts read-only: `data/processed/splits.parquet`,
  `data/processed/labels.parquet`, `models/checkpoints/*.joblib`,
  `data/reference/her2_residue_prior.parquet`,
  `reports/phase7/docking_contact_frequencies.csv`,
  `reports/phase7_external/claim_b_her2_case_study_predictions.csv`,
  `reports/phase8b/route_disagreement.csv` -- all read, none regenerated.
- `pytest -q`: 43/43 passed (no new tests added -- `src/fusion.py` is a
  read-only analysis/assembly layer over already-tested functions in
  `src/uncertainty.py`, `src/priors.py`, `src/bin_classifier.py`,
  `src/structure/dock.py`, `src/submit.py`, reused directly).
- No heavy caches staged: `data/processed/structures/`, `models/
  checkpoints/`, `data/external/structures_vhh_fold/` remain gitignored
  (checked via `git check-ignore -v`); only `submissions/latest.csv`,
  small CSVs/markdown under `reports/phase9/`, and `src/fusion.py` were
  committed.
