# Phase 8B: Uncertainty Estimation, Reframed by Phase 7

Phase 7's external audit found this project's structural supervision
(1N8Z=Domain IV, 1S78=Domain II) covers only 2 of HER2's 4 domains. Of the
3 real HER2 nanobodies with solved structure (9MTE/9MTX), 2 (27A05, 29E09)
bind Domain I/III -- OUT-OF-COVERAGE, every route at chance -- and only 1
(47D05) binds a covered domain, recovered only by the VHH-agnostic surface
prior (`reports/phase7_external/README.md`). Phase 8B's job is not to
calibrate a confidence score (n=8 total targets, 3 with known labels, is
far too small to fit anything statistically) but to answer one question:
**can the pipeline detect, without ground truth, when a target is
out-of-coverage, so it hedges instead of confidently mispredicting?**

Everything below reads FROZEN artifacts read-only -- the composite prior
parquet, the bin-classifier checkpoints, Phase 7's docking contact
frequencies, Phase 7 external validation's claim_b predictions. Nothing in
this phase retrains a classifier, regenerates splits/labels, or re-runs
the main docking pipeline. New code: `src/uncertainty.py`.

## Headline: does route disagreement detect out-of-coverage targets?

**Yes, directionally, validated on real ground truth for the first time
in this project.** Three per-residue routes (`bin_to_footprint`,
`composite_prior`, `docking_A8_unrestrained`) were compared pairwise via
Jensen-Shannon divergence for all 8 targets (5 blind + 3 real). The
resulting `route_disagreement_score`:

| target | known coverage | route_disagreement_score |
|---|---|---:|
| ONU24 | unknown (blind) | 0.3111 |
| ONU11 | unknown (blind) | 0.2878 |
| **27A05** | **OUT_OF_COVERAGE** | **0.2856** |
| **29E09** | **OUT_OF_COVERAGE** | **0.2850** |
| ONU13 | unknown (blind) | 0.2849 |
| ONU429 | unknown (blind) | 0.2846 |
| ONU23 | unknown (blind) | 0.2682 |
| **47D05** | **COVERED** | **0.2596 (lowest of all 8)** |

The covered case has the lowest disagreement of all 8 targets; both
out-of-coverage cases sit above it. The effect is directionally real but
modest (a ~0.026 gap against a full-cohort range of 0.052) -- 2 of 5 blind
targets show even higher disagreement than the known out-of-coverage
cases, so this is not a sharp boundary, only a validated direction. A
cleaner companion metric makes the same point unambiguously: the top-19
residues `docking_A8_unrestrained` picks overlap the classifier/prior
routes' top-19 by **0% for both out-of-coverage cases and 10.5% for the
covered case**. Full detail: `task0_route_disagreement.md`,
`route_disagreement.csv`.

## Do the secondary signals corroborate?

| signal | direction on the 3 real cases | usefulness |
|---|---|---|
| Route disagreement (above) | Correct: covered < both out-of-coverage | **Primary** |
| Docking ensemble spread (4 NBB2 members, A9 arm) | Correct, weak margin (47D05=0.0116 < 27A05=0.0128, 29E09=0.0127) | Secondary, weak corroboration |
| RandomForest per-tree P(compete) variance (300-tree deep ensemble) | **Wrong** -- 47D05 (covered) has high variance (0.47), close to the out-of-coverage cases (0.50, 0.47) | Not used -- measures VHH-sequence novelty vs. SEPIQ training, not structural coverage |

Tree variance's failure is a real, reported finding, not a discarded
result: all 3 real external VHHs are far from the SEPIQ training
distribution regardless of which HER2 domain they bind, so this signal
answers a different question than the one Phase 8B needs. Full detail:
`task1_ensemble_signals.md`.

## Per-target confidence ranking (all 8) and the routing rule

**Rule (reasoned, not fit):** median split of `route_disagreement_score`
across the full n=8 cohort. At/above median -> **HEDGE** (fall back to
`composite_prior`); below median -> **TRUST** (use `bin_to_footprint`).
The split point is an unsupervised statistic over all 8 targets and never
looks at the 3 known labels, so this is validated against them, not
calibrated to them.

| rank (1=most confident) | target | coverage | routing decision |
|---:|---|---|---|
| 1 | 47D05 | **COVERED** | **TRUST** |
| 2 | ONU23 | unknown | TRUST |
| 3 | ONU429 | unknown | TRUST |
| 4 | ONU13 | unknown | TRUST |
| 5 | 29E09 | **OUT_OF_COVERAGE** | **HEDGE** |
| 6 | 27A05 | **OUT_OF_COVERAGE** | **HEDGE** |
| 7 | ONU11 | unknown | HEDGE |
| 8 | ONU24 | unknown | HEDGE |

**3/3 correct on real ground truth.** Full detail: `task2_routing_rule.md`,
`routing_decisions.csv`.

## Hedge counterfactual: does it reduce confident-wrong loss?

| target | decision | PR-AUC no hedge | PR-AUC with rule | delta |
|---|---|---:|---:|---:|
| 27A05 | HEDGE | 0.0433 | 0.0433 | ~0 |
| 47D05 | TRUST | 0.0577 | 0.0577 | 0 |
| 29E09 | HEDGE | 0.0392 | 0.0392 | ~0 |
| **mean** | | **0.0467** | **0.0467** | **~0** |

**Essentially zero net PR-AUC change, for an informative reason.** For the
2 correctly-hedged out-of-coverage cases, `composite_prior` and
`bin_to_footprint` are already nearly identical (nothing to trade off --
both are equally uninformative when the structural supervision has zero
information about the true epitope's domain). For the 1 correctly-trusted
covered case, `composite_prior` (0.1234) actually beats `bin_to_footprint`
(0.0577) by more than 2x -- a separate, already-known Phase 7 finding --
but the TRUST decision keeps `bin_to_footprint`, missing that gain.
**Coverage-detection and best-route-selection are different questions
that happen to agree on the hedge direction but not on what TRUST should
mean.** Full detail: `task2_routing_rule.md`, `hedge_counterfactual.csv`.

## The honest limit

This is a **reasoned, ranked, qualitatively-validated rule at n=3 known
labels (8 total targets), not a calibrated one.** No threshold, weight, or
model parameter here was fit to the 3 real cases -- the median split is an
unsupervised statistic over the full 8-target cohort, and every claim
above is stated with its actual margin, not rounded up to "confirmed."
Fitting anything sharper than a direction at this n would be the exact
overfitting this project has avoided since Phase 6/7 (`sepiq-phase6-
adaptation-gate`, `sepiq-phase7-thesis-verdict` memories).

**Connection to Phase 9.** These per-target confidence estimates
(`route_disagreement_score`, the HEDGE/TRUST decision, the ranking) are
the natural input to Phase 9's fusion weighting -- e.g. weighting
`composite_prior` up for HEDGE-flagged targets, or using the confidence
rank to set per-target spread/temperature. The counterfactual above also
argues Phase 9 should weight `composite_prior` more generally on real
external evidence (it wins on all 3 real cases, not just the
out-of-coverage ones), independent of what the coverage-based rule alone
concludes.

## Invariants confirmed

- `src/her2_numbering.py`: byte-identical, no diff this session (last
  touched commit `979730a`, before Phase 8B started).
- Frozen artifacts read-only: `data/processed/splits.parquet`,
  `data/processed/labels.parquet`, `models/checkpoints/*.joblib`,
  `data/reference/her2_residue_prior.parquet`,
  `reports/phase7/docking_contact_frequencies.csv`,
  `reports/phase7_external/claim_b_her2_case_study_predictions.csv` --
  all read, none regenerated or modified.
- `import src.uncertainty` succeeds; `pytest -q`: 43/43 passed (no new
  tests added this phase -- `src/uncertainty.py` is a read-only analysis
  layer over already-tested frozen artifacts and already-tested functions
  in `src/priors.py`, `src/bin_classifier.py`, `src/structure/dock.py`,
  reused directly rather than reimplemented).
- No heavy caches staged: `data/processed/structures/`, `models/
  checkpoints/`, `data/external/structures_vhh_fold/` remain gitignored
  (checked with `git check-ignore -v`); only small CSVs/markdown under
  `reports/phase8b/` and `src/uncertainty.py` were committed.
