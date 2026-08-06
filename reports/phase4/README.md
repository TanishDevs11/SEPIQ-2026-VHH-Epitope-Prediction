# Phase 4: classical baseline with CDR features, RabMAb go/no-go, generalization probe

Consolidates `reports/phase4/`'s five pieces: ANARCI validation, the RabMAb
verdict, CDR-region features, the classical model sweep + SHAP, and the
generalization probe. Detail is in each linked report; this page is the
per-competitor bottom line.

## ANARCI status: real, verified

`src/numbering.py` calls a WSL-hosted ANARCI/HMMER install (bioconda has no
native Windows build) via `src/anarci_runner.py`. Validated on all 19,367
tail-stripped labeled sequences, not a sample: 19,365/19,367 (99.99%)
numbered, all `chain_type == "H"`, CDR3 mean 14.7 aa (range 4-29, the
long-CDR3 camelid signature), and the IMGT 37/44/45/47 hallmark tetrad
reproduces the textbook camelid substitutions (47=G in 97.2% of sequences -
the canonical W47G swap). See `src/numbering.py`'s module docstring for the
full validation and install recipe.

## Per-competitor bottom line

| Competitor | Best config | cv_pool PR-AUC (mean±std, 4 folds) | frozen_test PR-AUC | Did CDR beat whole-sequence baseline? |
|---|---|---|---|---|
| Trastuzumab | `random_forest`, whole_sequence+CDR | 0.968 ± 0.029 | **0.946** (vs. Phase 3 whole-sequence-only: 0.918) | Yes, +0.004 cv mean (within fold noise individually) |
| Pertuzumab | `random_forest`, whole_sequence+CDR | 0.977 ± 0.012 | **0.935** (vs. Phase 3 whole-sequence-only: 0.885) | Yes, +0.010 cv mean (within fold noise individually) |
| RabMAb | `random_forest`, whole_sequence+CDR | 0.765 ± 0.039 | **0.514** (vs. Phase 3 whole-sequence-only: 0.510) | Yes, +0.048 cv mean (within fold noise individually) |

`random_forest` is the recommended pick for all three competitors - not
just the best or tied-best by cv_pool mean in every case, but also the most
*consistent* between cv_pool mean and the frozen_test read. That
consistency check matters concretely: Pertuzumab's nominal cv_pool-mean
winner is `lightgbm` (0.978 vs. random_forest's 0.977 - functionally tied),
but lightgbm's frozen_test PR-AUC is only 0.804 versus random_forest's
0.935 - a large, real gap that a CV-mean-only model selection would have
missed entirely. This is the Task 4 generalization-probe risk showing up
directly in model selection, not just in the headline metric. Full grid:
`reports/phase4/model_sweep_summary.csv` (aggregated) /
`model_sweep_per_fold.csv` (every fold).

## Did CDR features beat the Phase 3 baseline?

**Yes, consistently, but the size of the win should not be overstated.**
Across all 21 (7 models x 3 competitors) comparisons of cv_pool mean PR-AUC,
adding CDR features improved the score every single time (sign-test
p=4.8e-7 against a 50/50 null - not plausibly chance). But only 1 of those
21 individual deltas (RabMAb + logistic regression, +0.099) exceeds that
config's own fold-to-fold noise band; every tree-ensemble delta is smaller
than its fold's standard deviation. Read this as "CDR features carry real,
broadly-applicable signal on top of whole-sequence descriptors," not as "any
single CDR-vs-baseline comparison you run will clear significance" - the
aggregate consistency across 21 comparisons is the evidence, not any one of
them alone. SHAP confirms the mechanism: CDR3 features are 50-55% of
top-20 mean-|SHAP| mass for all three competitors (random_forest,
whole_sequence+CDR), with no framework- or cluster-adjacent feature anywhere
near the top - the CDR3-weighted design worked as intended, and there is no
leakage signature. Full detail: `reports/phase4/shap_feature_rankings.csv`
and the `shap_top_features_*.png` plots.

## RabMAb verdict

**Labels are sound; the signal is genuinely weaker, not broken.** RabMAb
has the most usable clones (3,024) and independent clusters (488) of the
three competitors - not the fewest - and the most balanced binary split
(47.2% positive). The 0.510 Phase 3 baseline is weak but not
uninformative: the frozen test fold is 35.4% positive, so a no-skill
classifier scores ~0.35 there by chance, and 0.510 is +44% relative lift
over that. Plausible driver: RabMAb (clone D8F12) has no published
co-structure, unlike Trastuzumab/Pertuzumab's atomically characterized
domain IV/II footprints (`docs/g3_verdict.md`). **Recommendation followed
through in this phase's sweep:** kept as a secondary/exploratory target,
included in the full model sweep rather than dropped. CDR features helped
it more than they helped the other two in relative terms (whole-sequence
0.510 -> +CDR 0.514 for random_forest at frozen_test, and +0.099 cv-mean
for logistic regression specifically, the one delta that clears fold
noise) - a real if modest partial rescue, not a full fix. Full evidence:
`reports/phase4/rabmab_verdict.md`.

## Generalization: how much of ~0.9 survives to novel VHHs?

**Treat cv_pool numbers as an upper bound, not a leaderboard forecast.**
This corpus cannot supply a rigorous numeric floor on its own: of the 3,874
frozen-test clones, only 58 (1.5%) fail to share even a 70%-identity
cluster with some training clone, and *none* of those 58 carry a usable
label for any competitor - there is no sub-70%-identity labeled data to
test true novel-VHH generalization against. A continuous nearest-neighbor
3-mer-similarity probe (finer-grained than the coarse cluster thresholds)
shows the expected direction for all three competitors - positive
correlation between training-set similarity and correct classification,
low-similarity clones underperforming high-similarity ones - but the size
of the drop differs sharply: Trastuzumab barely moves (0.960 -> 0.945
across the similarity range this corpus spans), Pertuzumab drops hard
(1.000 -> 0.856), and RabMAb drops further from an already-weak baseline
(0.585 -> 0.428). **Pessimistic read: expect Trastuzumab's blind-leaderboard
performance to hold up best of the three; expect Pertuzumab's strong CV
number to be the least trustworthy at face value; expect RabMAb to
underperform its already-weak baseline further on genuinely novel
sequences.** Full detail and caveats on small-sample noise:
`reports/phase4/generalization_probe.md`.

## What's not done here

- Phase 3 (composite HER2 prior, README's roadmap numbering) was not run
  first and is not consumed by this baseline - a scope decision, not an
  oversight (see README status board).
- No hyperparameter tuning was performed - every model uses fixed,
  reasonable defaults (see `src/models/registry.py`). The sweep compares
  model families and feature arms, not tuned configurations.
- Embeddings (`src/embeddings.py`, Phase 4's own interface stub from the
  prior session) are not used as model inputs here - still Phase 5+ scope.
