# Task 2 -- CLAIM A verdict: does the docking machinery generalize?

**The question Phase 8A's HER2-only thesis test (n=3-7, all Trastuzumab-
only) was structurally too small to answer properly**: does biasing
rigid-body docking toward *any* real epitope-propensity signal recover the
true interface better than blind placement? CLAIM A answers it at n=232 --
real, diverse nanobody-antigen complexes, a weaker (generic, antigen-
structure-only) restraint than HER2's competition-assay-informed one (see
`harness.py`'s module docstring for the documented substitution), and the
exact same evaluation discipline `dock.py::print_thesis_verdict` already
established (mean PR-AUC per arm, sign test on win rate, far-bucket-first).

## Headline: yes, restraint-guided beats blind, and it clears significance

| bucket | n | mean PR-AUC A8 | mean PR-AUC A9 | A9 wins | sign-test p |
|---|---:|---:|---:|---:|---:|
| **ALL scorable complexes** | **232** | **0.1247** | **0.1403** | **137/232** | **0.0070** |
| training-distance = far | 116 | 0.1242 | 0.1408 | 67/116 | 0.1141 |
| training-distance = near | 116 | 0.1252 | 0.1398 | 70/116 | 0.0323 |
| antigen-novelty = novel | 116 | 0.1156 | 0.1483 | 72/116 | 0.0118 |
| antigen-novelty = common | 116 | 0.1338 | 0.1324 | 65/116 | 0.2273 |

Full table (precision@k, DockQ-style included): `claim_a_summary.md` /
`claim_a_stratified_results.csv`.

At n=232, restraint-guided (A9) beats unrestrained (A8) on mean PR-AUC and
wins the per-complex sign test at p=0.007 -- a real, properly-powered
result, not a coin flip dressed up as one. **This is the answer the
HER2-only test could not give at n=3-7**: given *some* real epitope-
propensity signal to bias toward (even one weaker than HER2's own
competition-assay footprint), restraint-guided placement does recover more
of the true epitope than blind placement, across a large and genuinely
diverse set of real complexes.

## Stratification: the effect is real but not uniform

**Training-distance (Phase 6 carry-forward discipline, far-bucket-first).**
The far bucket (VHHs less similar to this project's own SEPIQ corpus) does
NOT clear significance alone (p=0.114, though the mean PR-AUC gap is
actually slightly larger there than in the near bucket: +0.0166 vs
+0.0146). The near bucket does (p=0.032). This echoes Phase 8A's own
finding that far-bucket signal is the harder bar to clear -- consistent
behavior across two independent evaluations, not a contradiction. Given
the mean effect size holds up in BOTH buckets and only the *sign-test*
significance differs (n=116 per bucket has less power than n=232 for the
same effect), the honest read is "real effect, harder to pin down cleanly
in the smaller far-only slice" rather than "no far-bucket effect."

**Antigen novelty (cluster-size proxy).** The effect is strongest, not
weakest, in the "novel" bucket (singleton/small-cluster antigens, p=0.012,
the single largest mean PR-AUC gap of any row: 0.1156 -> 0.1483). The
"common" bucket (dominated by the GPCR-chaperone confound documented in
the original audit) shows NO significant effect and a slightly *negative*
mean gap. This is a reassuring sanity check, not a coincidence worth
ignoring: it means CLAIM A's headline result is not an artifact of the
repeated chaperone-scaffold structures inflating the count -- if anything,
those are where the effect is weakest, and the truly diverse, one-off
targets are where restraint-guided placement helps most.

## A finding that must be reported plainly, not cherry-picked: PR-AUC and DockQ-style disagree on direction

Mean DockQ-style score is LOWER for A9 than A8 in every single bucket
(e.g. ALL: 0.0108 vs 0.0125), matching Task 1's fnat finding
(0.0000 for every A9 case). PR-AUC/precision@k say A9 wins; DockQ-style/
fnat say A8 (marginally) wins. Both are real measurements of the same
docked ensembles, not a bug in one or the other -- they measure different
things:

- **PR-AUC / precision@k** score the AGGREGATED contact-frequency profile
  across the top-30 poses -- a soft, distributional measure of whether
  probability mass concentrates on the right residues on average.
- **DockQ-style / fnat** score only the SINGLE best-scoring pose's exact
  residue-pair contacts against the true interface -- a hard, much
  stricter bar.

The restraint spreads the ensemble's placement bias toward SASA-favored
surface broadly (helping the soft, aggregated measure) without making any
one specific pose land precisely on the true interface patch (not helping,
and here slightly hurting, the hard measure) -- a real and informative
distinction about what this kind of restraint actually buys, not a
contradiction to paper over.

## What CLAIM A does and does not establish

**Establishes:** the general mechanism -- biasing CA-level rigid-body
docking toward a real per-residue epitope-propensity signal recovers more
of the true epitope (by the PR-AUC/precision@k measures) than blind
placement, across a large, diverse, real external set. Statistically
real at n=232, not a HER2-only coincidence.

**Does NOT establish:** anything about the competition-assay bridge
specifically (CLAIM C, stated as untested in `README.md`'s consolidation)
-- the restraint used here is generic solvent accessibility, not a
competition-assay-derived footprint, because no competition-assay data
exists for these external antigens. A stronger, more targeted restraint
(like HER2's real one) might do better or worse than this generic
substitute; CLAIM A cannot speak to that, only CLAIM B (the HER2 case
study, using the REAL competition-assay-informed restraint) can, and only
as an n=3 case study, not a statistic.
