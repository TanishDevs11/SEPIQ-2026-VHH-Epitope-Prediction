# Task 2 -- the routing rule and its hedge counterfactual

**Rule (reasoned, not fit).** `route_disagreement_score` (Task 0) is split
at its own MEDIAN across the full n=8 cohort (5 blind + 3 real) --
0.28495. Targets at or above the median: **HEDGE** (fall back to
`composite_prior`, the evidence-backed safe floor per Phase 7's external
audit -- it is what recovered the only real signal among the 3 known
cases). Targets below the median: **TRUST** (use the sharp
`bin_to_footprint` prediction). The median is computed over the whole
cohort, not fit to the 3 labeled points, so this is a rule VALIDATED
against real ground truth, not calibrated to it (the hard n constraint
this phase operates under).

## Applied to all 8 targets

| target | coverage | route_disagreement_score | confidence rank (1=most confident) | routing decision |
|---|---|---:|---:|---|
| 47D05 | **COVERED** | 0.2596 | 1 | **TRUST** |
| ONU23 | unknown | 0.2682 | 2 | TRUST |
| ONU429 | unknown | 0.2846 | 3 | TRUST |
| ONU13 | unknown | 0.2849 | 4 | TRUST |
| 29E09 | **OUT_OF_COVERAGE** | 0.2850 | 5 | **HEDGE** |
| 27A05 | **OUT_OF_COVERAGE** | 0.2856 | 6 | **HEDGE** |
| ONU11 | unknown | 0.2878 | 7 | HEDGE |
| ONU24 | unknown | 0.3111 | 8 (least confident) | HEDGE |

**Validated on the 3 real cases: correct in all 3.** Both known
out-of-coverage cases (27A05, 29E09) fall above the median and get HEDGE;
the one known covered case (47D05) is the single most-confident target of
all 8 and gets TRUST. This is the strongest form of the Task 0 result
restated as an actionable decision.

## Hedge counterfactual (does it reduce confident-wrong loss?)

| target | routing decision | PR-AUC, bin_to_footprint always (no hedge) | PR-AUC, with routing rule | delta |
|---|---|---:|---:|---:|
| 27A05 | HEDGE | 0.04333 | 0.04332 | -0.00002 |
| 47D05 | TRUST | 0.05767 | 0.05767 | 0.00000 |
| 29E09 | HEDGE | 0.03920 | 0.03921 | +0.00001 |
| **mean** | | **0.04674** | **0.04674** | **~0.00000** |

**Honest answer: essentially zero net effect on PR-AUC, and the reason why
is itself informative, not a failure of the rule.**

1. **For the 2 correctly-hedged out-of-coverage cases, `composite_prior`
   and `bin_to_footprint` are already nearly IDENTICAL predictions**
   (27A05: 0.0433 vs 0.0433; 29E09: 0.0392 vs 0.0392, exactly equal).
   Hedging changes almost nothing here because there was nothing to trade
   off -- both routes are equally uninformative on a target the structural
   supervision has no information about, exactly as Phase 7's external
   audit found ("every route sits at its own base rate"). The routing
   rule correctly identifies these targets as low-confidence; it just
   cannot manufacture signal that doesn't exist in either route.
2. **For the one correctly-trusted covered case (47D05), `composite_prior`
   (0.1234) is actually MORE THAN DOUBLE `bin_to_footprint` (0.0577)** --
   a real, Phase-7-established finding (`reports/phase7_external/README.md`:
   "recovered only by the simplest VHH-agnostic composite prior... NOT by
   the bin-to-footprint route"). Because the routing rule's TRUST action
   keeps `bin_to_footprint`, it misses this gain on the one target where a
   route swap would have helped most.

**The real lesson: coverage-detection and route-selection are two
different questions that happen to point the same direction on 2 of 3
cases but not the third.** Route disagreement correctly answers "is this
target structurally out-of-coverage" (Task 0/here, validated 3/3). It does
NOT automatically answer "which route has the best PR-AUC for this
target" -- on this n=3, `composite_prior` is the single best route for
ALL THREE real cases (tied for 27A05/29E09, clearly best for 47D05), a
separate empirical fact from Phase 7's external audit that this routing
rule, built purely from coverage-disagreement, does not currently exploit
for the TRUST branch. A future Phase 9 fusion step should weight toward
`composite_prior` more generally on real external evidence, independent
of whatever this rule concludes about coverage.

**What this rule is good for, honestly stated:** flagging which targets
the pipeline should NOT be confident about (validated, real signal,
useful for reporting and for Phase 9 fusion weighting) -- not, by itself,
a PR-AUC-improving submission modification on this n=3 evidence. Full
detail: `hedge_counterfactual.csv`, `routing_decisions.csv`.
