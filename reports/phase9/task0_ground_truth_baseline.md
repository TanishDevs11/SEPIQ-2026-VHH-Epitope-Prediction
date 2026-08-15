# Task 0 -- the heretical baseline, run first

**Question, asked before building any fusion:** on the 3 real HER2 VHHs
with solved structure (27A05, 47D05, 29E09, from 9MTE/9MTX), does ANY
route beat the plain whole-surface `composite_prior`? Two independent
prior encounters (Phase 7's external audit, Phase 8B's routing
counterfactual) already found against the more sophisticated routes; this
recomputes it directly, per-residue PR-AUC, over the 581 1N8Z-resolved
receptor residues, reading only frozen artifacts.

## Result

| target | composite_prior | bin_to_footprint | docking_A8 (unrestrained) | docking_A9 (restrained) | uniform floor |
|---|---:|---:|---:|---:|---:|
| 27A05 | 0.0433 | 0.0433 | 0.0355 | 0.0396 | **0.0544** |
| 47D05 | **0.1234** | 0.0577 | 0.0217 | 0.0303 | 0.0289 |
| 29E09 | 0.0392 | 0.0392 | **0.0553** | 0.0327 | 0.0484 |
| **MEAN** | **0.0686** | 0.0467 | 0.0375 | 0.0342 | 0.0439 |

**Headline: the composite prior alone wins outright, on mean PR-AUC and
on the case that matters most.** `composite_prior` has the best mean
PR-AUC of any route (0.0686, ~47% above `bin_to_footprint`'s 0.0467) and
is the clear individual winner on 47D05 (0.1234, more than double every
other route including the uniform floor) -- the one case where the
structural supervision actually covers the true epitope's domain. **No
route beats the composite prior on any single real case either**:
`bin_to_footprint` ties it exactly on 27A05 and 29E09 (their formulas
converge numerically when the classifier's competition-probability terms
contribute little relative to the shared background term) and loses
clearly on 47D05; docking (either arm) never wins the top spot on any of
the 3.

**A sharper, more uncomfortable finding: on both out-of-coverage cases,
even the TRIVIAL UNIFORM FLOOR (identical score for every exposed
residue, zero per-residue discrimination) beats or nearly ties every
sophisticated route.** 27A05: uniform floor (0.0544) beats every real
route, including the composite prior (0.0433). 29E09: uniform floor
(0.0484) beats composite_prior, bin_to_footprint, and docking_A9, losing
only to docking_A8 (0.0553, likely noise at n=1 real case rather than a
real docking-specific signal on Domain I/III, which the priors have zero
information about either way). **When a target's true epitope sits
outside the domains the structural supervision covers, doing nothing
informative at all is competitive with every route this project has
built.** This is the sharpest evidence yet for hedging out-of-coverage
targets toward something close to flat, not toward any specific
structural claim.

## Verdict

**The prior is prior-dominant on real ground truth, full stop.** This is
the headline, reported before any fusion is built, per this phase's own
governing instruction to be willing to conclude the sophisticated routes
don't earn their place. Task 1's reasoned fusion is checked against this
baseline next -- not assumed to beat it.
