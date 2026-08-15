# Task 2 -- binary out-of-coverage hedge routing

Phase 8B's cleanest finding was BINARY, not the noisy continuous
disagreement ranking it also produced: the top-19 residues
`docking_A8_unrestrained` (fully structure-only, zero information from
the classifier or the footprint prior) picks overlap the classifier/prior
routes' top-19 by exactly **0% for both known out-of-coverage real cases
and 10.5% for the known covered case** -- a clean binary split, not a
threshold that needed calibrating.

**The trigger used here:** a target is flagged OUT_OF_COVERAGE only when
BOTH `top19_overlap(bin_to_footprint, docking_A8)` AND
`top19_overlap(composite_prior, docking_A8)` are exactly zero -- the
literal, conservative reading of the binary signal (not an average, not a
fitted cutoff). `docking_A9_restrained` is excluded from this check since
its anchor probabilities are built directly from `bin_to_footprint`
(Phase 8B's documented mechanical coupling), so it cannot serve as an
independent corroborating vote.

## Result, all 8 targets

| target | coverage (known) | overlap(bf, A8) | overlap(prior, A8) | flag | decision |
|---|---|---:|---:|---|---|
| ONU24 | unknown | 0.105 | 0.105 | -- | TRUST |
| ONU11 | unknown | 0.105 | 0.000 | -- (mixed, not both zero) | TRUST |
| **27A05** | **OUT_OF_COVERAGE** | **0.000** | **0.000** | **OUT_OF_COVERAGE** | **HEDGE** |
| **29E09** | **OUT_OF_COVERAGE** | **0.000** | **0.000** | **OUT_OF_COVERAGE** | **HEDGE** |
| ONU13 | unknown | 0.000 | 0.000 | OUT_OF_COVERAGE | HEDGE |
| ONU429 | unknown | 0.000 | 0.000 | OUT_OF_COVERAGE | HEDGE |
| ONU23 | unknown | 0.105 | 0.105 | -- | TRUST |
| **47D05** | **COVERED** | **0.105** | **0.105** | -- | **TRUST** |

**3/3 correct on the real cases: both known out-of-coverage VHHs hedge,
the known covered VHH trusts.** Among the blind targets, ONU13 and ONU429
also hedge; ONU24, ONU11, and ONU23 trust.

## What HEDGE/TRUST now controls

Task 0/1 already established that the deployed route is `composite_prior`
alone for every target -- the reasoned fusion lost its ground-truth
check, so there is no separate "fusion" route left to route TRUST targets
toward. **HEDGE and TRUST now differ only in Task 3's spread discipline**:
HEDGE targets get an additional flattening pass (damping any residual
sharp structure the prior still carries) as an extra safety margin,
consistent with Task 0's finding that even a trivial uniform floor beats
every sophisticated route on the 2 known out-of-coverage cases -- and per
Phase 8B's explicit caveat, kept deliberately simple rather than
over-engineered, since the earlier hedge counterfactual found this bought
~0 net PR-AUC on its own.

Full detail: `task2_routing.csv`.
