# Task 3 -- spread discipline and flooring (heavy calibration skipped)

## Why calibration is skipped

G5 (`docs/gates.md`) resolved the Track A metric as **PR-AUC**, a
rank-based measure of per-residue probabilities. Isotonic regression or
Platt scaling reshape a score's absolute magnitude to match an observed
frequency, but preserve rank order exactly (isotonic) or via a monotone
transform (Platt) -- neither changes which residue outranks which. On a
purely rank-based metric with only 3 real labeled targets to calibrate
against (and n=3 is explicitly too small to fit anything, per this
phase's hard rule), heavy calibration would cost real engineering effort
for a transform PR-AUC cannot reward. Skipped, documented rather than
silently omitted.

## What IS applied: spread discipline

Two real, metric-relevant transforms, both already established
conventions in this project (`src/submit.py`'s
`EXPOSED_PROB_FLOOR`/`EXPOSED_PROB_CEILING`):

1. **Clip every exposed-residue probability to `[0.01, 0.95]`** -- never
   exactly 0 or 1. Buried residues stay hard-masked at exactly 0.0 (the
   exposure mask is a real structural fact, not a probability estimate).
   At n=7 scored targets, a single exactly-wrong extreme prediction is
   punished far harder than a merely unconfident one; this floor/ceiling
   bounds that downside without touching PR-AUC's ranking.
2. **For HEDGE (flagged out-of-coverage) targets, an additional
   flattening pass**: any exposed-residue score above the target's own
   95th percentile is clamped down to that percentile before the
   floor/ceiling clip. Since the deployed route is `composite_prior`
   alone for every target (Task 0/1), this damps whatever residual sharp
   structure the VHH-agnostic prior still carries on a target the
   pipeline has already flagged as having zero real information to place
   it precisely -- confident-wrong is the worst outcome under this
   project's own standing analysis, and Task 0 found even a perfectly
   flat uniform floor is competitive with every route on real
   out-of-coverage cases, so damping toward flatter is evidence-backed,
   not just cautious by default.

## Effect, checked directly

`composite_prior` is VHH-agnostic, so its raw shape is identical across
targets; the flattening pass is the only source of difference between a
HEDGE and a TRUST target's final distribution:

| | raw max | final max (TRUST) | final max (HEDGE) |
|---|---:|---:|---:|
| composite_prior, all targets | 0.6414 | 0.6414 | **0.5592** |

HEDGE targets have their peak probability pulled down by ~13% relative
(0.6414 -> 0.5592); TRUST targets keep the prior's natural shape
unchanged. This does not, and is not expected to, move PR-AUC by itself
(clipping/flattening a monotone-preserving transform under a purely
rank-based metric changes little to nothing in expectation -- the ~0
hedge-counterfactual delta Phase 8B already found is the honest
expectation here too). It is retained anyway as the metric-appropriate
hedge on the actual submission, not because it is proven to help PR-AUC,
but because it is the metric-safe way to express "this pipeline is not
confident here" without discarding the prior's real (if imperfect)
signal. Kept deliberately simple -- Phase 8B's own caveat against
over-engineering this step is followed literally: one percentile clamp,
no per-residue reweighting, no additional model.
