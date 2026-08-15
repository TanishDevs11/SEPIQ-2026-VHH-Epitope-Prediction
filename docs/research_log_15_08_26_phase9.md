# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-15 (continued) — Phase 9: fusion, calibration, and the final submission

**What happened.** Phase 9 was explicitly told to be willing to conclude
the sophisticated routes (bin classifier, docking) don't earn their
place. Built `src/fusion.py` on Phase 8B's frozen route builders and ran
every task in the order the brief specified: the ground-truth baseline
FIRST, before any fusion was built, so the result couldn't be buried under
a more flattering fusion number.

**Task 0.** Scored `composite_prior`, `bin_to_footprint`, both docking
arms, and a trivial uniform floor independently on the 3 real HER2 cases.
`composite_prior` won outright — best mean PR-AUC (0.0686), never beaten
on any single case, more than double every other route on 47D05 (the one
covered case). Sharper finding: on both out-of-coverage cases, a trivial
uniform floor beat or nearly tied every sophisticated route — when the
true epitope sits outside covered domains, doing nothing informative is
competitive with everything this project has built.

**Task 1.** Set fusion weights (`W_PRIOR=0.50, W_DOCK=0.30, W_BIN=0.20`)
by reasoning from 3 pieces of evidence, none of them the 3 real cases —
the accumulated pattern across two ground-truth encounters, Phase 7 CLAIM
A's n=232 non-HER2 docking-machinery result (p=0.007, informing relative
scale only), and the classifier's own real leave-target-out direction
accuracy. Checked, never tuned, against Task 0's baseline: the fusion
LOST on all 3 cases and the mean (0.0496 vs 0.0686) — mixing in the two
weaker routes actively hurt even the one case where the prior alone
works. Per the task's own governing rule, adopted the simpler
prior-dominant config as the deployed route instead of re-weighting to
pass.

**Task 2.** Operationalized Phase 8B's binary out-of-coverage signal
(0% vs 10.5% top-19 overlap) as a literal AND-of-two-zero-overlaps
trigger — 3/3 correct on real cases. Since Task 0/1 already collapsed the
route choice to prior-alone, HEDGE/TRUST now controls only Task 3's
spread discipline rather than a route decision.

**Task 3.** Skipped isotonic/Platt calibration (G5's metric is rank-based
PR-AUC, which neither reshapes; n=3 is too small to fit regardless) and
documented why. Applied `[0.01, 0.95]` exposed-residue clipping plus a
95th-percentile flattening pass for HEDGE targets as the metric-safe
"not confident here" signal.

**Task 4.** Regenerated `submissions/latest.csv`: `composite_prior` for
all 5 blind targets, routed through Task 3's spread discipline. 3,150
rows, 5/5 `submit.py --validate` checks pass. G2b (residue numbering)
flagged prominently as still BLOCKED — built against the provisional
scheme, a one-function swap once a real spec exists.

**Task 5.** Full ablation ladder (A0 through A10) on real ground truth
was the sharpest result of the day: A0 (uniform, 0.0321) < A9 (0.0342) <
A8 (0.0375) < A1 (SASA-mask alone, 0.0439) < A4 (bin-to-footprint,
0.0467) < A10 (full fusion, 0.0496) < A2 (composite prior alone, 0.0686,
best). **Neither docking arm clears the trivial SASA-exposure baseline
on real ground truth** — knowing which residues are solvent-exposed
outperforms this project's entire docking pipeline on the 3 real cases
available. Consolidated in `reports/phase9/README.md`; connected honestly
to internal validation (a genuinely different question — no real
per-residue ground truth ever existed internally to validate against) and
to the still-open limitations (Domain II/IV supervision gap, n=3/n=7
variance, CLAIM C externally unvalidated).

**Net assessment.** This phase did what it was told to be willing to do:
concluded, on real ground truth tested first and never fit to, that the
sophisticated machinery this project spent Phase 7/8A/8B building does
not earn its place in the final submission. The composite prior — the
cheapest, earliest, most VHH-agnostic piece of this pipeline — is what
ships. Nothing was tuned to reach that conclusion; every weight and
threshold was set before the check that led to it, and every check that
failed was reported as failing, not re-run until it passed.
