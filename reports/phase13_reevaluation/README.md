# Phase 13 (post-Phase-9 extension, E13): re-evaluation of Composite Prior v2

**Date:** 2026-08-17. **Verdict up front: NO-GO.** Composite Prior v2 does
not clear the DO-NO-HARM bar on either evaluation this phase ran. The
deployed prior (`composite_prior_static` in `data/reference/her2_residue_prior.parquet`)
and `submissions/latest.csv` are **unchanged** — this phase is read-only
with respect to both, exactly as Phase 12 already was.

## 1. Primary: does the v2 blending recipe help, on the n=234 external corpus?

Phase 12 found all four candidate terms individually significant. The
question this phase asks is different and more decision-relevant: does
*combining* them the way Composite Prior v2 does — a specific,
evidence-proportional weighting scheme — actually beat simpler
alternatives? Tested the generic (HER2-independent) part of v2's recipe —
accessibility + protrusion + nb_epitope_propensity, weighted exactly as in
v2 — against (a) the single best individual term alone (accessibility) and
(b) a naive unweighted average of the same three terms, on the n=234
Phase 7 external corpus, paired sign test.

| comparison | mean delta | n favoring blend | n favoring other | p-value |
|---|---:|---:|---:|---:|
| blend vs. best solo term (accessibility) | +0.0044 | 126 | 108 | 0.266 |
| blend vs. naive unweighted average | -0.0019 | 121 | 113 | 0.647 |

**Neither comparison clears significance.** The reasoned, evidence-
proportional weighting scheme does not measurably beat just using
accessibility alone, and is statistically indistinguishable from (if
anything, marginally worse than) simply averaging the three terms with
equal weight. **Blending adds complexity without adding demonstrated
value** — an honest, real null result, not a design failure to hide.

## 2. Qualitative: per-case PR-AUC, v1 vs. v2, on Phase 10's 5 real HER2 poses

Never the deciding signal on its own (n=5, not statistically powered), but
scored with Phase 9's own established per-case methodology (mean PR-AUC
across cases, never-beaten-on-any-single-case framing) rather than a
pooled-residue metric, because that is the metric this project's actual
go/no-go calls have always used.

| VHH | PDB | n epitope | PR-AUC v1 | PR-AUC v2 | delta |
|---|---|---:|---:|---:|---:|
| 27A05 | 9MTE | 23 | 0.0416 | 0.0459 | +0.0043 |
| 47D05 | 9MTE | 14 | 0.1278 | 0.0884 | **-0.0394** |
| 29E09 | 9MTX | 19 | 0.0380 | 0.0430 | +0.0049 |
| NM-02 | 7QVK | 18 | 0.0369 | 0.0389 | +0.0020 |
| 2Rs15d | 5MY6 | 18 | 0.1130 | 0.0861 | **-0.0269** |

**Mean PR-AUC: v1 = 0.0715, v2 = 0.0605.** v2 wins on 3 of 5 cases by a
small margin (+0.002 to +0.005) but loses on 2 by a much larger one
(-0.027 to -0.039) — the two losses dominate the mean. **v2 is worse than
v1 on real HER2 ground truth, on the exact metric and per-case framing
Phase 9 used to make its own composite_prior-vs-fusion call.**

(Note: this contradicts the near-tie reported in Phase 12's own report,
`reports/phase12_improved_prior/README.md`, which used a POOLED-residue
PR-AUC across all 65 catalog residues at once, 0.1542 vs. 0.1553. The
per-case average used here is the metric this project's real deployment
decisions have actually been made on since Phase 9 — pooling residues
across 5 differently-sized, non-independent epitopes lets the two larger
epitopes (27A05: 23 residues, 29E09/NM-02/2Rs15d: 18-19 residues) dominate
a combined ranking in a way that doesn't reflect "does the route work
reliably across independent real cases." Recorded here explicitly as a
correction to Phase 12's own framing, found by using the right metric
for a go/no-go call, not by re-running anything differently.)

## 3. Verdict: NO-GO, v1 stays deployed

Both evaluations point the same direction. The corpus-level test (primary,
per the extension's own success criterion) shows blending does not clear
significance over simpler alternatives. The real-ground-truth check
(qualitative, but using the correct per-case metric) shows v2 actually
underperforms v1 on average, driven by two real, meaningful losses.
**Composite Prior v2 does not replace `submissions/latest.csv` or
`data/reference/her2_residue_prior.parquet`.** Both remain exactly as
Phase 9/G2b left them.

This is not a failed phase — it is the DO-NO-HARM rule doing its job.
Phase 12's individually-significant terms were real findings; Phase 13
correctly caught that turning them into a shipped improvement is a
separate, harder bar that this particular recipe did not clear. Consistent
with this project's history of not deploying an unproven improvement over
a validated simpler route (Phase 9's own fusion-vs-prior-alone call, on
the same principle).

## What would change this verdict

Per the extension's own scope discipline, this is not a call to iterate
further within Phase 12/13 — SCOPE LIMIT names one primary improvement bet
and this was it. A future session revisiting Domain I/III coverage should
start from what this phase actually found: individual generic terms carry
real signal (Phase 12), but naive-or-reasoned linear blending of them does
not yet turn that into a win over the existing footprint-based prior,
either in aggregate or on real ground truth. Whether a different
combination method (e.g. a properly cross-validated learned weighting,
which would need materially more real epitope-labeled HER2 ground truth
than the 5 poses currently available) could close that gap is an open
question this phase does not answer and does not attempt to.
