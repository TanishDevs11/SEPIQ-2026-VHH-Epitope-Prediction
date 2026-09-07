# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-17 — Phase 13 (E13): Composite Prior v2 re-evaluated, NO-GO

**What happened.** Closed out the post-Phase-9 extension's improvement-bet
arc (Phase 10 -> 11 -> 12 -> 13, all run in one continuous session) by
re-evaluating Phase 12's Composite Prior v2 against the DO-NO-HARM bar the
extension plan set from the start: nothing replaces the deployed Phase 9
submission unless it beats it on the properly-powered set, not just the
small real-case check.

**Two tests, both pointing the same direction.**

1. **Primary (n=234 external corpus).** Composite Prior v2's HER2-specific
   `composite_prior_static` term can't be scored on non-HER2 antigens, so
   this tested the generic part of its recipe — the same weighted blend of
   accessibility + protrusion + nb_epitope_propensity — against the single
   best individual term alone and a naive unweighted average. **Neither
   comparison cleared significance** (blend vs. best solo: p=0.266; blend
   vs. naive average: p=0.647, and the naive average was actually
   marginally better). A clean, honest finding: the individual terms
   Phase 12 validated are real, but the specific evidence-proportional way
   of combining them does not demonstrably beat simpler alternatives.

2. **Qualitative (5 real HER2 poses).** Re-scored using Phase 9's own
   established methodology — mean PR-AUC across cases, per-case, never
   pooled — rather than Phase 12's pooled-residue framing. This mattered:
   Phase 12 had reported a near-tie (0.1542 vs. 0.1553, pooled). Scored
   correctly per-case, **v2 is actually worse than v1 on average (0.0715
   vs. 0.0605)** — it wins narrowly on 3 of 5 cases but loses badly on 2
   (47D05: -0.039, 2Rs15d: -0.027), and those two losses dominate the
   mean. Went back and added a superseding note to Phase 12's own report
   rather than letting the earlier, more flattering framing stand
   uncorrected — the record should show what was actually found and when
   understanding of it changed, not just the final answer.

**Why the metric choice mattered here, worth remembering.** Pooling all 65
catalog residues into one ranking task lets the larger epitopes (27A05 at
23 residues) dominate a combined score in a way that doesn't reflect
"does this route work reliably, case by case." Per-case averaging is the
metric this project's actual deployment decisions have been made on since
Phase 9 (the fusion-vs-prior-alone call used exactly this framing). Using
the wrong evaluation metric can flip whether a result looks like a win.

**Verdict: NO-GO.** `submissions/latest.csv` and
`data/reference/her2_residue_prior.parquet` are unchanged — Composite
Prior v2 lives only in the separate, gitignored
`her2_residue_prior_v2.parquet` file Phase 12 wrote. This is not framed as
a failed phase: DO-NO-HARM existed specifically to prevent exactly this
kind of premature deployment, and it worked as intended. Consistent with
Phase 9's own precedent — the fusion route and both docking arms were also
real, reasoned ideas that did not beat the simpler validated route on real
ground truth, and were not deployed either.

**What this closes.** The extension's SCOPE LIMIT named Phase 12 as the
one primary improvement bet; Phase 13 was its bounded evaluation bookend.
Both are now done. A future session that wants another attempt at Domain
I/III coverage should start from what was actually learned here: solo
generic terms carry real signal, but naive-or-reasoned linear blending of
them isn't enough on its own — closing that gap would need either a
different combination method or materially more real HER2 epitope ground
truth than the 5 poses currently available (Phase 10's catalog), and this
session does not claim to have found that method.

**Net assessment for the whole extension (Phase 10-13).** Every phase ran
to completion with a real, checked result, and every finding is reported
as it actually came out rather than adjusted toward a more flattering
narrative — including two genuine mid-session design-flaw catches (Phase
12's `inf`-poisoned baseline and its first-pass dead-weight blending
scheme) and one metric-framing correction (this phase's per-case vs.
pooled discovery). The honest headline: Domain I/III coverage remains an
open problem. The extension mapped it precisely (Phase 10: 80% of real
epitope mass, quantified), tested one well-motivated fix for it (camelid
divergence, Phase 11: real but modest signal, not independently
sufficient), and tested one integrated attempt to close it (Phase 12/13:
individually good ingredients, not yet a validated combined recipe). The
deployed submission is exactly as strong as it was after Phase 9 — no
worse, and honestly, not yet better.

Committed and pushed in two commits (Phase 13 deliverables, README status
sync). `her2_numbering.py` untouched, frozen splits/labels/prior
read-only, deployed submission untouched, `pytest -q` 43/43 green
throughout the entire Phase 10-13 arc.
