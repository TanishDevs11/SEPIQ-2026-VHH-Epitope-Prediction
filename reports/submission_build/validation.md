# Task 4: 15-file template validation

Every file checked against its real template for: exact schema, exact row set/order, resName agreement on every row, prediction in [0,1], no NaN/non-finite values, no duplicate rows.

## Per-file results

| variant | target | result | rows | chain-A nonzero/zero | chain-B nonzero/zero | pred range | problems |
|---|---|---|---:|---|---|---|---|
| v1_deployed | ONU11 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v1_deployed | ONU13 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v1_deployed | ONU23 | PASS | 753 | 328/296 | 129/0 | [0.0000, 0.9000] | none |
| v2_evidence_corrected | ONU11 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v2_evidence_corrected | ONU13 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v2_evidence_corrected | ONU23 | PASS | 753 | 328/296 | 129/0 | [0.0000, 0.9000] | none |
| v3_phase8b_routing | ONU11 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v3_phase8b_routing | ONU13 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v3_phase8b_routing | ONU23 | PASS | 753 | 328/296 | 129/0 | [0.0000, 0.9000] | none |
| v4_fully_sharp | ONU11 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v4_fully_sharp | ONU13 | PASS | 745 | 328/296 | 121/0 | [0.0000, 0.9000] | none |
| v4_fully_sharp | ONU23 | PASS | 753 | 328/296 | 129/0 | [0.0000, 0.9000] | none |
| v5_fusion | ONU11 | PASS | 745 | 280/344 | 121/0 | [0.0000, 0.9000] | none |
| v5_fusion | ONU13 | PASS | 745 | 280/344 | 121/0 | [0.0000, 0.9000] | none |
| v5_fusion | ONU23 | PASS | 753 | 280/344 | 129/0 | [0.0000, 0.9000] | none |

## Per-variant verdict

| variant | all 3 files pass? |
|---|---|
| v1_deployed | YES |
| v2_evidence_corrected | YES |
| v3_phase8b_routing | YES |
| v4_fully_sharp | YES |
| v5_fusion | YES |

**5/5 variants pass validation on all 3 files: ['v1_deployed', 'v2_evidence_corrected', 'v3_phase8b_routing', 'v4_fully_sharp', 'v5_fusion']**


## Recommended submission order (5 slots total per team)

This project has exactly 5 team submission slots and exactly 5 candidate
variants -- every validated variant fits, so the "order" below is a
priority/rationale ranking in case fewer slots turn out to be usable
(e.g. if only 3-4 clear before a deadline), not a forced elimination.

1. **V1 (`v1_deployed`)** -- submit first. The empirically-strongest single
   route on every real HER2 case tested (Phase 9 Task 0, mean PR-AUC
   0.0686, never beaten on any of the 3 real cases individually) with
   unchanged, already-shipped routing logic. The safe anchor.
2. **V2 (`v2_evidence_corrected`)** -- submit second. This build's own
   headline finding: the deployed hedge is backwards on direct
   competition-assay evidence for these exact 3 clones (trust ONU13,
   hedge ONU11/ONU23). If that evidence is right, this is the variant most
   likely to beat V1; if wrong, it differs from V1 by hedge-flatten only
   (same base route), so the downside is bounded.
3. **V4 (`v4_fully_sharp`)** -- submit third. Tests whether hedging helps
   at all (Phase 8B's own hedge counterfactual found ~0 net PR-AUC change
   from hedging on the 3 known real cases) -- a genuinely different bet
   from V1/V2/V3 (whether to hedge, not which target to hedge).
4. **V5 (`v5_fusion`)** -- submit fourth. Brings independent docking
   evidence into the score, the one variant orthogonal to the hedge-target
   question entirely. Internally checked losing at n=3 (Phase 9 Task 1),
   but that n is too small to be proof, and the task's own scoring
   framing (results don't release until ranking) makes an actual
   competition-scale check worth one of five slots.
5. **V3 (`v3_phase8b_routing`)** -- submit last / first to drop if slots
   are short. For these exact 3 clones it is byte-identical to V1 (see
   `reports/submission_build/task3_variants.md`'s stale-vs-current
   Phase 8B data finding) -- it adds no new information over V1 once V1 is
   already submitted, so it is the correct one to sacrifice under a slot
   constraint.

