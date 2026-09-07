# G2b closure: official HER2 numbering, the offset audit, and what changed

**Date:** 2026-08-16. **Trigger:** organizer email providing the exact HER2
antigen construct used for the SEPIQ 2026 challenge. **Deadline note:** the
same email also moved the submission deadline out 1-2 months (see research
log entry for 2026-08-16) - not otherwise load-bearing for this closure.

This is the highest-catastrophic-risk item in the project (a numbering
offset scores like noise and looks like a modelling failure, per the
project's own standing risk framing). Closed carefully, in four steps, each
independently committed and pushed.

---

## 1. The official construct and the real scored residue set

Organizer-provided sequence (`data/reference/her2_official_construct.fasta`):
630 residues, verified this session against a live fetch of UniProt
P04626 (`rest.uniprot.org`):

- `construct[0:624]` matches `P04626[0:624]` **exactly** - P04626
  full-length residues 1-624, i.e. the 22-residue signal peptide (1-22,
  confirmed against UniProt's own `Signal Peptide (1-22)` feature) plus the
  mature ECD (23-624).
- Residues 625-630 are `HHHHHH` - not native HER2 sequence. They stand in
  for native P04626 residues 625-652 (the last 28 aa of the ECD, up to the
  transmembrane boundary at 653, per UniProt's `Topological Domain
  (23-652, Extracellular)` / `Transmembrane (653-675)` features) - the
  construct is truncated 28 residues short of the natural ECD/TM boundary
  and capped with a purification tag instead.

**Decision: the His tag is EXCLUDED from the scored residue set.** It is a
purification handle, not HER2 sequence, and - because it replaces rather
than extends the native chain - there is no non-arbitrary P04626 index to
assign it anyway.

**Real scored residue set: P04626 full-length residues 1-624 (624
residues).** `src/her2_numbering.py`: `NUMBERING_SCHEME =
"P04626_full_length"`, `get_residue_ids() == list(range(1, 625))`.

**Diff vs. the old `PROVISIONAL_RESIDUE_IDS = range(1, 631)` (630
residues):** the raw endpoints look similar (1-630 vs 1-624, a 6-residue
difference) - that similarity is misleading. The provisional scheme was
never actually full-length numbering in practice: `src/priors.py` built
the composite prior directly from 1N8Z/1S78's own PDB author-numbered
contacts and used those numbers unmodified as the scored index. Section 2
below shows those PDB numbers are MATURE (signal-peptide-removed), not
full-length - a uniform -22 numbering identity shift hiding behind a
same-shaped range.

---

## 2. The offset audit (the catastrophe check)

**Question:** what numbering scheme do 1N8Z and 1S78 (the two co-crystal
structures the composite prior is built from) actually use?

**Verified directly, not assumed:** every heavy-atom-resolved residue in
1N8Z chain C (581 residues), 1S78 chain A (555) and 1S78 chain B (568) was
checked against `P04626[mature_id + 21]` (0-indexed). **Zero mismatches
across all 1704 checked positions.** A clean, uniform **+22 offset**:
`P04626_full_length_id = pdb_author_id + 22`. Independently cross-validated
by the pre-existing `src/external_validation/her2_alignment.py` finding of
the same +22 offset between 1N8Z and the real external structure 9MTE, via
real pairwise sequence alignment (found in an earlier phase, for an
unrelated reason - now understood to be the same underlying fact).

**Before -> after remap (`src/priors.py::PDB_AUTHOR_TO_P04626_OFFSET = 22`):**

| | Direct contacts (mature) | Direct contacts (P04626 full-length) | Domain (full-length) |
|---|---|---|---|
| Trastuzumab (1N8Z) | 557-605 (19 residues) | 579-627 -> **16 in-range** (579-624; 3 fall outside the construct, see below) | **Domain IV** (juxtamembrane, ~511-652) - required, confirmed |
| Pertuzumab (1S78) | 128-315 (37 residues) | 150-337, all in-range | **Domain II** (~218-337) with some extension into the Domain I/II junction (~150-217) - required, confirmed; the extension matches published pertuzumab epitope descriptions |

**A genuine construct-boundary finding, not a bug:** the real HER2
construct is truncated at full-length residue 624 (Section 1). Trastuzumab's
dilated footprint (47 residues under the 6-8 A spatial dilation) extends
5 residues past that boundary (mature 603-607 -> full-length 625-629) -
these residues are real trastuzumab-proximal HER2 sequence, but they are
not part of the antigen construct being submitted against, so they cannot
be scored. `src/priors.py::build_footprint()` now drops them explicitly
(reported in the build log: `"5 trastuzumab dilated-footprint residues
dropped as outside the scored construct"`), not silently. Pertuzumab's
footprint is entirely within the construct - 0 dropped.

**Verdict: confirmed correct.** Trastuzumab lands in Domain IV, pertuzumab
predominantly in Domain II, exactly as required. The offset was real (a
constant -22 identity shift affecting essentially every structural
artifact this project has built on 1N8Z/1S78), it is now corrected, and
its effect is quantified above rather than asserted.

---

## 3. The downstream ripple: internal machinery vs. the submission boundary

Fixing `src/priors.py`'s `residue_id` column to be full-length immediately
broke every place that had been comparing it against 1N8Z's own native
MATURE receptor numbering (`src/structure/dock.py::load_receptor_ca()`,
used throughout the docking sampler, Phase 8B's route builders, and CLAIM
B's ground-truth scoring). Two numbering spaces exist in this project by
design, not by accident:

1. **Internal validation machinery** (docking geometry, Phase 8B route
   disagreement, CLAIM B ground-truth comparison) - deliberately kept in
   1N8Z's own native MATURE numbering, unchanged. This is the reference
   frame `src/external_validation/her2_alignment.py`'s real sequence
   alignment already maps external ground truth into, and Phase 7/8B's
   findings were validated against it. Changing it would have been an
   unforced, unnecessary risk to results that were never actually wrong.
2. **The real submission boundary** (`her2_residue_prior.parquet`'s
   `residue_id` column, `submissions/latest.csv`'s `residue_index` column)
   - MUST be P04626 full-length, because that is what the organizer grades
   against.

Every place these two spaces meet now converts explicitly by the verified
+22 offset, at the point of lookup: `dock.py::build_anchor_probabilities`
and `evaluate_thesis_test`, `uncertainty.py::build_blind_routes`,
`claim_b.py::run_one_case` (including the trastuzumab/pertuzumab
contact-overlap sanity check, converted back to mature to compare against
the mature-numbered true epitope), `fusion.py`'s exposure mask and final
`residue_index` output, and `phase7_docking_figures.py`. None of these
conversions silently drop mismatches - residues with no full-length prior
row (the 5 out-of-construct trastuzumab residues) reindex to `NaN`, filled
to `0.0`, not raised or dropped.

---

## 4. Re-validation: did any Phase 7/8B/9 conclusion change?

Regenerated in dependency order: composite prior -> docking
(`python -m src.structure.dock --run`) -> CLAIM B
(`python -m src.external_validation.claim_b --run`) -> Phase 8B
(`python -m src.uncertainty --run`) -> Phase 9 fusion + final submission
(`python -m src.fusion`) -> figures.

### Mostly unchanged

| Check | Before | After | Verdict |
|---|---|---|---|
| CLAIM B composite_prior PR-AUC, 27A05 | 0.0433 | 0.0442 | unchanged (still wins) |
| CLAIM B composite_prior PR-AUC, 47D05 | 0.1234 | 0.1290 | unchanged (still wins) |
| CLAIM B composite_prior PR-AUC, 29E09 | 0.0392 | 0.0401 | unchanged (still wins) |
| CLAIM B trastuzumab/pertuzumab contact overlap | 0/0, 0/2, 0/0 | 0/0, 0/2, 0/0 | **identical** - confirms alignment correctness |
| True epitope domains (27A05/29E09 uncovered Domain I/III; 47D05 Domain I/II) | as reported | unchanged | unchanged |
| Docking thesis test, FAR bucket (n=3) | A8 0.197 vs A9 0.198 (near-tie, "not confirmed") | A8 0.149 vs A9 0.201 (still a tie; A9 win-rate 2/3 -> 1/3) | **conclusion unchanged**, if anything less confirmed |
| Ablation ladder ranking | A2 (composite_prior) best (0.0686); neither docking arm clears the A1 SASA-mask baseline | A2 best (0.0711); neither docking arm clears A1 | **unchanged**. A4/A10 swap order mid-ladder (both still far below A2) - not substantive |
| Deployed routing rule (fusion.py Task 2, binary AND-of-two-zero-overlaps) | 3/3 correct (27A05/29E09 HEDGE, 47D05 TRUST) | 3/3 correct, same targets | **unchanged** |

The small numeric movements above (e.g. 0.0433 -> 0.0442) come from the
docking pipeline's stochastic pose sampler being genuinely rerun (a fresh
400-pose-per-clone sample, `seed=42` consumed differently by the corrected
code path) plus the 5 dropped out-of-construct residues shifting the
composite prior's background-fallback mean by a hair. They are the
expected size of noise from a legitimate rerun, not evidence of a residual
numbering bug - the identical contact-overlap counts are the strongest
piece of evidence for that.

### One real change, reported honestly

**Phase 8B's median-split HEDGE/TRUST rank rule (`src/uncertainty.py`,
research-level, not the deployed route) flips 27A05 from HEDGE to TRUST**
- 3/3 correct on real ground truth degrades to 2/3. Root cause: the 8
targets' `route_disagreement_score` values for ranks 3-6 sit within a
~0.01 band (0.2696-0.2855 before, similarly tight after) - an
already-fragile near-median tie, documented as such in the original Phase
8B verdict. The stochastic docking-arm rerun was enough to cross that
boundary for one target. **This does not affect the deployed submission**:
`submissions/latest.csv` never used the median-split rule - Phase 9's own
Task 2 routing (a more robust binary AND-of-two-zero-overlaps trigger,
introduced specifically because the median-split was already known to be
close-run) is unaffected and still gets 3/3 correct, confirmed by this
session's rerun. Recorded here so a future session doesn't rediscover this
and wonder if it's new; `sepiq_phase8b_uncertainty_verdict` memory should
be read alongside this note, not in place of it.

**No CLAIM A recheck needed:** CLAIM A (n=232, restraint-guided docking
beats blind on real external non-HER2 complexes, p=0.007) uses each
external structure's own native residue numbering end-to-end and never
touches `her2_numbering.py`, the composite prior, or 1N8Z/1S78 at all - not
in scope for G2b, unaffected by construction.

---

## 5. Final state

- `data/reference/her2_official_construct.fasta`: official sequence, stored
  verbatim with provenance.
- `src/her2_numbering.py`: `NUMBERING_SCHEME = "P04626_full_length"`,
  `get_residue_ids() == range(1, 625)` (624 residues).
- `data/reference/her2_residue_prior.parquet`: rebuilt on the real residue
  set, footprints correctly remapped, out-of-construct residues dropped
  and reported.
- `submissions/latest.csv`: 3,120 rows (5 targets x 624 residues),
  `composite_prior`-alone route (re-confirmed, not changed by this
  closure), `python -m src.submit --validate`: 5/5 PASS.
- `data/processed/splits.parquet`, `data/processed/labels.parquet`:
  untouched (`git diff --stat` empty) - confirmed, as expected, since
  neither ever depended on HER2 residue numbering.
- Full test suite: 43/43 passed.
