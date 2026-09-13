# Task 1: chain A (HER2 epitope) mapped to template rows

`src/chain_a_predictions.py` maps the deployed Composite Prior v1
(`data/reference/her2_residue_prior.parquet`'s `composite_prior_static`
column, Phase 7 Task 0's frozen 4-term composite) onto each template's
chain-A rows, joined 1:1 by `residue_id == seqNum` — no offset needed,
since both sides are already `src/her2_numbering.py`'s P04626 full-length
scheme (confirmed in Task 0).

## Join verification

`her2_residue_prior.parquet` has exactly 624 rows, `residue_id` 1..624, no
gaps or duplicates — an exact match to every template's chain-A row set
(also 1..624, confirmed in Task 0). `assert set(prior.residue_id) ==
set(get_residue_ids()) == {template chain-A seqNum}` holds for all three
files. No numbering mismatch, no silent catastrophe.

## Coverage

Every one of the 624 chain-A template rows receives a defined prediction —
there is no "outside our scored set" gap for this route, because
`composite_prior_static` already carries a real value (background floor at
minimum) for every residue with `has_structure_coverage == False`, not just
the structurally-resolved ones:

| | rows |
|---|---:|
| Total chain-A rows per template | 624 |
| **Nonzero** (exposed, `exposure_mask > 0`) | **328** |
| **Zero** (buried, hard-masked per Phase 7's SASA cutoff) | **296** |
| Missing / fallback | **0** |

Value range after the deployed spread-discipline clip
(`[EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING]` = `[0.01, 0.95]` for exposed
residues, hard `0.0` for buried): `[0.0, 0.6414]` — the ceiling is never hit
by the real composite scores, only the ratio-scaled footprint/background
terms.

This same base route, with Phase 9's per-target flatten applied to HEDGE
targets, is what variant 1 (`v1_deployed`) reproduces byte-for-byte; the
other variants either swap which targets get flattened (v2, v3, v4) or
swap in a different formula entirely (v5 fusion) — built in Task 3.

## Buried-vs-exposed split is target-independent

`composite_prior_static` and `exposure_mask` are VHH-agnostic by
construction (Phase 7 Task 0: pure HER2-side structural/geometric terms) —
the 328/296 split above is identical for every target; the only thing that
varies per target across variants is which targets get the HEDGE p95
flatten applied on top (Task 3).

## Invariants

`git diff` on `src/her2_numbering.py`, `data/reference/
her2_residue_prior.parquet`, `submissions/latest.csv` is empty — this task
only reads those files.
