# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-09-13 — Track A submission build (official format, ONU11/13/23)

**What happened.** `data/Template/prediction_template_ONU{11,13,23}.csv`
(the real templates, gated behind `HF_TOKEN` in the prior session — see
`docs/research_log_12_09_26_readiness.md`) landed locally. Built the full
official-format submission pipeline against them: chain-A HER2 mapping,
chain-B VHH paratope from CDR extraction, 5 hedging variants, and
validation. No new models, no training, no retuning — every route is a
frozen artifact from an earlier phase, wired into the real schema. Full
writeup: `reports/submission_build/README.md`.

**Task 0 (template audit).** Confirmed every assumption the prior
readiness audit left "UNVERIFIED — gated, no token": columns `chain,
seqNum, resName, prediction`; chain A is P04626 full-length 1-624
(byte-identical to `her2_numbering.OFFICIAL_CONSTRUCT_SEQUENCE[:624]`, no
His-tag rows); chain B **is genuinely scored** (121/121/129 rows) —
resolving the paratope-task-exists question definitively, yes. New finding
not previously known: chain-B sequential numbering runs over this
project's own tail-stripped VHH sequence (not the raw AVIDa-hHER2 one) —
verified by reconstructing the template's chain-B resName column and
diffing against `data/interim/sequences_stripped.fasta`, exact match for
all three clones.

**Task 1 (chain A).** Joined `composite_prior_static`
(`data/reference/her2_residue_prior.parquet`) to every template's chain-A
row 1:1 by `residue_id == seqNum`, no offset. All 624 rows per template
covered: 328 nonzero (exposed), 296 hard-zero (buried), 0 missing/fallback
— the prior already defines a value for every full-length residue, no gap
to paper over.

**Task 2 (chain B).** Built a CDR-region paratope score from the existing
WSL ANARCI bridge (`src/numbering.py`): CDR3=0.90 > CDR1/CDR2=0.55/0.50 >
framework=0.10, reasoned from established VHH biology, not fit. The real
numbering pitfall: ANARCI's IMGT output only covers its recognized
V-domain, 2 residues shorter than the full tail-stripped sequence for all
three clones (missing the sequence's own leading `MA`). Resolved by
locating the domain's residue string as an exact substring of the full
sequence per clone rather than assuming a fixed offset — verified with
**0 resName mismatches across all 371 chain-B rows** against the real
templates. CDR3 lengths: ONU11=14, ONU13=12, ONU23=20 aa.

**Task 3 (5 variants).** V1 deployed (unchanged); V2 evidence-corrected
hedge (this build's headline: trust ONU13's clean Domain IV signal, hedge
ONU11/ONU23's direct evidence of failing to compete with either covered
domain); V3 Phase 8B route-disagreement, recomputed fresh — and this
recompute caught that `reports/phase8b/README.md`'s own printed table was
**stale** (pre-dates the G2b renumbering recompute), giving a different
routing pattern than what that file claims; V4 fully sharp (no hedge);
V5 Phase 9's reasoned fusion (already checked losing at n=3, kept as a
small-sample-noise hedge). V1 and V3 turn out byte-identical for these 3
specific clones once V3 uses the current (not stale) data — reported
plainly, not smoothed over.

**Task 4 (validation).** All 15 files (5 variants × 3 targets) pass exact
schema/row-set/resName/range checks against the real templates. Recommended
order for the 5 team slots: V1, V2, V4, V5, V3 — V3 is first to drop since
it ties V1 for these clones.

**Verification.** `src/her2_numbering.py`, `data/reference/
her2_residue_prior.parquet`, `models/checkpoints/*.joblib`,
`submissions/latest.csv` all diff empty against pre-build `main`; the old
provisional-schema file is kept as the named fallback, not overwritten.
`pytest -q`: 43/43 passed.
