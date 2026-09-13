# Track A submission build — official-format ONU11/13/23 submissions

Turns the validated HER2 predictor into official-format submissions for
the real blind set (ONU11, ONU13, ONU23), using `data/Template/
prediction_template_ONU{11,13,23}.csv` (added this session). No new
models, no training, no retuning — every route reused here was already
built and validated by an earlier phase; this build only wires them into
the real format and re-routes hedging where new evidence says the old
routing was backwards. See `task0`–`task4` reports in this directory for
full detail; this file is the index and headline summary.

## Chain A — HER2 epitope

**What it is.** `data/reference/her2_residue_prior.parquet`'s
`composite_prior_static` column (Phase 7 Task 0's frozen 4-term composite:
SASA hard-mask, trastuzumab-footprint, pertuzumab-footprint, background
surface floor), clipped to `[0.01, 0.95]` for exposed residues and hard
`0.0` for buried ones (Phase 9's spread discipline, reused verbatim).

**How it's derived.** Joined 1:1 by `residue_id == seqNum` — both sides
already `src/her2_numbering.py`'s P04626 full-length scheme (no offset).
All 624 chain-A rows per template get a defined value: 328 nonzero
(exposed), 296 hard-zero (buried), 0 missing. Code:
`src/chain_a_predictions.py`. Full detail: `task1_chain_a_coverage.md`.

## Chain B — VHH paratope

**Confirmed necessary.** Task 0 found chain B genuinely scored in all
three real templates (121/121/129 rows) — the paratope task exists; it is
not a formatting artifact.

**What it is.** A fixed CDR-region probability from existing ANARCI/IMGT
extraction (`src/numbering.py`, no new model): CDR3 = 0.90, CDR1 = 0.55,
CDR2 = 0.50, framework = 0.10 (including 2 unnumbered leader residues per
clone, outside ANARCI's recognized V-domain). Reasoned from established
VHH structural biology (CDR3-dominant paratope), not fit to any label.

**How it's derived.** Sequential numbering = 1-indexed position in this
project's own tail-stripped VHH sequence (`src.clustering.
strip_vector_tail` over the full corpus — NOT the labeled-only loader,
which drops ONU11). ANARCI's IMGT-numbered domain output is reconciled to
that sequential axis by locating its residue string as an exact substring
of the full sequence per clone (empirically 2 leading residues unnumbered
for all three clones, verified not assumed). Code: `src/paratope.py`. Full
detail, including per-clone CDR3 spans/lengths and the 0-mismatch resName
cross-check against the real templates: `task2_chain_b_cdr.md`.

| clone | length | CDR3 span | CDR3 seq | CDR3 len |
|---|---:|---|---|---:|
| ONU11 | 121 | 97–110 | `AARPLGSTWTEHPY` | 14 |
| ONU13 | 121 | 99–110 | `AAKYGSSRLWDY` | 12 |
| ONU23 | 129 | 99–118 | `AADGRFYSDYVWSSPDEYAY` | 20 |

## The 5 variants and their hedging logic

All 5 use the identical chain-B paratope above; only chain A varies.

| variant | chain-A hedge | HEDGE target(s) |
|---|---|---|
| **V1** `v1_deployed` | Phase 9's deployed binary top-19-overlap rule (unchanged) | ONU13 |
| **V2** `v2_evidence_corrected` | Direct competition-assay evidence (this build's headline correction) | ONU11, ONU23 |
| **V3** `v3_phase8b_routing` | Phase 8B continuous route-disagreement, median split (recomputed from the current frozen CSV) | ONU13 |
| **V4** `v4_fully_sharp` | none | — |
| **V5** `v5_fusion` | Phase 9's reasoned (checked-and-losing) fusion formula, not a hedge pass | — |

## Evidence-corrected vs. deployed hedge — the headline finding

The deployed submission's hedge routing is **backwards** relative to
direct competition-assay evidence gathered for this build
(`reports/final_readiness_audit.md` S3, cross-checked against
`data/processed/labels.parquet` and raw per-condition columns):

| target | deployed (V1) | evidence says | V2 (corrected) |
|---|---|---|---|
| ONU11 | TRUST | fails to compete with either covered domain **+** organizer noise-flag (`binary_label = NaN`) — doubly low-confidence | **HEDGE** |
| ONU13 | **HEDGE** | clean, consistent Domain IV signal (competes with Trastuzumab, not Pertuzumab) | **TRUST** |
| ONU23 | TRUST | fails to compete with either covered domain, competes only with domain-unlocalized RabMAb — real Domain I/III evidence | **HEDGE** |

A second, independent structural signal (Phase 8B's route-disagreement
median split) was also checked, but only after discovering its
already-committed `reports/phase8b/README.md` write-up used **stale**
numbers (pre-dating the G2b renumbering recompute). Recomputed fresh from
the current frozen `route_disagreement.csv`, it gives ONU13=HEDGE,
ONU11/ONU23=TRUST — identical to V1 for these three clones, despite using
a different metric and disagreeing with V1's rule on the real HER2 cases.
Full detail: `task3_variants.md`.

## Area-weighting note

The competition's area-weighted PR-AUC variant rewards ranking large-true-
contact-area residues over small fringe ones; the deployed footprint is
only *proximity*-weighted (uniform inside 6 Å, linear taper to 8 Å), a gap
`final_readiness_audit.md` section 1.3 found shared identically across
every route this build reuses. A core-concentrated re-spread was reasoned
through (task3_variants.md) but not built as a 6th variant: doing it
honestly needs real Voronoi contact-area data, not a re-weighting of the
existing proximity feature, which is new feature construction outside this
build's no-new-models scope.

## Validation results

All 15 files (5 variants × 3 targets) pass exact-schema, exact-row-set/
order, resName-agreement, and prediction-range checks against the real
templates. Full per-file table and the recommended submission-order
rationale (V1, V2, V4, V5, V3 — V3 drops first under a slot constraint
since it ties V1 for these 3 clones): `validation.md`.

## Where the files are

`submissions/track_a/<variant>/prediction_ONUxx.csv`, 15 files:

```
submissions/track_a/v1_deployed/{prediction_ONU11,ONU13,ONU23}.csv
submissions/track_a/v2_evidence_corrected/{...}
submissions/track_a/v3_phase8b_routing/{...}
submissions/track_a/v4_fully_sharp/{...}
submissions/track_a/v5_fusion/{...}
```

`submissions/latest.csv` (the old provisional-schema deployed file) is
untouched — kept as the named fallback per this build's own instruction,
not overwritten.

## Invariants

`src/her2_numbering.py` byte-identical; `data/reference/
her2_residue_prior.parquet`, `models/checkpoints/*.joblib`,
`submissions/latest.csv` untouched (`git diff` empty against every one of
them across all 5 tasks of this build). `pytest -q`: 43/43 passed.

## Reports in this directory

- `task0_template_audit.md` — real template schema (chains, numbering, row sets)
- `task1_chain_a_coverage.md` — chain-A join and coverage
- `task2_chain_b_cdr.md` — chain-B CDR extraction and numbering reconciliation
- `task3_variants.md` — the 5 variants, hedging logic, stale-data finding
- `validation.md` — 15-file validation results and submission order
