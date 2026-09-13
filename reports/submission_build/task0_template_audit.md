# Task 0 (gate): real template schema audit

Read-only audit of the 3 official template files now present at
`data/Template/prediction_template_ONU{11,13,23}.csv`. Confirms or corrects
every assumption `reports/final_readiness_audit.md` section 4 flagged as
"UNVERIFIED — gated file, no token." Nothing deployed is touched by this
document.

## Columns

All three files: `chain,seqNum,resName,prediction` — exactly the schema the
readiness audit assumed. `prediction` is empty in every row (a template to
fill in), not pre-populated.

## Chains present — chain B (VHH paratope) IS scored

Both `A` and `B` appear in every file, and both carry real row counts:

| file | chain A rows | chain B rows |
|---|---:|---:|
| ONU11 | 624 | 121 |
| ONU13 | 624 | 121 |
| ONU23 | 624 | 129 |

This resolves readiness-audit unknown #3 definitively: **the paratope task
exists.** Chain B is not a formatting artifact — it must be predicted.

## Chain A (HER2) numbering

`seqNum` runs 1..624 for chain A in every file, strictly sequential, no
gaps, no duplicates. The 624-residue `resName` sequence is **byte-identical
across all three templates** (same HER2 antigen, as expected) and matches
`src/her2_numbering.OFFICIAL_CONSTRUCT_SEQUENCE[:624]` **exactly** —
P04626 full-length numbering, signal peptide included, ending at residue
624 (`GLN`) with **no His-tag rows present** (confirmed: the template simply
stops at 624, it does not emit `HHHHHH` rows). This is precisely
`src/her2_numbering.py`'s `REAL_RESIDUE_IDS = range(1, 625)` — G2b's closed
numbering needs no change and no offset for chain A.

## Chain B (VHH) numbering — sequential, over the tail-stripped sequence

`seqNum` runs 1..121 (ONU11/13) or 1..129 (ONU23), strictly sequential, no
gaps. Reconstructing the chain-B `resName` column back into a one-letter
sequence and diffing against `data.interim.sequences_stripped.fasta`
(this project's existing tail-stripped VHH sequence, the same convention
`src/numbering.py`/ANARCI already uses everywhere) gives an **exact
match, position-for-position, for all three clones**:

| clone | template chain-B length | tail-stripped seq length | match |
|---|---:|---:|---|
| ONU11 | 121 | 121 | exact |
| ONU13 | 121 | 121 | exact |
| ONU23 | 129 | 129 | exact |

This resolves readiness-audit unknown #2: **sequential numbering is over
this project's own tail-stripped sequence** (leading Met from the raw
construct kept, C-terminal `HHHHHH` His-tag already absent because the
tail-stripping step already removes it) — not the raw AVIDa-hHER2 sequence.
No offset, no re-indexing needed for chain B either: template seqNum `i`
(1-indexed) is exactly `sequences_stripped.fasta[i-1]`.

## Row set and ordering

Each file is grouped by chain (all of A, then all of B) and sorted
ascending by `seqNum` within each chain — i.e. row order is
`(A,1)…(A,624),(B,1)…(B,N)`. This is the exact row set/order any emitted
submission must reproduce; no rows are omitted in the template itself (it
enumerates the full scored set explicitly rather than expecting inference
of gaps).

## His-tag

Confirmed absent from both chains: chain A stops at residue 624 (no
`HHHHHH` rows appended); chain B is the tail-stripped VHH sequence, which
by construction already excludes any vector/His-tag residues. No tag rows
appear anywhere in any of the three template files.

## What this changes vs the readiness audit's assumptions

Everything the audit could not verify (gated, no `HF_TOKEN`) is now
confirmed to match its highest-confidence inference in every particular:
chain-A P04626 full-length, chain-B sequential-not-IMGT, chain B genuinely
scored, no His-tag rows, and — newly resolved — chain-B's sequence basis is
the tail-stripped sequence, not the raw AVIDa-hHER2 one. No assumption is
overturned; the one previously-open question (raw vs stripped sequence
basis for chain B) is now closed in favor of stripped.

## Invariants

No deployed artifact modified: `src/her2_numbering.py`,
`data/reference/her2_residue_prior.parquet`, `submissions/latest.csv`
untouched by this audit (read-only).
