# Task 2: chain B (VHH paratope) from CDR extraction

Only run because Task 0 confirmed chain B is actually scored in the real
templates. `src/paratope.py` builds a paratope prediction from EXISTING
ANARCI/IMGT CDR extraction (`src/numbering.py`, verified Phase 4) — no new
model, no training.

## Pipeline

1. Sequence source: `src.clustering.load_id_sequence()` (the full corpus,
   **not** `load_labeled_sequences_stripped()`) + `strip_vector_tail()`.
   ONU11 carries `binary_label = NaN` (organizer "noise" flag,
   `reports/final_readiness_audit.md` S3.3) and would be silently dropped
   by the labeled-only loader — using the full-corpus loader avoids that.
2. Number each sequence via the existing WSL ANARCI bridge
   (`src.numbering.number_sequences`) — IMGT scheme, unchanged.
3. **The numbering reconciliation the task brief calls the critical step:**
   ANARCI's output only covers the HMM-recognized V-domain, not necessarily
   the full input sequence. For all three clones, the recognized domain is
   **2 residues shorter than the full tail-stripped sequence** — missing
   the sequence's own leading 2 residues (`M`, `A`), matching to the end
   exactly (no C-terminal gap). This offset is never assumed: the domain's
   reconstructed residue string is located as an exact substring of the
   full sequence per clone, and the offset is read off that match — not
   hardcoded, so a clone with a different offset would still resolve
   correctly.
4. Every sequential position (1..N, N = tail-stripped length, matching the
   template's chain-B `seqNum` exactly per Task 0) gets a region label:
   CDR1/CDR2/CDR3 or framework for positions inside the recognized domain
   (via `src.numbering.REGIONS`' IMGT boundaries), framework-level for the
   2 unnumbered leading residues.
5. Region label -> fixed probability (see below).

## CDR-weighting scheme (reproducible, not fit)

| Region | Probability |
|---|---:|
| CDR3 | **0.90** |
| CDR1 | 0.55 |
| CDR2 | 0.50 |
| Framework (incl. the 2 unnumbered leader residues) | 0.10 |

Reasoned from established VHH structural biology, not fit to any label:
camelid VHHs bind almost entirely through an unusually long CDR3 that can
form the majority of the antigen contact surface on its own; CDR1/CDR2 are
established secondary contributors, roughly comparable to each other and
each smaller than CDR3; framework residues (including the IMGT 37/44/45/47
hallmark tetrad) occasionally participate but are the minority case. This
is the project's core biology (CDR3-dominant VHH paratope) applied as a
documented, reversible constant — not a per-clone or per-position guess.

## Per-clone results

| clone | length | CDR3 span (seqNum) | CDR3 sequence | CDR3 len | CDR1 | CDR2 | CDR3 | framework | unnumbered |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| ONU11 | 121 | 97–110 | `AARPLGSTWTEHPY` | 14 | 8 | 6 | 14 | 91 | 2 |
| ONU13 | 121 | 99–110 | `AAKYGSSRLWDY` | 12 | 8 | 8 | 12 | 91 | 2 |
| ONU23 | 129 | 99–118 | `AADGRFYSDYVWSSPDEYAY` | 20 | 8 | 8 | 20 | 91 | 2 |

CDR3 lengths (12, 14, 20) sit inside `src/numbering.py`'s established
validated range for this project's full labeled corpus (5–29 aa, mean
14.7) — nothing anomalous. ONU23's notably long CDR3 (20 aa) accounts for
essentially all of its 8-residue length excess over ONU11/13 (129 vs 121).

## Residue-identity verification (the numbering-mismatch catchall)

Rebuilt each clone's chain-B `resName` from `get_vhh_sequence()` at every
`seqNum` implied by `paratope_scores()`'s keys and diffed against the real
template's own `resName` column: **0 mismatches across all 121+121+129 =
371 chain-B rows, for all three clones.** This is the strongest possible
confirmation that the sequential-numbering reconciliation (step 3 above) is
correct, not just plausible — a wrong offset by even one residue would
have produced a cascade of mismatches from that point onward, not a clean
zero.

## Invariants

Read-only against `src/numbering.py`, `src/clustering.py`,
`data/raw/AVIDa-hHER2.csv` — nothing deployed modified.
