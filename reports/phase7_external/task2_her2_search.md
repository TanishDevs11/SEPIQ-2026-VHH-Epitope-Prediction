# Task 2 — HER2/ERBB2 nanobody co-structure search

Searched the full, unfiltered SAbDab-nano summary (4508 rows, any date) for
`antigen_name`/`compound` matching HER2/HER-2/ERBB2/erbB-2/"epidermal
growth factor receptor 2" (case-insensitive). 8 rows matched, resolving to
5 distinct PDB entries with a genuine VHH bound to the HER2 extracellular
domain (a 6th match, 6ZQK, is an scFv-Fab fusion, not a HER2 co-structure,
and is excluded below):

| PDB | nanobody(s) | deposit date | release date | resolution | method | CLEAN? |
|---|---|---|---|---|---|---|
| **9MTE** | VHH 27A05 + VHH 47D05 | 2025-01-11 | 2025-11-19 | 2.66 A | CryoEM | **YES** |
| **9MTX** | Nanobody VHH 29E09 | 2025-01-12 | 2025-11-19 | 3.06 A | CryoEM | **YES** |
| 7QVK | Nanobody NM-02 | 2022-01-21 | 2023-02-01 | 3.10 A | XRAY | no — deposited 5 months before the mid-2022 cutoff |
| 8FFJ | (Zanidatamab Fab, not a VHH) | 2022-12-08 | 2023-02-22 | 7.5 A | CryoEM | no — not a nanobody structure, and resolution 7.5A fails the 3.5A cutoff anyway |
| 5MY6 | camelid Nb (unnamed) | 2017-01-25 | 2017-08-09 | 2.25 A | XRAY | no — pre-cutoff (2017, well before NBB2's ~2022 snapshot) |

Dates cross-checked directly against RCSB (`rcsb_accession_info`), not
taken from SAbDab alone — see the date-field note in
`task1_clean_set_count.md`.

## Answer: yes, and it is a strong one

**Two CLEAN, post-NBB2-cutoff, real HER2-nanobody co-structures exist:
9MTE and 9MTX**, both deposited January 2025 (released Nov 2025, so
outside any plausible training cutoff for every model this project uses),
both cryo-EM at adequate resolution (2.66 A / 3.06 A), both against the
same HER2 extracellular domain construct (630 residues — see Task 3, this
is exactly the same construct length as the docking sampler already used
in `src/structure/dock.py`/`src/priors.py`). Together they carry **three**
independent real VHH-HER2 binding poses (27A05, 47D05, 29E09) with known
epitope footprints, against the exact antigen this whole project targets.

This is the single most valuable available validation point: it lets the
Phase 7 docking/footprint pipeline be checked against ground truth on
HER2 itself, not just an analogous antigen. It was not available in the
prior Phase 7 session (RCSB search was reported unreachable then); this
session's access recovery is what surfaces it.

One caveat carried into the Task 4 verdict: n=2 structures (3 nanobody
poses) on the target antigen itself is not statistical on its own — it is
a small, high-value qualitative anchor, best used as a direct sanity check
(does the pipeline recover 27A05/47D05/29E09's known epitopes on HER2?)
layered on top of the ~231-cluster general antigen-diversity statistic
from Task 1, not a replacement for it.
