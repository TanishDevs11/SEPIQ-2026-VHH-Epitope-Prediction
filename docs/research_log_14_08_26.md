# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-14 — Phase 7 external-validation feasibility audit

**What happened.** A deliberately read-only audit, run before writing any
scoring code: is there enough CLEAN external nanobody-epitope data to make
Phase 7 external validation a statistical result, or only a qualitative
sanity check on a handful of complexes? Five tasks, all landed real
artifacts under `reports/phase7_external/`.

**Task 0 (metadata access).** The prior session's "RCSB/SAbDab
unreachable" turned out to be a stale endpoint, not a network outage:
SAbDab's static summary download now serves the new SAbDab2 single-page
app's HTML shell instead of data. Recovered the working route
(`/api/download/all-sd-h-summary`) by pulling the SPA's own JS bundle and
grepping it for `/api/download/` paths. Got the real nanobody summary
table: 4508 chain instances / 2391 distinct PDB entries, CC-BY 4.0,
server-side snapshot from this week (2026-08-06).

**Task 1 (the decisive number).** Filtered to genuine protein
co-complexes (antigen chain present, protein antigen type), deposited
after 2022-06-30 (verified this is true PDB deposition date, not release
date, by cross-checking 4 entries directly against RCSB), resolution
<=3.5 A: **925 raw CLEAN structures**. Pulled antigen sequences for all of
them via RCSB's GraphQL batch API (907/925 resolved) and antigen-clustered
with MMseqs2 (reusing `src/clustering.py`'s existing atomic-module
pipeline, the same workaround Phase 1 built for this Windows mmseqs2
build's broken `easy-cluster` script) at 30/40/50% identity: **231
distinct target-relevant antigen clusters** at the 40% threshold, stable
across the range tested (219-233). Also found and separated out a real
confound: ~330 of the 907 antigens are GPCR cryo-EM chaperone/fiducial
scaffolds (mini-Gs alpha subunit, anti-BRIL Fab), not genuine
drug-discovery targets — excluding them only moves the count from 244 to
231 because MMseqs2 had already collapsed almost all of them into 13
clusters.

**Task 2 (HER2 check).** Searched the full unfiltered summary for
HER2/ERBB2, any date. Found two CLEAN, post-cutoff, direct HER2-nanobody
co-structures: **9MTE** (VHH 27A05 + VHH 47D05, cryo-EM 2.66 A, deposited
2025-01-11) and **9MTX** (VHH 29E09, cryo-EM 3.06 A, deposited
2025-01-12), both against the same 630-residue HER2 ECD construct this
project's own docking pipeline already models, both released only in
late 2025. This is the single most valuable available validation point —
right task, right antigen — and it was missed in the prior session only
because the search endpoint read as unreachable then.

**Task 3 (compute).** Median CLEAN antigen (361 residues) is smaller than
HER2 (630); 11% exceed 630, with an 8-entry tail up to Ryanodine
receptor's 5037 residues. Timed the actual docking sampler directly
against real cached Phase 7 artifacts (`ONU13` vs the HER2 receptor): ~0.9
s/structure for both A8+A9 arms, since it's a CA-level `cKDTree` sampler
with no full-atom physics, so antigen size is not an 8GB constraint here.
Estimated ~23 minutes for the full 231-cluster set, ~93 minutes for all
925 raw structures — both single-session.

**Task 4 (verdict).** `reports/phase7_external/feasibility_audit.md`:
**VERDICT = STATISTICAL**. 231 >> 15 (the threshold this audit was scoped
against, and the same one the project's own plan already names at
README.md's Phase 5.3 fusion-fitting note, independently). Phase 7
external validation can be built as a real scored evaluation, not a
5-complex qualitative check — reversing the "likely outcome" this audit
was scoped to expect. README.md status board updated: Phase 7 row marked
audited/STATISTICAL with the full reasoning; Phase 8A's stale "no real
VHH-HER2 co-structure found" claim corrected with a pointer to 9MTE/9MTX,
explicitly marked superseded rather than silently rewritten.

**Status:** COMPLETE. The epitope-scoring pipeline itself was
deliberately NOT built this session — that decision was gated on this
verdict, and building it is explicitly out of scope here. Verified:
`her2_numbering.py` byte-identical (no diff from session start); frozen
artifacts (`splits.parquet`, `labels.parquet`, `reports/phase7/*`) only
read, never written; `pytest -q` green throughout; nothing heavy staged
(`data/external/*.csv|*.fasta` and the antigen-cluster MMseqs2 working
directory under `data/interim/` are all gitignored — only small derived
CSVs/markdown under `reports/phase7_external/` were committed).

---

## 2026-08-14 (continued) — Phase 7 external-validation build: Task 0 (scorability filter)

**What happened.** Follow-up session, same day: started actually building
the scored pipeline the audit above only scoped. Scaffolded the full
pipeline (`src/external_validation/`: `structures.py`, `scorability.py`,
`harness.py`, `claim_a.py`, `claim_b.py`, `her2_alignment.py`) but ran only
Task 0 before stopping on instruction ("stop after task 0").

**Task 0 (scorability filter).** The audit's 231-cluster count only
checked metadata (antigen chain present); this task downloaded real
coordinates for all 907 CLEAN candidates and checked the epitope is
actually definable — VHH/antigen chains substantially resolved, >=3 real
4.5 A heavy-atom contacts (reusing `src/priors.py::compute_contact_residues`
unmodified, the same function that built the 1N8Z/1S78 footprints).
Result: 875/907 (96.5%) individual structures and 235/244 antigen clusters
survive (222 excluding the chaperone/fiducial confound) — scorability
barely moved the number; the metadata-only filter was already a good
proxy. **TRUE SCORABLE N = 235** (222 target-relevant), still well above
the >=15 STATISTICAL threshold. Full writeup:
`reports/phase7_external/task0_scorability_filter.md`.

**A real correctness finding surfaced while scaffolding Task 3 (CLAIM B,
not yet run):** 9MTE/9MTX's HER2 antigen chain uses a DIFFERENT author
numbering than 1N8Z, the structure every frozen prior/footprint/classifier
prediction in this project is indexed against (a uniform +22 offset for
9MTE, verified by sequence identity, not assumed from ID subtraction).
Comparing true epitope residues to frozen predictions without correcting
for this would have silently compared unrelated residues.
`her2_alignment.py` does a real pairwise sequence alignment
(BLOSUM62/affine gaps) to build an explicit residue-id mapping before any
such comparison, checked directly (9MTE aligns at 100% identity, 9MTX at
99.75%) rather than assumed.

**Also this session:** the top-level `README.md` Phase 7 headline section
only embedded 1 of the 3 real docking figures Phase 7 (2026-08-13) had
generated and referenced in `reports/phase7/README.md` — a gap from that
commit, not something new. Added the other two
(`thesis_test_pr_auc.png`, `docking_structural_render.png`) to the
top-level README so all three figures (PR-AUC bar chart, per-residue
contact-frequency profile, 3D structural render) are visible at both
levels, same captions as the detailed report.

**Status:** Task 0 only, per instruction. Tasks 1-4 (the actual
epitope-recovery harness, CLAIM A/B/C scoring, consolidation) are coded
and ready but not executed — `scorable_cluster_representatives.csv` (235
rows) is the frozen input list for whoever runs Task 1 next. Verified:
`her2_numbering.py` byte-identical; frozen artifacts
(`splits.parquet`, `labels.parquet`, prior, bin classifier checkpoints)
read-only throughout; `pytest -q` 43/43 green; 855MB of raw structure
downloads (`data/external/structures/`) gitignored, only small derived
CSVs/markdown and the new `src/external_validation/` package committed.
