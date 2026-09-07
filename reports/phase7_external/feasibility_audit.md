# Phase 7 external-validation feasibility audit (2026-08-14)

**Question asked:** is there a large-enough CLEAN external nanobody-epitope
set to make Phase 7 a statistical result, or only a qualitative sanity
check? This audit does not build the epitope-scoring pipeline; it answers
that one question so the next session knows which one to build.

## The decisive number

**CLEAN distinct-antigen-cluster n = 231** (target-relevant clusters,
40% identity threshold; 219-233 across the 30-50% threshold range tested,
so not a knife-edge result). Derived from 925 raw CLEAN co-complexes
(genuine protein antigen, deposited after 2022-06-30, resolution <=3.5 A)
out of 2391 SAbDab-nano structures, antigen-clustered with MMseqs2 the
same way the AsEP benchmark and this project's own Phase 1 clustering
already do. Full derivation: `task1_clean_set_count.md`.

## VERDICT: STATISTICAL

231 >> 15, the threshold this audit was scoped against (and the same
threshold the project's own plan already named for the fusion-weight
fitting step at README.md's Phase 5.3, before this audit existed — an
independent confirmation the bar is the right one, not one invented for
this task). **Phase 7 external validation can be built as a real scored
evaluation**, not a 5-complex sanity check. This reverses the expectation
this audit was scoped under ("the likely outcome" was single digits/low
teens) — SAbDab-nano's post-2022 nanobody structural coverage turned out
to be much richer than assumed, largely because nanobodies have become a
default cryo-EM fiducial/chaperone tool across structural biology broadly,
not just a therapeutic modality (see the chaperone-cluster confound noted
below).

Two things temper "STATISTICAL" without downgrading it:

1. **A real confound was found and separated out, not glossed over.**
   ~330 of the 907 sequenced CLEAN antigens are GPCR cryo-EM
   chaperone/fiducial scaffolds (mini-Gs alpha subunit, anti-BRIL Fab) —
   nanobodies bound to a stabilizing scaffold introduced for imaging
   convenience, not a drug-discovery target the way HER2 is. These were
   identified by antigen-name keyword and excluded from the 231 headline
   count (which would be 244 if left in). The exclusion barely moved the
   number because MMseqs2 had already collapsed nearly all of them into
   just 13 clusters — but a future Phase 7 build should exclude this class
   at the antigen-selection stage, not just note it, since 231 genuinely
   diverse epitope-recognition targets is a much stronger claim than 244
   antigen-clusters-including-imaging-scaffolds.
2. **This still inherits the project-wide n-variance caveat.** n=231 is
   plenty for a real epitope-recovery *statistic* (e.g. mean PR-AUC with a
   sign test, as Phase 7's existing A8-vs-A9 docking test already does at
   n=7). It does not mean every individual comparison drawn from it will
   be tight — subgroup splits (by antigen size, by VHH source organism, by
   resolution) will still have the usual small-subgroup noise the rest of
   this project has been careful about. Report the full-n result as
   primary and treat subgroup breakdowns as exploratory, the same
   discipline applied everywhere else in this repo.

## HER2 itself: does a co-structure exist, and does it change the picture?

**Yes, and this is the single most valuable fact this audit surfaced.**
Two CLEAN, post-NBB2-cutoff HER2-nanobody co-structures exist: **9MTE**
(VHH 27A05 + VHH 47D05, cryo-EM 2.66 A, deposited 2025-01-11) and **9MTX**
(VHH 29E09, cryo-EM 3.06 A, deposited 2025-01-12) — both against the same
630-residue HER2 extracellular-domain construct this project's docking
pipeline already models, both released only in late 2025, well outside any
plausible training cutoff. Full detail: `task2_her2_search.md`.

This does not change the STATISTICAL verdict (n=2 structures / 3 VHH poses
against HER2 specifically is not itself a statistic), but it changes what
Phase 7 external validation should look like: it should run **both**
layers, not pick one —

- the 231-cluster general set for the actual statistical epitope-recovery
  number (does restraint-guided docking beat unrestrained, across a real
  distribution of antigens), and
- 9MTE/9MTX as a direct, named, right-task-right-antigen sanity check
  layered on top (does the pipeline recover 27A05/47D05/29E09's actual
  epitopes on HER2 itself) — exactly the "Held-out HER2 nanobody
  structures (PDB)" row the project's own external-validation plan
  (README.md's Phase 7 section) already specified, previously blocked
  because a prior session found RCSB unreachable.

## Compute

Not a constraint. Median CLEAN antigen (361 residues) is smaller than
HER2; the docking sampler this project actually uses is CA-level
(`cKDTree`, no full-atom physics), timed at ~0.9 s/structure for both A8/A9
arms against real cached Phase 7 artifacts. Full 231-cluster run: ~23
minutes. Full 925-structure raw run: ~93 minutes. Both single-session on
this 8GB/RTX4060 machine, GPU included for NBB2 folding. Detail:
`task3_compute_feasibility.md`.

## Sources unreachable

None this session. SAbDab2's static download URL now serves a JS SPA
shell rather than data (this, not a network outage, is what made the
prior session's RCSB/SAbDab access read as "unreachable" — a stale
endpoint reference, not a genuine blocker). The working API route
(`/api/download/all-sd-h-summary`) was recovered by inspecting the SPA's
own JS bundle. RCSB's REST and GraphQL APIs were both reachable and used
directly for cross-checks and antigen sequences.

## What this changes for the next session

Phase 7 external validation (README.md's own Phase 7 section, previously
blocked) can now be scoped as a real scored evaluation:
`reports/external_validation.md` deliverable, date-filtered SAbDab-nano
as the headline number (n=231, chaperone-class antigens excluded per the
confound note above), 9MTE/9MTX as the named HER2-specific anchor. This
was NOT built in this session — this audit's job was only to determine
whether building it is worth doing, and the answer is yes.
