# Task 10.1 — HER2-nanobody structure mining (2026-08-17)

Goal: find every genuine camelid VHH-HER2 co-complex in the PDB, beyond the
two (9MTE, 9MTX) the Phase 7 external-validation session already found on
2026-08-14, three days before this session.

## 1. SAbDab-nano re-fetch

Re-downloaded the full SAbDab2 nanobody summary export fresh this session
(`data/external/sabdab_nano_summary.csv`, same endpoint as the Phase 7
audit — see `data/external/README.md`):

```
curl -sSL "https://sabdab2.opig.stats.ox.ac.uk/api/download/all-sd-h-summary" \
  -o data/external/sabdab_nano_summary.csv
```

**Server `last-modified: Thu, 06 Aug 2026`** — identical to the Phase 7
session's fetch three days ago. 4508 rows, same row count as before. The
server-side snapshot has not changed at all since the last audit, so a
re-search of it is expected to (and does) reproduce the same result.

Filtering for HER2/HER-2/ERBB2/erbB-2/"epidermal growth factor receptor 2"
(case-insensitive, any column) reproduces Task 2's original 5-PDB result
exactly: **9MTE, 9MTX, 7QVK, 8FFJ, 5MY6** — no new entries.

## 2. Independent RCSB full-text search (broader net, not just SAbDab)

SAbDab-nano is itself a curated index; to check independently whether a
nanobody-HER2 structure exists that SAbDab's own curation might have missed
or not yet ingested, ran RCSB's full-text search API directly
(`https://search.rcsb.org/rcsbsearch/v2/query`) across ten term-pair
combinations (`HER2`/`ERBB2`/`erbB-2` crossed with
`nanobody`/`VHH`/`single-domain antibody`/`camelid`), unioning all hits:
**47 distinct PDB entries**, 42 of them not among the 5 already known from
SAbDab.

Every one of the 42 was checked against RCSB's GraphQL entry API for
polymer entity description, source organism, and struct title (not
title-only guessing). Result: **zero are genuine camelid VHH-HER2
co-complexes.** They fall into three buckets:

1. **Wrong antigen** — the majority. Full-text hits on "ERBB2"/"nanobody"
   independently, not together as a real complex: EGFR (ERBB1, a different
   receptor) nanobody structures (4KRL, 4KRM, 4KRO, 4KRP, 7OM4, 8UKV),
   HER3/ERBB3 (8YRY), and nanobodies against completely unrelated targets
   whose paper text happens to mention ERBB-family biology in passing or
   uses "camelid"/"Nb" naming conventions incidental to the search terms
   (uPA: 5HGG/5LHN/5LHR/5LHQ/5LHP; SOS1: 8BE2/8BE7/8BE8/8BE9/8BEA; PI3K:
   8DCP/8DCX/8DD4/8DD8; Src/arrestin: 9CX3/9BT8; AT1 receptor: 6OS0; EGFR
   bispecific diabodies with no VHH chain at all: the 9IP7-9IPE series).
2. **Right antigen, wrong antibody format** — real anti-HER2/ErbB2
   structures, but Fab, scFv, or an engineered human single-domain antibody
   (dAb), not a camelid VHH: 2GJJ (mouse scFv A21), 3H3B (mouse scFv
   chA21), 3QYC (human VH domain — explicitly `Homo sapiens` source, not a
   camelid; the PDB's "single domain antibody" language is a format
   description, not a claim of camelid origin), 9L1S/9QBF/9QBG/9T3R/9T3S
   (all Fab complexes: pertuzumab, trastuzumab, or a novel EPS-series Fab).
3. **Already known** — 8FFJ (Zanidatamab Fab, already excluded from the
   nanobody set in Task 2 for the same wrong-format reason).

**Two genuine camelid nanobody-HER2 structures were re-confirmed by this
broader search that Task 2 had already found but the Phase 7 CLAIM B
scoring session did not carry forward into an epitope catalog** (they were
correctly excluded from CLAIM B because they are MEMORIZED — pre-2022
training-cutoff — and CLAIM B specifically needs CLEAN, post-cutoff
structures to test generalization; that exclusion reason does not apply to
Task 10.2's purpose, which only needs real epitope ground truth, not
leakage-free generalization testing):

| PDB | VHH | source species | deposit date | resolution | CLEAN? |
|---|---|---|---|---|---|
| 7QVK | NM-02 | *Camelus bactrianus* (Bactrian camel) | 2022-01-21 | 3.10 A XRAY | MEMORIZED (5 months before mid-2022 cutoff) |
| 5MY6 | 2Rs15d | *Camelus dromedarius* (dromedary) | 2017-01-25 | 2.25 A XRAY | MEMORIZED (well before cutoff) |

## 3. Light preprint/patent scan

One `WebSearch` query ("new HER2 nanobody structure cryo-EM 2026 preprint
biorxiv") surfaced no HER2-nanobody preprint — the closest hits were an
unrelated December 2025 anti-EGFR/anti-HER2 *bifunctional antibody*
engineering preprint (not a nanobody structure) and general cryo-EM
methodology papers. Per the task's own scope ("note candidates, don't chase
hard"), this was not pursued further.

## 4. Verdict

**No new HER2-nanobody PDB depositions exist beyond what Phase 7 already
found on 2026-08-14** — confirmed two ways (fresh SAbDab snapshot,
unchanged since; independent RCSB full-text search across 10 term
combinations, 42 candidates individually checked, zero survivors). This is
an honest negative result for "new structures," not a search that was
under-run.

**What did expand: the usable epitope-ground-truth catalog, from n=3 to
n=5 real VHH-HER2 poses.** 7QVK (NM-02) and 5MY6 (2Rs15d) were already
identified as real HER2-nanobody structures in the original Task 2 search,
but their epitopes were never extracted or domain-mapped, because Task 2's
downstream scoring (CLAIM B) only needed the CLEAN post-cutoff subset. For
Phase 10's purpose — where does a real camelid nanobody actually bind on
HER2, independent of any model's training-data leakage risk — MEMORIZED
structures are equally valid ground truth. Task 10.2 (`her2_epitope_catalog.md`)
uses all 5.

**Caveat carried into Task 10.3/G10:** none of these 5 structures come from
this project's own SEPIQ/AVIDa-hHER2 alpaca ("Marin") immunization campaign
— SAbDab's `heavy_species` field records 9MTE/9MTX's nanobodies as *Lama
glama* (llama), and 7QVK/5MY6 are camel-derived. All 5 are independent
external nanobody-raising campaigns against the same human HER2 antigen.
That does not diminish their value as epitope-location ground truth (the
question "where does a camelid VHH bind on human HER2" does not require
the same animal), but it means none of them can directly validate a
species-specific camelid-divergence claim tied to alpaca "Marin"
specifically — a distinction relevant to Phase 11's (E11) scope.
