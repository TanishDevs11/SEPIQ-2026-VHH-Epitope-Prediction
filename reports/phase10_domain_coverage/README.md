# Phase 10 (post-Phase-9 extension, E10): external HER2 ground-truth expansion

**Date:** 2026-08-17. **Scope:** Tasks 10.1-10.4 per the post-Phase-9
extension plan (`README.md` status board, `Sepiq2026 pipeline plan v3.md`
§"Post-Phase-9 Extension"). Read-only with respect to every frozen
artifact (splits, labels, the Phase 9 prior, `submissions/latest.csv`) —
this phase only adds new evaluation ground truth, it does not touch the
deployed pipeline.

## Task 10.1 — structure mining: full trail in `her2_structure_search.md`

**No new HER2-nanobody PDB depositions exist beyond the 9MTE/9MTX pair
Phase 7 already found on 2026-08-14**, three days before this session.
Confirmed two independent ways: a fresh SAbDab-nano re-fetch (server
snapshot unchanged since Phase 7's fetch — same `last-modified` date, same
4508-row count, identical HER2/ERBB2 filter result) and a broader RCSB
full-text search across 10 term-pair combinations (47 candidate PDB IDs,
every one individually checked via RCSB's GraphQL entry API for real
antigen identity and antibody format) that surfaced zero additional
genuine camelid VHH-HER2 co-complexes — every new hit was either the wrong
antigen (EGFR/ERBB1, HER3/ERBB3, or an unrelated target) or the right
antigen bound by a Fab/scFv/human-dAb rather than a camelid nanobody. A
light preprint scan (one `WebSearch` call) found nothing HER2-nanobody
specific either.

**What did expand: the usable epitope-ground-truth catalog, from 3 known
real VHH-HER2 poses to 5.** The broader search re-surfaced two structures
Task 2 (Phase 7 external validation) had already found but never carried
into an epitope catalog, because they are pre-2022-cutoff (MEMORIZED) and
Phase 7's CLAIM B only needed the CLEAN subset for its generalization test:
**7QVK** (VHH NM-02, *Camelus bactrianus*, deposited 2022-01-21) and
**5MY6** (VHH 2Rs15d, *Camelus dromedarius*, deposited 2017-01-25). The
CLEAN/MEMORIZED distinction matters for testing whether a *model* saw a
structure during training — it does not matter for the separate question
this phase asks, which is simply where a real camelid nanobody binds on
HER2. Both are legitimate ground truth for that purpose.

**Species note (new finding):** none of the 5 known real poses come from
this project's own alpaca ("Marin") immunization campaign — SAbDab records
9MTE/9MTX's nanobodies as *Lama glama* (llama), and 7QVK/5MY6 are
camel-derived. All 5 are independent external nanobody-discovery campaigns
against the same human HER2 antigen (`P04626`), useful as epitope-location
ground truth but not as a species-matched camelid-divergence validation set
— relevant to Phase 11E's scope.

## Task 10.2 — epitope catalog: full table in `her2_epitope_catalog.md`

True epitope = 4.5 A heavy-atom contacts (`src.priors.compute_contact_residues`,
unmodified — the same function underlying every footprint and CLAIM B score
in this project), mapped to P04626 full-length numbering (G2b) via real
pairwise sequence alignment to 1N8Z chain C plus the verified +22 offset,
not assumed identical numbering (`src/phase10_domain_coverage.py`,
reusing `src.external_validation.her2_alignment` unmodified).

| VHH | PDB | CLEAN? | n epitope residues | domain(s) |
|---|---|---|---:|---|
| 27A05 | 9MTE | CLEAN | 23 | Domain I, Domain III |
| 47D05 | 9MTE | CLEAN | 14 | Domain I, Domain II |
| 29E09 | 9MTX | CLEAN | 19 | Domain I, Domain III |
| NM-02 | 7QVK | MEMORIZED | 18 | Domain I, Domain II |
| 2Rs15d | 5MY6 | MEMORIZED | 18 | Domain I |

**Every one of the 5 known real VHH-HER2 poses touches Domain I.** Two
(27A05, 29E09) also touch Domain III; none touches Domain IV, the region
trastuzumab's footprint (the current prior's single densest signal)
targets. This is a real, if small-n, pattern worth carrying into Phase 12E:
Domain I may be a genuine hotspot for camelid nanobody binding on HER2,
not just an artifact of which two structures happened to get solved first.

## Task 10.3 — coverage audit: full table in `coverage_audit.md`

| Domain | full-length range | current prior coverage |
|---|---|---:|
| Domain I | 23-217 | 27.2% (pertuzumab footprint spillover only — no Domain-I-specific footprint exists) |
| Domain II | 218-342 | 52.0% (pertuzumab) |
| Domain III | 343-510 | **0.0%** |
| Domain IV | 511-652 | 36.8% (trastuzumab) |

**Headline number:** pooling all 5 real VHH poses' epitope residues (65
distinct positions), **80.0% fall in Domain I or III**, the two domains
this project's structural prior has essentially no dedicated coverage for
(Domain III: exactly zero; Domain I: only incidental pertuzumab-dilation
spillover, not a real Domain I signal). **69.2% of all real epitope
residues found across these 5 poses are not covered by any current
trastuzumab/pertuzumab footprint at all.** This is the quantified version
of the qualitative finding Phase 7 external validation's CLAIM B already
surfaced with n=3 ("2 of 3 real VHHs bind a region the structural
supervision has zero information about") — now backed by 65 pooled real
epitope residues across 5 independent poses instead of 3 case-level
PR-AUC numbers, and with the exact fraction (80%) and the specific missing
domain (III, entirely; I, almost entirely) named for the first time.

## Task 10.4 — Gate G10: full detail in `docs/gates.md`

**Host species: CLOSED** (single alpaca, "Marin" — unchanged from before
this session). **Immunogen construct: still not a stated fact (BLOCKED as
a citation), but meaningfully strengthened.** Read the actual AVIDa-hIL6
paper and its COGNANO blog post directly this session (not cited by title
only): neither mentions HER2/SEPIQ, so the construct cannot be CLOSED from
this source — but the paper does show COGNANO's own immunogen-design
pattern (full-length recombinant antigen, C-terminal-tagged), which
matches the shape of the now-known official HER2 challenge construct
exactly (full P04626 ECD 1-624 plus a C-terminal 6xHis tag, per G2b). That
match is evidence *for*, not proof of, the assumption that the same
protein was used as the immunogen.

**Verdict: CONDITIONAL GO for Phase 11E**, not a clean CLOSE and not a cut.
Phase 11E may proceed under the explicit, labelled assumption that the
immunogen was the full HER2 ECD (matching the official construct) — this
must be stated as an assumption in any Phase 11E output, per the standing
DO-NO-HARM/anti-fabrication discipline this project has applied throughout
(see the G2b closure and Phase 7 external validation's own claim-separation
precedent).

## Overall verdict

1. **How many HER2-nanobody co-structures exist:** 4 distinct PDB entries
   (9MTE, 9MTX, 7QVK, 5MY6), 5 independent VHH-HER2 binding poses. **2 are
   CLEAN** (9MTE, 9MTX — the pair Phase 7 already used), **2 are
   MEMORIZED but newly catalogued for epitope/domain purposes** (7QVK,
   5MY6) — a real expansion of usable ground truth even though zero new
   PDB depositions were found.
2. **Domain distribution:** heavily skewed toward Domain I (5/5 poses) and
   Domain III (2/5 poses); Domain IV (trastuzumab's own target) is touched
   by none of the 5 real poses found.
3. **Coverage gap, quantified:** 80.0% of pooled real epitope mass sits in
   Domain I/III; 69.2% of all real epitope residues are uncovered by any
   current footprint; Domain III specifically carries **zero** current
   prior coverage.
4. **G10:** PARTIAL, strengthened but not closed. Phase 11E: **CONDITIONAL
   GO**, gated on stating the full-ECD immunogen assumption explicitly
   rather than silently.
5. **Is downstream work n=3-qualitative?** **Improved to n=5-qualitative,
   still not statistically powered.** 5 real poses is a materially richer
   sanity-check set than 3, and the pooled-residue view (65 positions) is
   informative enough to state a real coverage-gap number rather than just
   "a gap exists" — but it remains far below the n=232 Phase 7 external
   cluster set's statistical power. Per the extension's own standing
   success criterion, **the n=232 set stays PRIMARY for every go/no-go
   call in Phase 12E/13E; this catalog is the qualitative HER2-specific
   sanity check, exactly as CLAIM A/CLAIM B were kept separate in Phase 7.**
