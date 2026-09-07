# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-17 — Post-Phase-9 extension planned; Phase 10 (external HER2 ground-truth expansion) run

**What happened.** Phase 9 is done and frozen; the same organizer email
that closed G2b also moved the submission deadline out 1-2 months. That
opened room for a scoped improvement effort targeting the Domain I/III
coverage gap Phase 7 external validation's CLAIM B first exposed (2 of 3
real HER2-nanobody cases bind a region the structural prior has zero
information about). Today's session did two things in order: planned the
extension as a document, then ran its first phase for real.

**Doc updates first, before any new code.** `README.md`'s status board and
§4 gained a "Post-Phase-9 Extension (Phases 10E-14E)" — the original §4
"Phase 10 — Submission and packaging" is unchanged in content but
relabelled 14E to avoid colliding with the new numbering, stated
explicitly rather than silently renumbered. `Sepiq2026 pipeline plan v3.md`
got a matching `## Post-Phase-9 Extension` section with full E10-E14
phase writeups (goals/tasks/success criteria/gates) plus an explicit "why
the ordering was corrected from the initial draft" note: an earlier pass
at this plan scored improvement work against the 3 real HER2 cases before
expanding ground truth (backwards, since n=3 with 2/3 already at chance
can't distinguish real improvement from noise), let the camelid-divergence
phase drift toward substituting generic surface features for an
unconfirmed immunogen claim, and split prior-building into two overlapping
phases. All three are fixed in the corrected plan: ground-truth expansion
first (E10), camelid-divergence explicitly conditional on G10 (E11), one
merged prior-improvement phase (E12). Two standing rules recorded in both
docs: DO-NO-HARM (the deployed Phase 9 submission stays the fallback
unless beaten on the 232-cluster Phase 7 set, not just the 3 HER2 cases)
and SCOPE LIMIT (one primary improvement bet, run the extension phases in
order, not all at once).

**Phase 10 (E10), Task 10.1 — structure mining.** Re-fetched the SAbDab-nano
summary fresh (`data/external/sabdab_nano_summary.csv`); server
`last-modified` was identical to the Phase 7 audit's fetch three days
earlier, so the snapshot had not changed at all. Filtering it for HER2/
ERBB2 reproduced Task 2's original 5-PDB result exactly. Went further than
a re-fetch alone: ran an independent RCSB full-text search directly against
`search.rcsb.org` across 10 term-pair combinations (`HER2`/`ERBB2`/
`erbB-2` crossed with `nanobody`/`VHH`/`single-domain antibody`/`camelid`),
unioning 47 candidate PDB IDs and checking every one individually via
RCSB's GraphQL entry API for real antigen identity and antibody chain
format — not title-string guessing. **Zero new genuine camelid VHH-HER2
co-complexes exist.** The 42 candidates not already known split cleanly
into wrong-antigen hits (EGFR/ERBB1 nanobodies, HER3, unrelated targets
whose text happened to match) and right-antigen-wrong-format hits (Fab,
mouse scFv, or a human single-domain antibody against HER2, not a camelid
VHH). A light preprint scan (one `WebSearch` call) found nothing HER2-
nanobody specific either. This is a real, double-checked negative result
for "new depositions," not an under-run search.

**What did expand: the ground-truth catalog, 3 poses to 5.** The broader
search re-surfaced two structures Task 2 had already found in the Phase 7
session but never carried into an epitope catalog, because CLAIM B's
scoring specifically needed the CLEAN (post-2022-cutoff) subset for its
generalization test: **7QVK** (VHH NM-02, *Camelus bactrianus*, deposited
2022-01-21) and **5MY6** (VHH 2Rs15d, *Camelus dromedarius*, deposited
2017-01-25). Both are MEMORIZED by this project's own training-cutoff
convention, which matters for testing whether a *model* leaked training
data — it does not matter for the separate question Phase 10 asks, which
is simply where a real camelid nanobody binds on HER2. A genuine new
finding surfaced while checking species fields for the catalog: SAbDab
records 9MTE/9MTX's nanobodies as *Lama glama* (llama), not alpaca — none
of the 5 known real poses come from this project's own "Marin" alpaca
campaign. All 5 are independent external nanobody-discovery efforts
against the same human HER2 antigen, useful as epitope-location ground
truth but not as a species-matched validation set for a camelid-divergence
claim tied to Marin specifically.

**Task 10.2/10.3 — epitope catalog and coverage audit.** Built
`src/phase10_domain_coverage.py`, reusing existing infrastructure
unmodified (`src.priors.compute_contact_residues` for the 4.5 A true
epitope, `src.external_validation.her2_alignment.build_her2_mapping` for
real pairwise-alignment numbering translation, `PDB_AUTHOR_TO_P04626_OFFSET`
for the G2b +22 shift) rather than reimplementing any of it. Domain
boundaries were derived by shifting the existing (mature-numbered)
`claim_b.py::LITERATURE_DOMAIN_BOUNDARIES` by the same verified +22 offset
to full-length, not redefined independently — one source of truth for the
offset, used everywhere. Result: **every one of the 5 real poses touches
Domain I**; 2 (27A05, 29E09) also touch Domain III; none touches Domain IV,
trastuzumab's own target. Pooling all 65 distinct real epitope residues
found across the 5 poses: **80.0% sit in Domain I or III**, and **69.2%
are not covered by any current trastuzumab/pertuzumab footprint at all**
— Domain III carries exactly zero current prior coverage; Domain I's
27.2% "coverage" is incidental pertuzumab-dilation spillover, not a real
Domain-I-specific signal. This is the quantified version of CLAIM B's
n=3 qualitative finding, now backed by pooled-residue counts across 5
independent poses instead of 3 case-level PR-AUC numbers.

**Task 10.4 — gate G10.** Read the actual AVIDa-hIL6 paper
(`arxiv.org/abs/2306.03329`) and its COGNANO blog introduction directly
this session, rather than citing the reference by title only. Neither
mentions HER2, ERBB2, or SEPIQ — the immunogen construct cannot be CLOSED
from this source. But the paper does describe COGNANO's own construct
design precisely: a single alpaca immunized with full-length, C-terminal-
tagged recombinant antigen, not a truncated domain — a shape that matches
the now-known official HER2 challenge construct (full P04626 ECD 1-624 +
C-terminal 6xHis) exactly. That match is evidence *for*, not proof of, the
working assumption that the same protein was the immunogen. Recorded as a
**CONDITIONAL GO** for Phase 11E in `docs/gates.md`: proceed only under
the explicit, labelled full-ECD assumption, cut cleanly if ever
contradicted, per the project's standing anti-fabrication discipline.

**Net assessment.** No new PDB structures, but a real (if still small, n=5)
expansion of usable ground truth, and the first quantified number (80% /
69.2%) behind what had previously only been a qualitative "2 of 3 miss"
statement. G10 moved from a flat BLOCKED-with-a-hopeful-mitigation to a
CONDITIONAL GO backed by a real methodological cross-check against the
sister dataset's own paper. Both doc updates and Phase 10's outputs are
committed in four separate commits (README extension, pipeline-plan
extension, Phase 10 deliverables, README status-board sync), each pushed
immediately; `her2_numbering.py` untouched, frozen splits/labels/prior
read-only, `pytest -q` 43/43 green throughout. Per the extension's own
standing success criterion, this catalog stays the qualitative HER2-
specific sanity check — the n=232 Phase 7 external cluster set remains
PRIMARY for every go/no-go call in E12/E13.
