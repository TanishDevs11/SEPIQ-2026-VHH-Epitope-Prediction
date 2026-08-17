# Phase 11 (post-Phase-9 extension, E11): camelid-divergence prior (A2b)

**Date:** 2026-08-17. **Gate:** CONDITIONAL GO per G10 (`docs/gates.md`) —
every HER2-specific result below inherits the labelled assumption that the
immunogen was the full P04626 ECD (matching the official challenge
construct), not a confirmed fact. Read-only w.r.t. every frozen artifact.

Two tests, per the extension plan's own ordering (statistically powered
first, HER2-specific qualitative check second):

## 1. General cross-antigen test (statistically powered arm)

**Scope correction made before running anything** (documented, not
assumed going in): the camelid-divergence hypothesis — does a camelid's
own paratope preferentially target regions of an antigen that differ from
the camelid's version of that same protein — only makes sense for antigens
that are themselves human proteins with a camelid ortholog to compare
against. A viral capsid or bacterial toxin antigen is already 100% foreign
to a camelid; there is no divergence gradient to test. So the Phase 7
n=235 scorable external cluster set is not the right denominator here —
only its human-origin subset is.

**Real funnel, not assumed:**

| step | n |
|---|---:|
| Phase 7 scorable external clusters (all antigens) | 235 |
| Human-origin antigen clusters | 115 |
| Resolved a UniProt accession for the antigen chain (RCSB SIFTS mapping) | 111 |
| Resolved a gene name for that accession | 110 |
| Resolved a Vicugna pacos (alpaca) ortholog in UniProt | 94 |

**94 real, independently-scored structures** — comparable in order of
magnitude to Phase 6's per-competitor sample sizes, well above this
project's usual "single digits is too small" floor.

**Method, per structure:** real pairwise global alignment (BLOSUM62,
affine gaps — the same method `her2_alignment.py` already established)
between the antigen's own PDB chain sequence and its Vicugna pacos
ortholog sequence, giving a divergent/conserved verdict for every aligned
residue. `background_divergence_rate` = mean over all aligned antigen
residues; `epitope_divergence_rate` = mean over the real 4.5 A true-epitope
residues (`src.priors.compute_contact_residues`, unmodified — the same
function behind every epitope in this project). `delta` = epitope rate
minus background rate, per structure. Sign test across structures (same
methodology as Phase 4/6/7's sign tests).

**Result:**

| metric | value |
|---|---:|
| n scored structures | 94 |
| delta > 0 (epitope more divergent than background) | 51 |
| delta < 0 | 40 |
| delta = 0 | 3 |
| mean delta | +0.0496 |
| median delta | +0.0180 |
| sign test p-value | **0.294** |

**Verdict: NOT CONFIRMED.** The direction is right — both the mean and
median delta are positive, and more structures show epitope-more-divergent
than the reverse (51 vs 40) — but the sign test does not clear
significance at n=94 (p=0.294, nowhere near the p<0.05 conventional bar,
and well above Phase 4's p=4.8e-7 or Phase 7 CLAIM A's p=0.007 for
comparison). Reported honestly as a real, if statistically inconclusive,
directional trend — not rounded up to a win, per this project's standing
discipline (Phase 6, Phase 7's A8-vs-A9 thesis test).

Full results: `general_divergence_results.csv` (94 rows, one per
structure); full funnel and metric table: `general_divergence_test.md`.

## 2. HER2-specific test (qualitative, E10's 5-pose catalog)

Human P04626 full-length ECD (residues 1-624) vs. its Vicugna pacos ERBB2
ortholog, UniProt `A0A6I9IK38` (the only Vicugna pacos ERBB2 entry in
UniProt) — 92.3% identity, 624 aligned positions, 7.7% overall
per-residue divergence rate.

| region | n residues | divergence rate |
|---|---:|---:|
| Whole ECD (background) | 624 | 7.7% |
| Trastuzumab footprint | 42 | 7.1% (~background, no enrichment) |
| Pertuzumab footprint | 118 | 4.2% (below background) |
| **Real epitope catalog (Phase 10, 5 poses pooled)** | 65 | **15.4% (~2x background)** |

| domain | n residues | divergence rate |
|---|---:|---:|
| Domain I | 195 | **10.8%** (highest of the four ECD domains) |
| Domain II | 125 | 2.4% (lowest) |
| Domain III | 168 | 7.7% |
| Domain IV | 114 | 7.9% |

**A real, suggestive pattern, but n too small to call confirmed on its
own:** the pooled real epitope catalog sits at roughly 2x the background
divergence rate, and Domain I — the domain every one of Phase 10's 5 real
VHH poses touches — is also the single most divergent ECD domain. Neither
known mAb footprint (trastuzumab, pertuzumab) shows this enrichment;
pertuzumab's footprint is if anything *more* conserved than background.
This is consistent with (not proof of) the idea that camelid nanobodies,
raised against the fully human antigen, preferentially recognize the parts
of HER2 that read as most "foreign" against the camelid's own version —
but with only 65 pooled residues across 5 non-independent poses (they
share the same antigen and largely overlapping domain calls), this is
exactly the qualitative-sanity-check role the extension plan assigned it,
not a second statistical test.

## Overall verdict for Phase 12E

**Do not treat camelid-divergence as a confirmed, validated feature.** The
properly-powered general test (n=94) does not clear significance
(p=0.294) — a real, honestly-reported negative-leaning result, matching
this project's pattern from Phase 6 (embedding comparison) and Phase 7
(A8-vs-A9 docking thesis) of not rounding a directional trend up to a win.
The HER2-specific qualitative check is more suggestive (2x enrichment,
Domain I as both the most divergent domain and the real-epitope hotspot)
but is not independent evidence at a scale that could stand alone.

**Recommendation, consistent with the extension's own SCOPE LIMIT and
DO-NO-HARM rules:** Phase 12E may still *ablate* a camelid-divergence
feature as one candidate term among several (conservation, protrusion,
accessibility, nanobody-epitope statistics) — that was always the plan's
intent ("each term is ablated individually... report which help"), and
this result does not forbid trying it. But Phase 12E must not report a
divergence-informed prior as validated by Phase 11 — only as a term whose
own ablation result on the n=232/235 set will say whether it earns a
place in Composite Prior v2, exactly like every other candidate term.
