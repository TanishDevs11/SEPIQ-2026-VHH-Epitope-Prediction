# Phase 12 (post-Phase-9 extension, E12): improved whole-surface prior

**Update 2026-08-17 (Phase 13 / E13):** the pooled-residue PR-AUC check in
§3 below (0.1542 vs. 0.1553, reported as "essentially a tie") is
**superseded by Phase 13's per-case metric** — the framing this project's
actual deployment decisions have been made on since Phase 9. Scored
per-case instead of pooled, v2 is WORSE than v1 on real HER2 ground truth
(mean PR-AUC 0.0715 vs. 0.0605, driven by two real losses) and the
blending recipe itself does not clear significance over simpler
alternatives on the n=234 corpus. **Composite Prior v2 was NOT deployed.**
See `reports/phase13_reevaluation/README.md` for the full re-evaluation
and verdict. The rest of this document is left as originally written,
for an accurate record of what Phase 12 found and reasoned at the time.

**Date:** 2026-08-17. The one primary improvement bet (SCOPE LIMIT) of the
post-Phase-9 extension. Read-only w.r.t. every frozen artifact — writes to
a NEW file, `data/reference/her2_residue_prior_v2.parquet`, and never
touches `her2_residue_prior.parquet` (the Phase 9-deployed prior) or
`submissions/latest.csv`. Full ablation methodology, weighting derivation,
and the domain-coverage table: `ablation_results.md`,
`composite_prior_v2_summary.md`.

## 1. Ablation: four candidate terms on the Phase 7 external corpus

Four generic (antigen-agnostic) per-residue terms, each tested for PR-AUC
against the real 4.5 A true epitope across the Phase 7 external corpus,
using a paired per-structure delta (PR-AUC minus that structure's own
uniform-prevalence baseline) plus a sign test — the same methodology this
project has used since Phase 4:

| term | n | mean delta over baseline | sign test p |
|---|---:|---:|---:|
| accessibility (relative SASA) | 234 | +0.061 | 9.0e-63 |
| protrusion (CA neighbor-density proxy) | 234 | +0.059 | 8.8e-49 |
| nb_epitope_propensity (leave-one-out residue-type log-odds) | 234 | +0.035 | 1.1e-34 |
| camelid_divergence (Phase 11's signal, n=94 subset) | 94 | +0.012 | 4.5e-06 |

**All four terms clear significance on the properly-powered corpus.** A
genuinely interesting wrinkle for the camelid term specifically: Phase 11's
own general test (mean-divergence-rate enrichment, epitope vs. whole-chain
background) did NOT reach significance (p=0.294, n=94). This PR-AUC-framed
test — does divergence, used as a per-residue *ranking* signal, beat a
random ranker's expected precision — DOES (p=4.5e-6, same n=94). The two
tests measure genuinely different things (a raw rate contrast vs. full
ranking utility), and PR-AUC is the more decision-relevant framing here
because it is this project's own scored metric (gate G5). Both results are
reported, not just the one that looks better — the general takeaway is
that camelid divergence carries real but modest signal, not zero and not
strong.

## 2. A real design flaw caught before shipping

A first pass at combining these four terms into Composite Prior v2 used
each term's raw PR-AUC delta (0.01-0.06) directly as its blend weight
against `composite_prior_static`'s weight of 1.0. Checked directly before
accepting the result (top-30/65/100 domain distribution and real-epitope
recall from Phase 10's catalog): **that first-pass v2 was statistically
IDENTICAL to v1 in what it actually ranked highest** — the new terms'
weights were two orders of magnitude too small to move a single residue's
rank. This is a real methodological finding, not a footnote: statistically
significant terms can still be practically inert if blended carelessly.

**Fixed, not silently patched.** Weighting redesigned as two steps:
`composite_prior_static` (the only term with real HER2 ground-truth
validation, Phase 9) keeps a fixed 0.5 share; every term that clears the
significance gate splits the remaining 0.5 proportional to its *own* mean
delta relative to the other gated terms (not absolute magnitude). This is
still a reasoned choice, not fit to the 3-5 real HER2 cases — the 0.5/0.5
split and the "proportional-among-gated-terms" rule were decided from the
general-corpus ablation evidence alone.

**Weights used:**

| term | weight |
|---|---:|
| composite_prior_static | 0.500 |
| accessibility | 0.183 |
| protrusion | 0.176 |
| nb_epitope_propensity | 0.106 |
| camelid_divergence | 0.035 |

**Hard `exposure_mask` gate also removed**, a second deliberate change from
v1: 20 of the 65 pooled real epitope residues in Phase 10's catalog (31%)
have `exposure_mask == 0` under the old binary apo-SASA cutoff — checked
directly before making this call. A hard multiplicative gate would zero
real epitope mass regardless of how good the new terms are. Replaced with
the continuous, ablation-scored `accessibility` term.

## 3. Does it actually change anything? Checked honestly, not assumed

**Domain-level mean/max mass, v1 vs. v2:**

| domain | mean v1 | mean v2 | max v1 | max v2 |
|---|---:|---:|---:|---:|
| Domain I | 0.095 | 0.243 | 0.641 | 0.822 |
| Domain II | 0.177 | 0.329 | 0.592 | 0.806 |
| Domain III | 0.061 | 0.219 | 0.296 | 0.619 |
| Domain IV | 0.159 | 0.313 | 0.628 | 0.887 |

Every domain's mean and max rose — expected, since a normalized additive
blend raises the floor everywhere, not just where it's needed. **The more
relevant test is whether the RANKING changed** — does Domain I/III now
compete for top-N slots against Domain II/IV, not just get a uniform
rescale:

| top-N by score | v1 domain mix | v2 domain mix | v1 recall of Phase 10 catalog | v2 recall |
|---|---|---|---:|---:|
| 30 | II:16, IV:9, I:5 | II:15, IV:10, I:5 | 4/65 | 4/65 |
| 65 | II:30, IV:20, I:15 | II:26, IV:19, I:17, **III:3** | 11/65 | 11/65 |
| 100 | II:40, IV:30, I:24, III:6 | II:37, I:27, IV:27, **III:9** | 14/65 | **16/65** |

**A real, modest improvement, not a breakthrough.** Domain III starts
appearing in the top-65 (0 to 3) where it was entirely absent before, and
grows further in the top-100 (6 to 9); real-epitope-catalog recall ticks
up at top-100 (14 to 16). At the tightest cutoffs (top-30) there is no
visible change yet — the base `composite_prior_static` term's 0.5 weight
and its zero-mass-in-Domain-III structure still dominate the very top of
the ranking. This is the honest, expected consequence of the DO-NO-HARM
weighting choice: keeping half the say with the one term that has real
HER2 ground-truth backing necessarily limits how much the unvalidated
general-corpus terms can reshape the top of the list.

**Qualitative PR-AUC check against Phase 10's pooled real epitope catalog**
(n=5 poses, 65 residues — the qualitative sanity check, never the bar):
`composite_prior_static` PR-AUC 0.1542 vs. `composite_prior_v2` PR-AUC
0.1553 — essentially a tie. Reported for completeness, not weighted
heavily either way (per the extension's own standing rule, this n=5 check
is not statistically powered and was never meant to be the deciding
signal — the corpus-level ablation above is).

## 4. Verdict for Phase 13E

Composite Prior v2 exists (`data/reference/her2_residue_prior_v2.parquet`,
gitignored/regenerable, exactly like v1), gives real if modest
Domain I/III uplift in the ranking, and does not regress the qualitative
HER2 check. It is **not yet validated for deployment** — that is Phase
13E's job, per DO-NO-HARM: re-run the Phase 9 fusion ablation ladder with
v2 substituted for v1, and confirm whether v2 beats the current frozen
`submissions/latest.csv` on the properly-powered n=232/235 set specifically,
not just the modest top-N recall bump shown here. If it does not clear
that bar, v1 stays deployed — this report does not pre-judge that call.
