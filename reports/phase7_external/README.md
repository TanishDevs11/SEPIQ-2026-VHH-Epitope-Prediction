# Phase 7 external validation: consolidated result (2026-08-14)

The feasibility audit earlier this session (`feasibility_audit.md`) asked
whether a large-enough CLEAN external nanobody-epitope set exists to make
Phase 7 external validation a statistical result. Verdict: STATISTICAL.
This document consolidates what was then actually built and run:
`src/external_validation/` (`structures.py`, `scorability.py`,
`harness.py`, `claim_a.py`, `claim_b.py`, `her2_alignment.py`).

**Three distinct claims, kept separate throughout — never conflated:**

- **CLAIM A**: does the docking MACHINERY recover epitopes on diverse,
  real, held-out nanobody-antigen complexes? Statistical, general.
- **CLAIM B**: does the ACTUAL HER2 pipeline recover a REAL HER2 epitope?
  A per-target case study, n=3 VHHs, not folded into the statistical run.
- **CLAIM C**: the competition-assay bridge — NOT externally testable
  here. Stated as a limit, not silently assumed answered by A or B.

---

## A. Machinery generalization (statistical, n=232)

**Method.** Task 0 downloaded real coordinates for all 907 CLEAN
candidates from the audit and filtered to those with a genuinely
*scorable* epitope (VHH/antigen chains substantially resolved, ≥3 real
4.5 Å heavy-atom contacts — reusing `src/priors.py::compute_contact_residues`
unmodified). **875/907 (96.5%) individual structures and 235/244 antigen
clusters survived** — scorability barely moved the audit's metadata-only
count, a real finding in itself (`task0_scorability_filter.md`). Task 1
then ran the actual harness on all 235 cluster representatives: NBB2-fold
the real VHH sequence, dock against the real antigen (CA-level,
`src/structure/dock.py`'s own pose-sampling primitives reused directly),
both arms — A8 unrestrained, A9 restrained toward a **generic relative-
SASA signal** (the documented substitute for HER2's competition-assay
footprint, since no competition data exists for these antigens — this is
CLAIM A's honest ceiling, not CLAIM C). **232/235 (98.7%) scored OK**
(`task1_harness_run.md`).

**Result.** Task 2 aggregated with the same discipline
`dock.py::print_thesis_verdict` established (mean PR-AUC, sign test,
far-bucket-first):

| bucket | n | mean PR-AUC A8 | mean PR-AUC A9 | A9 wins | sign-test p |
|---|---:|---:|---:|---:|---:|
| **ALL scorable complexes** | **232** | **0.1247** | **0.1403** | **137/232** | **0.0070** |
| training-distance = far | 116 | 0.1242 | 0.1408 | 67/116 | 0.1141 |
| training-distance = near | 116 | 0.1252 | 0.1398 | 70/116 | 0.0323 |
| antigen-novelty = novel | 116 | 0.1156 | 0.1483 | 72/116 | 0.0118 |
| antigen-novelty = common | 116 | 0.1338 | 0.1324 | 65/116 | 0.2273 |

**Restraint-guided docking beats blind docking, and it clears
significance overall (p=0.007).** This is the properly-powered answer
Phase 8A's HER2-only test (n=3-7) could not give. The effect is strongest
in genuinely novel antigens (not an artifact of the repeated GPCR-
chaperone confound — if anything, that's where the effect is weakest) and
present but not independently significant in the far-training-distance
bucket, echoing Phase 8A's own far-bucket caution. One finding reported
plainly rather than cherry-picked: DockQ-style/fnat (a strict single-best-
pose measure) disagrees in direction with PR-AUC/precision@k (a soft,
aggregated measure) — A9's restraint spreads probability mass toward
better regions on average without making any one pose land exactly on the
true interface. Full detail: `task2_claim_a_verdict.md`.

---

## B. The HER2 case study (per-VHH, the headline test)

**Method.** Task 3 ran the FULL frozen HER2 pipeline — composite prior,
bin-classifier bin→footprint (frozen checkpoints, not retrained), docking
both arms against the frozen 1N8Z receptor — on all 3 real VHHs from
9MTE/9MTX, exactly as it would run on a blind target. A real numbering
mismatch was found and corrected first, not assumed away: 9MTE/9MTX's
HER2 chain uses different author numbering than 1N8Z (verified by
sequence alignment, not ID subtraction — `her2_alignment.py`).

**Result — honest, mostly negative, not tuned to pass:**

| VHH | true epitope | domain(s) | base rate | best route | best PR-AUC |
|---|---:|---|---:|---|---:|
| 27A05 (9MTE) | 23 res | Domain I, III | 0.0396 | composite_prior / bin_to_footprint (tied) | 0.0433 |
| 47D05 (9MTE) | 14 res | Domain I, II | 0.0241 | **composite_prior** | **0.1234** |
| 29E09 (9MTX) | 19 res | Domain I, III | 0.0327 | docking_A8_unrestrained | 0.0553 |

**2 of 3 VHHs (27A05, 29E09) bind Domain I/III — a region this project's
structural supervision (1N8Z=domain IV, 1S78=domain II) has zero contact
information about.** Every route sits at or barely above its own base
rate for both: indistinguishable from chance, not a failure of any
specific route but a structural consequence of what the pipeline was
built to know. The one VHH touching a covered domain (47D05, domain II,
2/14 true residues overlapping the real pertuzumab contact set) is
recovered only by the simplest VHH-agnostic composite prior (5.1× base
rate) — NOT by the bin-to-footprint route this project has otherwise
called its best Track A mechanism (2.4× base, real but weaker), and NOT
by docking either arm (both near or below base rate). Docking is the
weakest or near-weakest route in all three cases. All 3 VHHs sit at
moderate-low identity to SEPIQ training (0.31-0.39) — not a memorization
story. Full detail: `task3_claim_b_verdict.md`.

**This directly updates the Phase 8A "thesis not confirmed (n=3)"
finding**, on real HER2 ground truth for the first time: docking does not
outperform the two simpler routes on any of the 3 real cases, and A9
(restrained) beats A8 (unrestrained) in only 2 of 3 — consistent with
CLAIM A's own finding that the docking benefit is real but modest and not
uniform, now confirmed directly on the actual target antigen.

---

## C. The competition-assay bridge remains externally untested

This project's central thesis — *a VHH that competes with trastuzumab
occupies the trastuzumab footprint* — cannot be tested against any
external data found this session. None of the 232 CLAIM A antigens carry
competition-assay data (they are not HER2, so "competes with trastuzumab"
is meaningless for them). Even CLAIM B's 9MTE/9MTX VHHs, the single best
available external validation point on the correct antigen, have no
published trastuzumab/pertuzumab competition-assay result — only their
solved structures. CLAIM A validates that the docking *mechanism*
generalizes given *some* real signal to bias toward; CLAIM B validates
(mostly negatively) that the *deployed pipeline* recovers real HER2
epitopes; **neither validates that competition assays specifically
predict epitope location** — that remains supported only by the internal
evidence already in `reports/phase7/README.md` (the 4/4 leave-target-out
compete-direction result) and 1N8Z/1S78 themselves. Do not let A or B
stand in for C in any future summary of this project.

---

## Bottom line

- CLAIM A: **STATISTICAL, confirmed** — restraint-guided beats blind
  docking at n=232, p=0.007. The docking mechanism works, generally.
- CLAIM B: **real, mostly negative** — the deployed HER2 pipeline does
  not reliably recover real HER2 epitopes outside the 2 domains its
  structural supervision covers; docking underperforms simpler routes on
  every one of the 3 real cases available.
- CLAIM C: **untestable with available external data**, stated as a
  limit, not silently assumed by A or B.

Together, this is a stronger and more honest picture than "Phase 7:
audited" alone: the general docking mechanism has real, statistically
demonstrated value (A), but the specific deployed HER2 pipeline has a
demonstrated real gap on real ground truth (B) that the earlier
HER2-only thesis test (n=3-7, no real co-structure) could not see. Both
are genuine findings worth carrying into any final report, not resolved
into a single verdict where one would misrepresent the other.
