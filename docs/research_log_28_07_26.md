# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-07-25 — Phase 0A/2 data access: gates closed, G3 verdict

**What happened.** The SEPIQ 2026 training data (`sepiq-2026/SEPIQ-2026-training-data`,
gated on HuggingFace) was downloaded for the first time this session —
`data/raw/` had been empty prior to this (only `.gitkeep`), despite earlier
planning documents assuming it was already in hand. Access was granted via
a user-provided HF token; the file (`AVIDa-hHER2.csv`, 499.3 MB, 1,843,875
rows × 36 columns) plus its `README.md` and (empty) `LICENSE` were pulled
down and hashed (`data/reference/raw_manifest.yaml`).

**G3 verdict: PROCEED SIMPLIFIED.** 7,316 labeled binders in the corpus;
3,746 (51.2%) carry at least one usable competition-assay value across the
Trastuzumab/Pertuzumab/RabMAb sublibrary columns. That lands inside the
roadmap's 1,000–5,000 bracket, not the >5,000 full-pipeline bracket and
nowhere near the <1,000 pivot bracket. Tier 1 survives, at reduced scale.
Full counts and the bias analysis (competition-assayed binders skew toward
higher NGS read depth and stronger enrichment scores — an ascertainment
effect, not a random subsample) are in `docs/g3_verdict.md`.

**What contradicted the roadmap's assumptions, plainly:**

1. **A third competitor exists that was never in the plan**: an anti-HER2
   rabbit monoclonal antibody ("RabMAb", Cell Signaling D8F12), tested
   under the same panning design as Trastuzumab and Pertuzumab, with
   comparable data coverage (41.3% of binders vs. 39.3%/37.8%). No
   structural epitope reference for it exists yet in the project's
   literature set — 1N8Z/1S78 only cover Trastuzumab/Pertuzumab.
2. **The `TRAS`/`PERT`/"IE score" schema in the roadmap was speculative and
   wrong in the specifics.** Real columns are 26 continuous per-sublibrary
   IE-scores (`Marin-*`, temperature × cycle × replicate) plus two
   aggregates (`background_IE_score`, `target_IE_score`). "Competition" is
   not a precomputed field anywhere in the file — it has to be derived by
   differencing antibody-blocked IE-scores against the unblocked `Her2*`
   baseline, which is Phase 2 work, deliberately not done this session.
3. **The corpus is a single alpaca's repertoire** ("Marin"), not a
   multi-animal pool — simplifies any future camelid-divergence analysis
   (fewer confounds) but also means there is no cross-animal generalization
   evidence available from this release alone.
4. **Binder labels are far rarer than "1.84M sequences" suggests.** Only
   19,367 rows (1.05%) carry any `Yes`/`Not` call at all; 98.95% are
   `non-sig.` or `noise`. Tier 2 (binder/non-binder supervision) is ~19K
   labels, not 1.84M — the 1.84M is Tier 3 (unlabeled) scale only.
5. **The competition-assay values are strongly unimodal**, not bimodal
   (`reports/figures/g4_competition_ie_score_distribution.png`). There is
   no natural distribution-derived compete/non-compete threshold; Phase 2
   will need a reasoned rule, not a modality cut.
6. **Only 5 challenge target clones are published, not 7** (ONU11, ONU13,
   ONU23, ONU24, ONU429, per the challenge HF Space's "Tracks" tab), and one
   of them (ONU11) is labeled `noise` in the training data — not a
   confirmed binder. G6 ("are the blind targets guaranteed binders?") is
   answered directly: no.
7. **G2/G2b (submission residue numbering and format) remain genuinely
   BLOCKED** — the challenge platform states submission formats and
   templates are still being finalized. `src/her2_numbering.py` and
   `src/submit.py`'s schema were deliberately left provisional rather than
   guessed at, to avoid locking in a wrong numbering convention (the
   roadmap's own highest-risk failure mode).

**Gates closed this session:** G1 (closed), G3 (closed), G5 (closed), G6
(closed), G9 (closed). Partial: G4, G7, G10. Still blocked: G2/G2b, G8. Full
evidence trail in `docs/gates.md`.

**Engineering changes:** `configs/targets.yaml` now lists the real 5 target
IDs instead of `TARGET_0N` placeholders. `python -m src.submit --null`
produces a 3,150-row (5 targets × 630 provisional residues) submission that
passes `--validate`; `pytest -q` is 8/8 green. No submission template exists
yet from the organizers to validate against.

**Explicitly not done this session** (deferred to the next phase, now that
the G3 branch is known): MMseqs2/clustering, split generation, feature
engineering, embeddings, model training, and the broader Phase 1 EDA. The
G3 verdict determines what that EDA should specifically look for (e.g., the
read-depth bias found here should be a named covariate in the cluster/EDA
work), so it was correctly sequenced after this session, not before.

**Next:** Phase 1 EDA and cluster-aware split design, informed by the
PROCEED SIMPLIFIED verdict and the read-depth bias documented in
`docs/g3_verdict.md`.

---

## 2026-07-26 — Phase 0D: assay decoding, redundancy analysis, supervision strategy

**What happened.** Every one of the 26 `Marin-*` competition-assay columns
was decoded to a named panning condition, the panning/sequencing workflow
that produced them was reconstructed, and a Spearman correlation /
hierarchical clustering / PCA analysis was run on the 26 raw columns
(numeric analysis only — no feature engineering, no embeddings, no splits,
no model training). Full writeup: `docs/assay_dictionary.md`. The HF
dataset card was re-fetched this session (unauthenticated, via the public
metadata API and rendered page, since no `HF_TOKEN` was available) rather
than trusted from memory; it confirmed the dataset's commit sha is
unchanged (`9ab83abe...`) since the 2026-07-24 authenticated download, so
the cached `data/raw/README.md` is current
(`data/reference/raw_api/dataset_card_refetch_2026-07-25.md`).

**Column mapping: 26/26 DOCUMENTED, 0 UNVERIFIED.** Every sublibrary column
maps to a named condition (negative control, unblocked `Her2` baseline, or
one of three antibody-blocked competition arms) straight from
`data/raw/README.md`'s own control-group and aggregation-rule tables — no
column required guessing. The one thing genuinely unresolved is carried
forward, not invented: the numeric compete/doesn't-compete threshold,
explicitly deferred to Phase 2 as before.

**Sign convention.** Global rule STATED verbatim in the README (lower
IE-score = more likely to bind). The competition-arm-specific direction —
a clone competing with (blocked by) antibody X shows a *higher* IE-score in
the X-blocked arm relative to its matched same-phase `Her2` baseline — is
INFERRED, reasoned explicitly by chaining that global rule with the
README's qualitative "signal may be reduced" statement for blocked
libraries. Marked INFERRED per this phase's own instruction, not asserted
as STATED.

**Redundancy finding, the most surprising result this session.** The 26
columns split into two disjoint experimental phases ("1st" vs "2nd") that
never co-occur for a given condition — a structural fact readable off the
column names but not previously called out in `docs/data_inventory.md`.
This phase/cycle/temperature batch structure drives a large share of the
observed correlation, in places *more* than antibody identity does:
`Her2_Trastuzumab_C3` correlates with Pertuzumab at rho=0.87–0.89, higher
than with its own `Trastuzumab_C1`/`C2` replicates (rho≈0.51–0.54).
Consequently: **Trastuzumab does not cluster as one clean block** (`C1`/`C2`
split from `C3`), and **RabMAb does not form its own group** either
(`RabMAb.37C` sits inside the Pertuzumab/`Tras_C3`/`Her2`-baseline cluster;
`RabMAb.4C` is the most idiosyncratic single column in the set). PCA on two
independently-constructed samples (783 complete-case rows; 277,631
median-imputed rows with ≥6/26 non-null) agree closely: **~8–11 effective
independent dimensions**, not 26 and not simply 3 — meaningful redundancy,
but not collapsible to "one score per antibody." Full numbers, heatmap,
dendrogram, scree plot: `reports/ie_score_spearman_corr.csv`,
`reports/figures/ie_score_corr_heatmap.png`,
`reports/figures/ie_score_dendrogram.png`,
`reports/figures/ie_score_pca_scree.png`,
`reports/ie_score_analysis_summary.json`.

**Supervision-strategy recommendation (`docs/supervision_strategy.md`),
ranked, explicitly conditional on Phase 2:**

1. **Hybrid (D):** multi-task regression on baseline-differenced scores
   over a reduced ~8–11-dimensional effective target set, with binary
   compete/non-compete calls derived downstream by thresholding the
   regression output rather than trained as a classification loss directly.
2. Pure multi-task regression (B), as a fallback if D's extra calibration
   step isn't worth the engineering time.
3. Pure binary classification (A), acceptable under time pressure only if
   built on the baseline-differenced score, never a raw-column threshold.
4. Latent competition embedding (C) — not recommended this phase; too
   little densely-observed data (783–277K rows depending on completeness
   threshold, against only 3,746 labeled binders total) to reliably
   disentangle antibody axes from batch axes.

The distribution being unimodal (established last session, reconfirmed
in scope this session) rules out a clean, distribution-derived binary
target, which is the central reason regression-flavored options (B, D)
outrank pure classification (A). **What Phase 2 must resolve before this
ranking is final:** the exact per-column baseline-differencing pairing
rule, the numeric (reporting-time) threshold itself, whether the ~8–11
effective dimensions found here on *raw* scores survive baseline-
differencing, and how many of the 3,746 labeled binders keep a
non-degenerate score after differencing.

**RabMAb structural gap, restated with teeth:** despite having the
*highest* per-binder data coverage of the three competitors (41.3%,
`docs/g3_verdict.md`), RabMAb (Cell Signaling D8F12) has no known
co-crystal structure with HER2 anywhere in this project's literature set,
unlike Trastuzumab (1N8Z) and Pertuzumab (1S78). Every supervision option
in `docs/supervision_strategy.md` produces, for RabMAb, an *unlocalized*
competition signal until a D8F12 co-structure or vendor epitope-mapping
reference is separately sourced — flagged for whoever picks up Phase 3
(composite prior) or Phase 8A (structural modelling), not resolvable from
the training CSV itself.

**Gates:** G4 narrowed from PARTIAL to PARTIAL-with-only-the-threshold-open
(`docs/gates.md`) — competitor mapping and sign convention now resolved;
numeric threshold remains explicitly Phase 2. G7 (paratope scoring) not
touched this session — no new evidence bears on it.

**Explicitly not done this session** (per scope): no feature engineering,
no embeddings, no MMseqs2, no splits, no model training, no baseline-
differenced label construction (that's Phase 2). The correlation/PCA
analysis was run on raw IE-scores only, deliberately, so its ~8–11-
dimension finding is a property of the raw assay design, not yet of any
derived label.

**Next:** Phase 2 (or Phase 1 EDA first, per the roadmap's own ordering) —
baseline-differencing methodology, then the numeric threshold, informed
directly by this session's phase/cycle structure and redundancy findings.

---

## 2026-07-27 — PR #1 merged: Phase 1 sequence-quality-audit EDA (`src/eda/sequence_quality.py`)

Reviewed and merged Hema's (`hemahema2803-sys`) initial EDA script. Zero
blockers: correctly targets `data/raw/AVIDa-hHER2.csv` (not the IL-6 set),
read-only, no data written/staged, hash-based dedup (no O(n²)), AA
validation scoped only to the `sequence` column. Run against the real
1,843,875-row file, its output matched the committed G3/data-inventory
numbers exactly (0 duplicates, 0 missing, 0 invalid AA, length 100–199 aa,
mean 129.10/median 129/std 4.23). Filed six non-blocking follow-ups on the
PR (stray `.pyc` files committed, no `reports/` output yet, full-column
CSV read, a cosmetic duplicate-percentage denominator, and a note that
exact-dedup ≠ clonal-redundancy for a VHH library).

---

## 2026-07-28 — Phase 1 EDA: distributional analysis (composition, length, read depth, IE-scores, label balance)

**What happened.** Full Phase 1 distributional EDA, per the roadmap's own
Phase 1 scope (`README.md` §4) minus clustering and split design, which are
explicitly deferred to the next session. One script,
`src/eda/phase1_distributions.py`, computed all five reports directly
against `data/raw/AVIDa-hHER2.csv` using polars lazy/streaming aggregation
(per-column single-pass scans, not a full 1.84M-row materialization, to stay
inside a memory-constrained environment) — read-only, `usecols`-scoped
throughout. Output: `reports/eda/` (five markdown reports, one index, JSON/CSV
aggregates, five figures). Every headline count reconciled exactly against
`docs/g3_verdict.md` and `docs/data_inventory.md` (1,843,875 total; 19,367
labeled; 7,316 binders; 3,746 competition-usable) — no discrepancies found
requiring correction, only added precision.

**Headline finding: the IE-score "unimodal" read in `docs/g3_verdict.md`
was a resolution artifact, and the truth is more specific and more useful
than either "unimodal" or "bimodal."** All 26 raw `Marin-*` columns are
individually bimodal (2–3 dominant peaks; the earlier full-`[-500,500]`-range
plot visually collapses this near zero). The mechanism: the IE-score is
`ln(p-value)` from a chi-square test on tiny integer NGS read counts
(corpus-wide median `total` = 1 read, confirmed in `read_depth.md`), so it
is a near-discrete quantity — the top 2 exact values cover 79–92% of every
raw column's non-null mass, verified by exact value grouping independent of
any histogram bin choice. Separately, and independently, `target_IE_score`
and `background_IE_score` were found to encode missingness as a fake `0.0`
rather than a null: **52.3%** of `target_IE_score` and **28.7%** of
`background_IE_score` are exactly `0.0` if and only if none of that row's
constituent per-sublibrary columns had any data (a clean, 100%-verified
cross-tabulation, zero off-diagonal rows either direction) — the file's
documented "0% null" for these two columns is technically true but
substantively hides a third-to-half of each column being non-data. Full
writeup and Phase-2 implications: `reports/eda/ie_scores.md`.

**Consequence for Phase 2 supervision.** This does not overturn
`docs/supervision_strategy.md`'s existing ranking (Hybrid D — multi-task
regression on baseline-differenced scores — ranked first); it strengthens
the reasoning behind it. A threshold read off any raw column's own two-peak
split would likely be rediscovering the read-depth/detection-threshold
artifact, not a biological competition signal; the aggregates cannot be used
as regression targets or features at all without first excluding or
explicitly flagging their `0.0` sentinel. Both are new, concrete
implementation requirements for whoever picks up Phase 2 baseline-differencing.

**Length tails resolved.** Both distribution tails are real but tiny and
essentially disjoint from the labeled data: 706 sequences ≤105 aa (703 of
706 unlabeled `non-sig.`) and 10 sequences ≥190 aa (10 of 10 unlabeled
`non-sig.`, none flagged binder or non-binder). The 10 long sequences carry
no fusion/tag motif beyond a 6×His tag that turned out to be **universal
across the entire 1,843,875-sequence corpus** (a new finding from the
sequence-composition task: every clone carries an invariant vector-derived
`MAQVQL...` N-terminal and `...QTVTVSSHHHHHH` C-terminal tail, discovered via
a fixed-terminus positional-entropy proxy) — so their extra ~60–70 residues
remain unexplained by any known tag and are recommended for ANARCI to
adjudicate (numbering failure or a duplicated-domain signature) rather than
a length pre-filter decided from this session alone. Full reasoning:
`reports/eda/length_analysis.md`.

**Read-depth bias reconfirmed at higher precision.** `docs/g3_verdict.md`'s
qualitative "roughly 2×" claim reproduces exactly under independent
recomputation: competition-assayed binders carry 2.069× the mean and 2.154×
the median NGS read depth of non-assayed binders. `reports/eda/read_depth.md`.

**Label balance and per-competitor counts reconfirmed line-for-line**
against `docs/g3_verdict.md`'s tables (including the full 8-row overlap
breakdown), independently recomputed rather than copied.
`reports/eda/label_balance.md`.

**Sequence composition passes as a sanity check** (0 invalid residues
corpus-wide, entropy near-maximal and statistically indistinguishable across
binder/non-binder/unlabeled groups, as expected for a framework-dominated
corpus) while surfacing one real, modest, code-generated signal: binders run
~8–12% relatively higher in Arg/Ala and lower in Tyr/Ile than non-binders.
Flagged as a hypothesis for a CDR-restricted follow-up (Phase 4), not
interpreted biologically yet — composition at the whole-sequence level
cannot separate framework effects from paratope effects.
`reports/eda/sequence_composition.md`.

**Explicitly not done this session** (per scope): MMseqs2/clustering, split
generation (`splits.parquet`), any cluster-membership-dependent view
(within-cluster label purity, cluster-size-weighted balance,
cluster-wise competition coverage), feature engineering, embeddings, ANARCI
numbering (recommended above, not run). All deferred to the clustering
session, consistent with the roadmap's own phase ordering.

**Next:** Phase 1 clustering (MMseqs2 at 90/70/50% identity) and frozen
split generation, informed directly by this session's length-tail
recommendation (flag via ANARCI, not a pre-filter) and the IE-score
discreteness/sentinel findings (baseline-differencing is now a documented
requirement, not just a preference, for whoever implements Phase 2 label
construction next).
