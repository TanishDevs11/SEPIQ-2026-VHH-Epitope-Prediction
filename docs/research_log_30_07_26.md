# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-07-30 — Phase 2: competition-assay label construction (Tasks 0-4, complete)

**What happened.** Turned the 10 antibody-blocked `Marin-*` IE-score
columns decoded in Phase 0D (`docs/assay_dictionary.md`) into Phase 3
training labels: effective per-competitor sample size against the frozen
split, the baseline-differencing transform, the threshold decision
(BINARY/CONTINUOUS/HURDLE compared empirically, with plots), and
`data/processed/labels.parquet`. No model training, per scope. Full
reports: `reports/phase2/` (indexed in `reports/phase2/README.md`).
Source: `src/labels.py`, `src/labels_figures.py`.

**Task 0 — the honesty caveat, stated once.** Before any Phase 2 number
was produced, `reports/phase2/README.md` restates the frozen split's
90%-identity CV-optimism caveat from Phase 1.5: CV estimates generalization
to close relatives of the training pool, not to the more diverse blind
targets, and every Phase 2 label-quality metric inherits this. The split
decision itself was not re-opened.

**Task 1 — effective per-competitor sample size, per fold.** Extended
`reports/clustering/redundancy.md`'s aggregated-across-folds table to a
genuine per-fold breakdown, joining the frozen `splits.parquet`
cluster/fold assignment against the per-competitor usable-positive flags.
Every fold, every competitor, lands in a narrow 86-102 independent-cluster
band (overall: Trastuzumab 481, Pertuzumab 457, RabMAb 488 - reproducing
`redundancy.md` exactly, confirming the join). No competitor is
meaningfully better- or worse-powered than the others at the per-fold
level; this gates Task 3 toward one shared modeling recipe, not
competitor-specific complexity.

**Task 2 — baseline differencing, and an unplanned finding.** Implemented
`diff_c = IE(c) - IE(Marin-Her2_37C-1st-B)` for all 10 competition columns
- `Marin-Her2_37C-1st-B` is the only Her2 baseline column measured in the
same experimental phase as every competition column, so it is used for all
10, including the four 4C sub-conditions for which no phase-1st, 4C-specific
baseline exists at all (a disclosed data gap, not a shortcut). Sign
convention restated explicitly: a rise in IE-score from baseline to the
blocked arm is the competition signal. The formula structurally never reads
`background_IE_score`/`target_IE_score` (their documented 52.3%/28.7%
0.0-as-missing sentinel, `reports/eda/ie_scores.md`), enforced by an
`assert`, not just a comment. **Finding:** the matched baseline column is
itself the scarcest phase-1st column in the dataset, so baseline-
differencing costs a further ~40% attrition beyond G3's raw "has
competition data" count - 2,874/2,768/3,024 usable binders shrinks to
1,709/1,647/1,819 that actually produce a non-missing differenced score.

**Task 3 — the threshold decision, resolved empirically.** Showed the
differenced signal is discrete at low read depth (top-4 exact-value mass:
98.5% at 1-9 total reads, collapsing to 5.4% at 300+ reads - a clean,
monotonic depth-driven quantization curve) but remains unimodal at every
depth, confirming no natural valley exists to threshold at. Reused the
dataset's own established significance magnitude (+-1.3) as the BINARY
cutoff, with the caveat stated explicitly that this repurposes a threshold
calibrated for single-condition IE-scores, not a difference of two.
Compared three formulations on the labeled data: BINARY discards 51-68% of
the usable population to an ambiguous middle band (worst for RabMAb, which
also has the largest CONTINUOUS-usable population - BINARY specifically
squanders its data advantage); CONTINUOUS and HURDLE share the same usable
count by construction (hurdle is an architecture choice, not an additional
masking choice). A `depth >= 10` filter (chi-square expected-cell-count
rule of thumb) removes under 1% of the already-differenced population,
because differencing already acts as an implicit depth filter (median
depth of the differenced-usable population is 143-159 reads, versus 56 for
the raw "has competition data" population). **Ranked recommendation:**
CONTINUOUS regression on the differenced score, primary for all three
competitors; HURDLE as the natural downstream architecture (motivated by
depth-driven ascertainment missingness, not a random mechanism); BINARY
derived downstream for reporting only, never the training target. No
competitor-specific formulation deviation is justified by the evidence.

**Task 4 — the label table, assertion-gated.** `data/processed/labels.parquet`
- 19,367 rows, exactly matching `splits.parquet`. Per competitor:
`diff_<competitor>` (continuous), `missing_<competitor>` (mask),
`label_<competitor>` (primary - CONTINUOUS, gated to binder + non-missing +
depth-ok: 1,698/1,641/1,810 usable), `binary_<competitor>` (downstream-
derived, reporting only: 767/808/589 usable). Four build-time assertions
enforced (no aggregate-zero columns, every label traces to a non-missing
measurement, primary labels are binder-only, row IDs align exactly with the
frozen split) - the build raises rather than silently writing a bad table.
Provenance header (`reports/phase2/labels_provenance.json`) records the
formula, sign convention, cutoff, depth filter, and the raw-CSV SHA-256
reused from `data/reference/raw_manifest.yaml`. `labels.parquet` itself is
gitignored, consistent with `splits.parquet`'s existing convention - not
committed to git.

**Session summary.** The real, effective per-competitor sample size for
Phase 3 supervision is 1,647-1,819 baseline-differenced, depth-filtered
labeled binders (not the 2,768-3,024 raw G3 headline count, and not the
19K+ "has any competition data" corpus-wide figure) - all three competitors
within ~10% of each other, so a shared modeling recipe applies equally.
The primary Phase 3 target is CONTINUOUS regression on the baseline-
differenced score; a binary call is available downstream for reporting but
was never fit as a training target, consistent with `docs/supervision_strategy.md`'s
Hybrid-D ranking, now confirmed empirically rather than only argued
theoretically. Every number in this session inherits the 90%-identity
CV-optimism caveat restated in Task 0 - CV performance on these labels
should be read as generalization to close relatives of the training pool,
not to the blind targets.

**Next:** Phase 3 (composite HER2 residue prior) can proceed independently
of this phase's gate (it does not depend on competition labels). Phase 4
(classical ML baseline) and any competition-head modeling should build on
`data/processed/labels.parquet`'s `label_<competitor>` columns directly,
respecting the gating already applied (binder + non-missing + depth-ok)
rather than re-deriving it from the raw CSV.
