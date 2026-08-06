# Phase 2: competition-assay label construction

**Started 2026-07-30.** Builds on the frozen split (`reports/clustering/`,
2026-07-29) and the Phase 0D assay decode (`docs/assay_dictionary.md`,
`docs/supervision_strategy.md`, 2026-07-25/26). Scope: turn the 10
antibody-blocked `Marin-*` IE-score columns into Phase 3 training labels —
effective sample size, baseline differencing, the threshold decision, and
`data/processed/labels.parquet`. No model training.

## The caveat that propagates through every number below

**Stated once here, then carried by reference, not re-argued.** The frozen
split (`data/processed/splits.parquet`) groups the 19,367 labeled clones by
MMseqs2 cluster at **90% sequence identity**, not the 50% that would be the
more honest estimate of generalization to genuinely novel VHHs. That choice
was forced, not preferred: at 70%/50% identity the labeled set collapses
into 291/24 clusters, two of which absorb 61–62% of all labeled data —
structurally unsplittable into balanced folds
(`reports/clustering/redundancy.md`, `docs/research_log_29_07_26.md`). 90%
was the only threshold where the labeled set is simultaneously splittable
and meaningfully protected against near-duplicate leakage.

**Consequence for Phase 2 and beyond:** cross-validation on this split
measures generalization to VHHs that are ≥90% identical to something already
in the training pool. The 5 (formerly 7) blind targets scored by the
challenge are not guaranteed to be that similar to anything in this
single-alpaca repertoire — they are new sequences from the same challenge,
not confirmed near-duplicates of the labeled set. **Every label-quality
metric produced in this phase — effective sample sizes, per-fold label
counts, any future CV score computed against these labels — inherits this
optimism.** A number that looks solid under 90%-grouped CV should be read as
"solid generalization to close relatives of known clones," not "solid
generalization to the blind targets." This is a disclosed, structural
property of the frozen split, not a Phase 2 finding, and it is **not**
re-opened or re-argued here — see `reports/clustering/` for the original
three-way evidence (cluster collapse, effective-sample-size collapse,
leakage measurement) that forced the 90% choice.

## Reports (populated over the course of this phase)

| Report | Covers |
|---|---|
| [`effective_sample_size.md`](effective_sample_size.md) | Task 1: independent clusters carrying a usable positive, per competitor, per fold — the real sample size behind the 2,874/2,768/3,024 raw clone counts |
| [`baseline_differencing.md`](baseline_differencing.md) | Task 2: the differencing formula, sign convention restated, missingness handling, and the ~40% further attrition baseline availability costs beyond raw competition-data availability |
| [`supervision_labels.md`](supervision_labels.md) | Task 3: the threshold decision — discreteness evidence, the BINARY/CONTINUOUS/HURDLE comparison, the depth-filter result, the ranked recommendation |
| [`label_table.md`](label_table.md) | Task 4: `data/processed/labels.parquet`'s schema, provenance header, and build-time assertions |

## Deliverables

- `data/processed/labels.parquet` — one row per labeled clone, baseline-differenced
  competition signal, missingness mask, and primary label per competitor.
- `src/labels.py` — the differencing transform, effective-sample-size computation,
  and label-table builder.
- `src/labels_figures.py` — the figures backing the threshold decision.

## What this means for the pipeline

**Two numbers replace the raw G3 headline counts (2,874/2,768/3,024
binders with competition data) as what Phase 3 should actually reason
about.** After cluster-grouping (Task 1), the effective independent
positive count per competitor is 457–488 clusters, closely matched across
all three. After baseline-differencing (Task 2) — which turned out to cost
a further ~40% attrition, because the one same-phase Her2 baseline column
is itself the scarcest phase-1st column in the dataset — the
regression-usable labeled-binder count is 1,647–1,819 per competitor. Both
narrowings land in the same place: **no competitor is meaningfully
better-powered than the other two**, so Phase 3 gets one shared modeling
recipe evaluated three times, not three bespoke pipelines.

**The threshold decision (Task 3) confirms, empirically rather than only
theoretically, the Hybrid-D recommendation already standing from Phase 0D**
(`docs/supervision_strategy.md`): the differenced competition signal is
discrete at low read depth (98.5% of values collapse onto 4 exact numbers
at 1–9 reads) but unimodal at every depth — there is no natural valley to
cut at, and a hard binary threshold at the dataset's own established
significance magnitude (±1.3) discards 51–68% of the usable population to
an ambiguous middle band. **`label_<competitor>` in `data/processed/labels.parquet`
is therefore the continuous, baseline-differenced score, gated to binder +
non-missing + depth-ok** — 1,698 / 1,641 / 1,810 usable labels for
Trastuzumab / Pertuzumab / RabMAb respectively. A downstream binary call is
carried (`binary_<competitor>`) for reporting only, never as the training
target. A useful, unplanned finding: because differencing already requires
the scarce baseline column, it acts as an implicit depth filter — an
explicit `depth >= 10` filter on top removes under 1% more, so it is kept
as free insurance rather than debated as a real tradeoff.

**Every number above inherits the 90%-identity CV-optimism caveat stated at
the top of this document.** These are the label counts and formulations
Phase 3 should build on; how well a model trained on them generalizes to
the actual blind targets is a separate, harder question this phase does not
answer.
