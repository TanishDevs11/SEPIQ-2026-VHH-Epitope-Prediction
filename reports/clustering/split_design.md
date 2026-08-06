# Split design: cluster-aware StratifiedGroupKFold (design only, not frozen)

**Phase 1.5, Task 4.** Source: `src/splitting.py::design()`, run against the
19,367 labeled clones, their Task 1 cluster assignment at the primary
threshold, and `data/raw/AVIDa-hHER2.csv` (read-only, `total`/`sequence`
length only). This is a **design**, not the frozen artifact — no
`splits.parquet` is written by this step; that is gated on the Task 5
verification pass. Full numeric output: `reports/clustering/split_design.json`.

## 1. Primary identity threshold: 90%, not 50%

Set to **90%** after Tasks 1-3's real numbers, not the 50% floated going
into this session as "the more honest generalization estimate to novel
VHHs":

- **Task 1/2**: at 50%/70% identity the labeled clones collapse into 24/291
  clusters, dominated by two mega-clusters holding 61-62% of all labeled
  data — 17-30 *effective* (independent) clusters for every label category,
  not splittable into balanced folds at all.
- **Task 3**: 90% identity gives a 5x reduction in near-duplicate
  cross-partition leakage versus a naive random split (0.063% vs. 0.31% of
  sampled pairs ≥90% identical), with the residual risk small and disclosed
  rather than zero. Coarser thresholds are, ironically, even safer on this
  specific axis (0% residual at 50%) — but that safety is bought entirely
  by having almost no usable groups to split with in the first place.

90% is the threshold at which the labeled set is both **splittable into
balanced, reasonably-sized groups** (8,186 clusters; 721 binder-carrying;
450-490 per competitor) **and** meaningfully protected against
near-duplicate leakage. This is a direct, evidence-driven reversal of the
default suggested at the start of this session, and the reasoning is
recorded in full in `reports/clustering/redundancy.md`,
`reports/clustering/leakage.md`, and `docs/research_log_29_07_26.md`.

## 2. Fold count and held-out test reservation

**5 folds, `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`**,
groups = 90%-identity cluster ID, stratified by binary binder label. Fold 0
is reserved as a **frozen held-out test set**, never used for
hyperparameter tuning or model selection; folds 1-4 are the CV pool for
development. Reasoning: with 721 binder-carrying clusters and 450-490
per-competitor-positive clusters at 90% identity (Task 2), 5-way grouping
leaves every fold with ~140+ binder clusters and ~80-100 per-competitor
clusters (confirmed below) — enough to reserve one fold as a clean,
never-tuned-against number for final reporting against the 5 blind targets,
without starving the remaining 4-fold CV pool used during development.

## 3. Per-fold balance

| Fold | Clones | Clusters | Binder | Non-binder | Median depth | Mean depth |
|---|---|---|---|---|---|---|
| 0 (frozen test) | 3,874 | 1,635 | 1,463 | 2,411 | 29.0 | 93.0 |
| 1 | 3,872 | 1,632 | 1,463 | 2,409 | 30.0 | 86.9 |
| 2 | 3,874 | 1,642 | 1,463 | 2,411 | 28.0 | 77.1 |
| 3 | 3,875 | 1,636 | 1,464 | 2,411 | 30.0 | 100.0 |
| 4 | 3,872 | 1,641 | 1,463 | 2,409 | 30.0 | 91.6 |

Fold size and binder/non-binder balance is close to perfect (binder count
1,463-1,464 in every fold, non-binder 2,409-2,411) — `StratifiedGroupKFold`
did exactly what it is supposed to do here, and the group-level constraint
(cluster) did not meaningfully fight the stratification target given 8,186
mostly-small clusters to distribute.

## 4. Confound check: read depth across folds

**Not a concern.** Median read depth is 28-30 reads in every fold (mean
77-100, driven by the same right-skewed distribution documented in
`reports/eda/read_depth.md`, not by any one fold). No fold concentrates the
more reliable (higher-depth) labeled clones — the read-depth confound
flagged as a risk in this session's brief does not materialize in this
split.

## 5. Per-competitor positive counts across folds: a real, disclosed imbalance

| Fold | Trastuzumab | Pertuzumab | RabMAb |
|---|---|---|---|
| 0 (frozen test) | 434 | 393 | 484 |
| 1 | 598 | 560 | 646 |
| 2 | 416 | 365 | 528 |
| 3 | 719 | 685 | 654 |
| 4 | 707 | 765 | 712 |

Unlike the binder/non-binder split, per-competitor positive counts are
**not** evenly distributed — Trastuzumab ranges 416-719 across folds (a
1.7x spread), Pertuzumab 365-765 (2.1x), RabMAb 484-712 (1.5x). This is
expected, not a bug: `StratifiedGroupKFold` was stratified on the binary
binder label only (the variable that must not be starved in any fold per
the Task 5 gate), not on competitor status, which is a separate, correlated
but distinct label with its own clustering geometry. No fold has zero for
any competitor (confirmed by `competitor_coverage_warnings` being empty),
so the Task 5 gate is unaffected, but **per-competitor CV metrics
downstream should not be treated as drawn from equal-sized folds** — fold 2
has 365-528 competitor-positive clusters' worth of signal, fold 4 has
528-765. Whoever evaluates per-competitor heads in Phase 2 should report
per-fold n alongside any metric, not just the metric.

## 6. Leave-one-bin-out feasibility (not built, confirmed available)

Fold assignment depends only on `cluster_id`, which depends only on
sequence identity (Task 1) — it carries no dependence on length, read
depth, or any other covariate, so crossing fold membership with any other
bin remains available later. As a concrete check: crossing fold with a
5-bin sequence-length split, 4 of 5 length bins are represented in every
fold; the shortest bin (99.95-109.6 aa) has only **4 labeled clones in
total** across the entire 19,367-clone labeled set (consistent with
`reports/eda/length_analysis.md`'s finding that the short-length tail is
almost entirely unlabeled `non-sig.` rows) and lands in 4 of 5 folds by
chance, missing fold 1 — an expected small-N sampling artifact of a
4-member bin split 5 ways, not a structural exclusion.

## 7. What Task 5 still needs to do

This design step reports `gate_would_pass: true` (zero group leakage, every
fold non-empty for both classes) as a preview, but **does not** write
`splits.parquet`. Task 5 re-verifies the same gate independently and only
then freezes the artifact, per this session's explicit instruction not to
write the final frozen split before that gate is checked as a distinct
step.
