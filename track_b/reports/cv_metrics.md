# Track B — cross-validated baseline metrics

> **REAL DATA** (`sepiq-2026/SEPIQ-2026-training-data-Track-B`).
> Aggregate statistics only — no sequence and no per-clone
> prediction appears here or in the JSON beside it.

> **This is not the Track B deliverable.** Track B asks for atomic
> complex structures assessed by CAPRI (`SPEC.md` §1). This is a
> sequence → binder classifier: Tier-2 supervision, reported as
> such.

Computed 2026-12-09T07:21:58+00:00 · seed `20261129` · raw data SHA-256 `1c1a2b90967b0848…`

## Setup

- Labelled rows: **19,367** (`binary_label` in {0, 1}; `noise` and `non-sig.` excluded)
- Positives: **7,316** → prevalence **0.3778**
- Clusters: 12,521, of which 0 are singleton groups standing in for rows with no cluster id
- CV: **5-fold StratifiedGroupKFold grouped by cluster**; fold 0 is a frozen hold-out and is excluded
- Features: **8,651** from the sequence alone — `aac` 20, `dpc` 400, `physchem` 17, `kmer` 8192, `cdr` 22
- CDR backend: **heuristic** (the anchor heuristic documented in `features/cdr.py`; `abnumber` is not installed, so CDR spans are NOT IMGT-numbered)
- Confidence intervals: **cluster bootstrap**, B = 1,000 (resampling clusters, not rows, because rows inside a 93%-identity cluster are not independent)

## Control: shuffled labels

Trained on permuted labels within the fixed fold structure, 5 permutations, model `logistic_aac`:

**AUROC 0.4987 ± 0.0063** (per permutation: 0.4981, 0.4894, 0.5006, 0.4966, 0.5089)

Chance is 0.5. This is the number that licenses every other number on the page: labels were permuted while the grouped folds were held fixed, so an above-chance result here could not be blamed on the split — it would mean information is reaching the model through the plumbing, and the metrics below would be void.

## The caveat that governs every number below

**46.2% of validation rows have a *training* neighbour at ≥93% true sequence identity** (7,152 of 15,494). Median nearest-neighbour identity is 0.920; the maximum is 0.996.

The folds are genuinely clean in the sense G3 asserts: zero clusters and zero sequences span folds. That is not enough. USEARCH assigns sequences greedily to centroids, so two sequences can each sit below 93% identity to *their own* centroid while being well above 93% identical to *each other* — landing in different clusters, and therefore in different folds.

What that is worth: a **1-nearest-neighbour lookup** — no fitting, just "copy the most similar training sequence's label" — scores **AUPRC 0.9204 / AUROC 0.9378 / MCC 0.8511**. Read every model below against that, not against the prevalence floor. A model is only demonstrating learned sequence determinants to the extent it beats the lookup.

Method: nearest training neighbour by exact 5-mer Jaccard, then true identity on the pair (ungapped, or edit-ratio for unequal lengths). Exact -- not the MinHash proxy G3 also reports.

**The fix is not to relax this measurement.** It is to re-cluster for the split — single-linkage at ≥93%, or a lower identity threshold — so that near-duplicates share a fold. Until then these numbers are an upper bound on generalisation to novel VHH families, not an estimate of it.

## Pooled out-of-fold metrics

AUPRC's random floor is the prevalence, **0.3778**; the lift column is AUPRC ÷ that floor. F1 is quoted with the threshold that produced it, chosen on the pooled out-of-fold vector.

| Model | AUPRC | lift | AUROC | MCC | F1 @ thr | Balanced acc. |
|---|---:|---:|---:|---:|---:|---:|
| `majority` | 0.3777 | ×1.00 | 0.4999 | 0.0000 | 0.5484 @ 0.378 | 0.5000 |
| `length_only` | 0.3815 | ×1.01 | 0.5276 | 0.0892 | 0.5542 @ 0.453 | 0.5234 |
| `logistic_aac` | 0.6366 | ×1.69 | 0.7554 | 0.3356 | 0.6277 @ 0.391 | 0.6681 |
| `lightgbm` | 0.9661 | ×2.56 | 0.9680 | 0.8753 | 0.9195 @ 0.220 | 0.9304 |
| _`1-NN lookup`_ | _0.9204_ | _×2.44_ | _0.9378_ | _0.8511_ | _0.9044 @ 0.465_ | _0.9189_ |

The italic row is not a model: it is the memorisation reference from the section above, included in the table so it cannot be overlooked.

## Mean ± std across folds, with bootstrap 95% CIs

The std is the point of this table: a model whose AUPRC swings widely between folds has not been shown to work, whatever its pooled value.

| Model | AUPRC (fold mean ± std) | AUPRC 95% CI | AUROC (fold mean ± std) | AUROC 95% CI | MCC 95% CI |
|---|---|---|---|---|---|
| `majority` | 0.3778 ± 0.0001 | [0.3448, 0.4103] | 0.5000 ± 0.0000 | [0.4704, 0.5293] | [0.0000, 0.0000] |
| `length_only` | 0.3920 ± 0.0240 | [0.3522, 0.4118] | 0.5367 ± 0.0346 | [0.4991, 0.5588] | [0.0628, 0.1471] |
| `logistic_aac` | 0.6382 ± 0.0313 | [0.5896, 0.6787] | 0.7554 ± 0.0284 | [0.7296, 0.7785] | [0.2974, 0.4083] |
| `lightgbm` | 0.9659 ± 0.0041 | [0.9570, 0.9730] | 0.9678 ± 0.0037 | [0.9610, 0.9739] | [0.8570, 0.8928] |

## What each model is

- **`majority`** — floor: predicts the training prevalence, cannot rank. 0 features, 4 scored folds, 0.1s.
- **`length_only`** — sequence length alone -- the weakest non-trivial baseline. 1 features, 4 scored folds, 0.1s.
- **`logistic_aac`** — logistic regression on the 20 amino-acid frequencies. 20 features, 4 scored folds, 0.1s.
- **`lightgbm`** — class-weighted GBDT on the full sequence-derived matrix. 8,651 features, 4 scored folds, 36.6s.

## How to read these numbers

- `majority` cannot rank, so its AUROC is 0.5 by construction and its AUPRC is the prevalence. It is the floor, not a competitor.
- A model that does not clear `length_only` has learned nothing structural: sequence length alone is often surprisingly predictive.
- The primary internal metric is AUPRC (`gates.g5_performance.default_primary_metric`). It is an **internal model-selection metric**, not an official one: the official Track B metric is DockQ, which has no counterpart for a per-sequence classifier (`SPEC.md` §2).
- No number here was tuned on the hold-out fold, which has not been scored.
