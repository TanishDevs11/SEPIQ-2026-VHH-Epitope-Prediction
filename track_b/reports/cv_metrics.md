# Track B — cross-validated baseline metrics

> **REAL DATA** (`sepiq-2026/SEPIQ-2026-training-data-Track-B`).
> Aggregate statistics only — no sequence and no per-clone
> prediction appears here or in the JSON beside it.

> **This is not the Track B deliverable.** Track B asks for atomic
> complex structures assessed by CAPRI (`SPEC.md` §1). This is a
> sequence → binder classifier: Tier-2 supervision, reported as
> such.

Computed 2026-12-09T09:37:40+00:00 · seed `20261129` · raw data SHA-256 `1c1a2b90967b0848…`

## Setup

- Labelled rows: **19,367** (`binary_label` in {0, 1}; `noise` and `non-sig.` excluded)
- Positives: **7,316** → prevalence **0.3778**
- Clusters: 8,438, of which 6,884 are singleton groups standing in for rows with no cluster id
- CV: **5-fold StratifiedGroupKFold grouped by cluster**; fold 0 is a frozen hold-out and is excluded
- Features: **8,651** from the sequence alone — `aac` 20, `dpc` 400, `physchem` 17, `kmer` 8192, `cdr` 22
- CDR backend: **heuristic** (the anchor heuristic documented in `features/cdr.py`; `abnumber` is not installed, so CDR spans are NOT IMGT-numbered)
- Confidence intervals: **cluster bootstrap**, B = 1,000 (resampling clusters, not rows, because rows inside a 93%-identity cluster are not independent)

## Control: shuffled labels

Trained on permuted labels within the fixed fold structure, 5 permutations, model `logistic_aac`:

**AUROC 0.4993 ± 0.0061** (per permutation: 0.5064, 0.4943, 0.5021, 0.4901, 0.5036)

Chance is 0.5. This is the number that licenses every other number on the page: labels were permuted while the grouped folds were held fixed, so an above-chance result here could not be blamed on the split — it would mean information is reaching the model through the plumbing, and the metrics below would be void.

## How the split was built, and what it is worth

Groups: **`linkage`** (`linkage_component@0.93`) — 8,438 groups over 19,367 labelled rows, 6,884 of them holding a single row.

**0.00% of validation rows have a *training* neighbour at ≥93% true sequence identity** (0 of 15,490). Median nearest-neighbour identity 0.866, maximum 0.930.

That zero is structural, not lucky. The groups are the connected components of the ≥93% identity relation, so a validation row with a training neighbour above the threshold cannot exist — the two would be in the same component and therefore the same fold. G3 FAILS if this number is ever non-zero under this grouping, because that would mean the splitter and the audit disagree about identity.

The released `Cluster` column does **not** have this property. It comes from greedy centroid assignment, which is not transitive: two sequences can each sit below 93% identity to *their own* centroid while being well above 93% identical to *each other*, landing in different clusters and so in different folds. Under that grouping the same measurement read 46.2%.

The memorisation reference: a **1-nearest-neighbour lookup** — no fitting, just "copy the most similar training sequence's label" — scores **AUPRC 0.5107 / AUROC 0.6552 / MCC 0.0000** on this same split. Read every model below against that as well as against the prevalence floor: the margin over the lookup is the part that is learned rather than recalled.

Method: nearest training neighbour by exact 5-mer Jaccard, then true identity on the pair (ungapped, or edit-ratio for unequal lengths). Exact -- not the MinHash proxy G3 also reports.

## Pooled out-of-fold metrics

AUPRC's random floor is the prevalence, **0.3778**; the lift column is AUPRC ÷ that floor. F1 is quoted with the threshold that produced it, chosen on the pooled out-of-fold vector.

| Model | AUPRC | lift | AUROC | MCC | F1 @ thr | Balanced acc. |
|---|---:|---:|---:|---:|---:|---:|
| `majority` | 0.3777 | ×1.00 | 0.4999 | 0.0000 | 0.5483 @ 0.378 | 0.5000 |
| `length_only` | 0.3869 | ×1.02 | 0.5166 | 0.0794 | 0.5519 @ 0.498 | 0.5218 |
| `logistic_aac` | 0.5651 | ×1.50 | 0.7097 | 0.2958 | 0.6052 @ 0.393 | 0.6506 |
| `lightgbm` | 0.8000 | ×2.12 | 0.8330 | 0.4800 | 0.6932 @ 0.015 | 0.7472 |
| _`1-NN lookup`_ | _0.5107_ | _×1.35_ | _0.6552_ | _0.0000_ | _0.5483 @ 0.000_ | _0.5000_ |

The italic row is not a model: it is the memorisation reference from the section above, included in the table so it cannot be overlooked.

## Mean ± std across folds, with bootstrap 95% CIs

The std is the point of this table: a model whose AUPRC swings widely between folds has not been shown to work, whatever its pooled value.

| Model | AUPRC (fold mean ± std) | AUPRC 95% CI | AUROC (fold mean ± std) | AUROC 95% CI | MCC 95% CI |
|---|---|---|---|---|---|
| `majority` | 0.3777 ± 0.0001 | [0.3063, 0.4630] | 0.5000 ± 0.0000 | [0.4236, 0.5724] | [0.0000, 0.1236] |
| `length_only` | 0.3961 ± 0.0331 | [0.2846, 0.5148] | 0.5234 ± 0.0376 | [0.4382, 0.5923] | [0.0325, 0.1975] |
| `logistic_aac` | 0.5634 ± 0.0484 | [0.4581, 0.6549] | 0.7129 ± 0.0383 | [0.6578, 0.7567] | [0.1966, 0.4012] |
| `lightgbm` | 0.8001 ± 0.0330 | [0.7183, 0.8661] | 0.8355 ± 0.0170 | [0.7901, 0.8776] | [0.4191, 0.6142] |

## What each model is

- **`majority`** — floor: predicts the training prevalence, cannot rank. 0 features, 4 scored folds, 0.1s.
- **`length_only`** — sequence length alone -- the weakest non-trivial baseline. 1 features, 4 scored folds, 0.1s.
- **`logistic_aac`** — logistic regression on the 20 amino-acid frequencies. 20 features, 4 scored folds, 0.1s.
- **`lightgbm`** — class-weighted GBDT on the full sequence-derived matrix. 8,651 features, 4 scored folds, 27.0s.

## How to read these numbers

- `majority` cannot rank, so its AUROC is 0.5 by construction and its AUPRC is the prevalence. It is the floor, not a competitor.
- A model that does not clear `length_only` has learned nothing structural: sequence length alone is often surprisingly predictive.
- The primary internal metric is AUPRC (`gates.g5_performance.default_primary_metric`). It is an **internal model-selection metric**, not an official one: the official Track B metric is DockQ, which has no counterpart for a per-sequence classifier (`SPEC.md` §2).
- No number here was tuned on the hold-out fold, which has not been scored.
