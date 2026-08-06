# Task 1: effective per-competitor sample size, per fold

**Source:** `src/labels.py::effective_sample_size_per_fold()`, joining the
frozen `data/processed/splits.parquet` (cluster_id, fold — read-only, never
regenerated) against the per-competitor usable-positive flags from
`src/redundancy.py::load_labeled_clone_table()`. Full numeric output:
`reports/phase2/effective_sample_size.json`. This extends
`reports/clustering/redundancy.md` (which reported the same shrinkage
aggregated across all folds, at three identity thresholds) to a **per-fold**
breakdown at the one threshold that was actually frozen (90%).

A grouped CV fold cannot separate two clones sharing a cluster, so the raw
per-competitor clone count (2,874 / 2,768 / 3,024, `docs/g3_verdict.md`) is
not the number that determines how much independent signal a fold-level
model or metric actually sees — the number of **independent clusters**
carrying a usable positive is.

## Per-fold table

| Fold | Split | Trastuzumab: clones → clusters | Pertuzumab: clones → clusters | RabMAb: clones → clusters |
|---|---|---|---|---|
| 0 | `frozen_test` | 434 → **94** | 393 → **87** | 484 → **98** |
| 1 | `cv_pool` | 598 → **100** | 560 → **98** | 646 → **102** |
| 2 | `cv_pool` | 416 → **98** | 365 → **98** | 528 → **98** |
| 3 | `cv_pool` | 719 → **94** | 685 → **86** | 654 → **98** |
| 4 | `cv_pool` | 707 → **95** | 765 → **88** | 712 → **92** |
| **Overall** | — | 2,874 → **481** (16.7%) | 2,768 → **457** (16.5%) | 3,024 → **488** (16.1%) |

(Shrinkage ratio = clusters ÷ clones; overall figures reproduce
`reports/clustering/redundancy.md` exactly, confirming the join is correct.)

## Reading the per-fold numbers

Every fold, for every competitor, lands in a narrow **86–102 independent
clusters** band — no fold for any competitor drops to a degenerate size, and
no competitor is dramatically better- or worse-off than the other two at the
per-fold level. This narrows the picture from the aggregate table above: the
481/457/488 overall cluster counts already showed the three competitors
within ~7% of each other, and this per-fold breakdown confirms that parity
holds fold-by-fold too, not just in aggregate (min–max spread per competitor:
Trastuzumab 94–100, Pertuzumab 86–98, RabMAb 92–102 — all three span a
similar ~10–15% range across folds).

**Consequence for a fold-held-out evaluation (e.g. training on folds 1–4,
testing on fold 0):** the frozen test fold carries 94 (Trastuzumab), 87
(Pertuzumab), and 98 (RabMAb) independent positive clusters. Any per-competitor
metric computed on the frozen test set should be read with that n, not with
the 434/393/484 raw clone counts in that fold — confidence intervals sized
off the raw counts would be badly overconfident.

## Which competitor(s) support a supervision target, and how much label engineering is justified

**All three competitors support a supervision target at comparable strength;
none is disqualified, and none stands out as clearly better-powered.** This
is the direct, per-fold-verified continuation of the finding already logged
in `reports/clustering/redundancy.md`: raw clone counts differ by only
9% peak-to-peak (2,768–3,024) and independent-cluster counts by only 7%
(457–488 overall), and this session's per-fold numbers show that near-parity
survives being sliced into 5 folds rather than being an artifact of
aggregation.

**Practical gate this sets for Task 3:** with an effective per-fold n in the
86–102 range (and the frozen test fold specifically at 87–98), none of the
three competitors has enough independent signal to support competitor-specific
architectural complexity (e.g. one competitor getting a richer feature set or
a deeper model than the others) — the roadmap's own SIMPLIFIED-branch
guidance (heavy regularization, shared representation) applies equally to
all three, not preferentially to whichever raw clone count happens to be
largest. A single shared modeling recipe evaluated per-competitor, rather
than three bespoke pipelines, is the correct scope. This is a sample-size
argument, not a quality one — see `supervision_labels.md` (Task 3) for
whether the *labels themselves* differ in reliability across competitors
once baseline-differencing and depth are accounted for.
