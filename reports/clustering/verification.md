# Verification gate and freeze

**Phase 1.5, Task 5.** Source: `src/splitting.py::freeze()`, which
deterministically re-runs `design()` (same 90%-identity clustering, same
`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`) and
independently re-checks the gate before writing anything. This is the last
step of the session; per the explicit instruction, the frozen artifact is
only written if the gate passes.

## 1. The gate

Hard requirements, checked by `verification_gate()`:

1. **Zero group leakage** — no `cluster_id` may appear in more than one
   fold.
2. **Every fold has a nonzero binder count.**
3. **Every fold has a nonzero non-binder count.**

## 2. Result: PASSED

```
gate_passed: true
gate_issues: []
```

Independently re-verified by reading the frozen `data/processed/splits.parquet`
back from disk fresh (not the in-memory state from the run that wrote it):

- **19,367 rows**, one per labeled clone, `#ONU ID` 100% unique (matches
  the labeled-clone count from every prior session and this one).
- **Zero clusters span more than one fold** — computed independently from
  the frozen file via `groupby("cluster_id")["fold"].nunique()`, confirming
  no cluster's members are split across the fold boundary.
- **Every fold has nonzero binders and non-binders**, confirmed from the
  frozen file:

| Fold | n | Binder | Non-binder | Split |
|---|---|---|---|---|
| 0 | 3,874 | 1,463 | 2,411 | `frozen_test` |
| 1 | 3,872 | 1,463 | 2,409 | `cv_pool` |
| 2 | 3,874 | 1,463 | 2,411 | `cv_pool` |
| 3 | 3,875 | 1,464 | 2,411 | `cv_pool` |
| 4 | 3,872 | 1,463 | 2,409 | `cv_pool` |

These numbers are identical to Task 4's preview (`design()` is
deterministic given the fixed random seed and the already-cached MMseqs2
cluster assignment), confirming the frozen artifact matches exactly what
was reviewed and reported before freezing — no drift between preview and
freeze.

## 3. The frozen artifact

`data/processed/splits.parquet` — **not** committed to git (matches
`data/processed/`'s existing gitignore entry and the project's stated
intent to track it via DVC later, not git, per the `.gitignore` comment).
Schema:

| Column | Type | Meaning |
|---|---|---|
| `#ONU ID` | string | Clone identifier, joins back to `data/raw/AVIDa-hHER2.csv` |
| `cluster_id` | string | MMseqs2 90%-identity cluster representative ID (the grouping key) |
| `fold` | int64 | 0-4 |
| `split` | string | `frozen_test` (fold 0) or `cv_pool` (folds 1-4) |
| `is_binder` | bool | `binary_label == 1.0` |

Regeneration is fully reproducible from committed inputs: MMseqs2
clustering provenance is in `data/processed/clusters/provenance.json`
(mmseqs version, exact parameters, input FASTA hash), and the fold
assignment is a fixed-seed `StratifiedGroupKFold` documented in
`src/splitting.py`.

## 4. Read-only and scope confirmation

- `data/raw/` was not modified (confirmed via `git status` — no changes
  under `data/raw/`, which is itself gitignored and therefore would show
  as untracked changes if touched; none appeared).
- No sequences, clone identifiers, or raw rows are committed to git by this
  task — `reports/clustering/` contains only aggregate JSON/markdown;
  `splits.parquet` (the only artifact containing per-clone identifiers) is
  gitignored, consistent with every prior Phase 1/1.5 report in this
  project.

## 5. What this split does and does not cover

This is the frozen split for the **19,367 labeled clones only** — the
minimum scope this task required, and the scope actually needed for a
supervised binder/non-binder or per-competitor CV split. It is **not** a
general-purpose redundancy map of the full 1.84M-sequence corpus (Task 1
documented why that was intractable on this hardware this session). Any
future work that needs cluster membership for unlabeled sequences (e.g.
semi-supervised pretraining splits, or checking whether a blind target
resembles a specific labeled cluster) will need a separate clustering run
against the full corpus, on different hardware, using the same
tail-stripping and parameter choices documented in `src/clustering.py` for
consistency.
