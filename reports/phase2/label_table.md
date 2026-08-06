# Task 4: the label table

**Source:** `src/labels.py::build_label_table()` / `main_task4()`. Full
provenance: `reports/phase2/labels_provenance.json`. Output:
`data/processed/labels.parquet` — **not committed to git**, consistent
with `splits.parquet`'s existing convention (`data/processed/` is
gitignored, `*.parquet` is globally gitignored per the project's stated
intent to track these via DVC later, not git). Regenerate with
`python -m src.labels` (runs Tasks 1–4 in sequence) or
`python -c "from src.labels import main_task4; main_task4()"` directly.

## Schema

19,367 rows — one per labeled clone, exactly matching `splits.parquet`.

| Column | Type | Meaning |
|---|---|---|
| `#ONU ID` | string | Clone identifier, joins back to `data/raw/AVIDa-hHER2.csv` and `splits.parquet` |
| `cluster_id` | string | MMseqs2 90%-identity cluster representative ID (from the frozen split) |
| `fold` | int64 | 0–4 (from the frozen split) |
| `split` | string | `frozen_test` (fold 0) or `cv_pool` (folds 1–4) |
| `is_binder` | bool | `binary_label == 1.0` |
| `total` | int64 | NGS read depth |
| `depth_ok` | bool | `total >= 10` (Task 3's depth filter) |
| `diff_<competitor>` | float64 | Baseline-differenced continuous signal (Task 2), for `<competitor>` in `{Trastuzumab, Pertuzumab, RabMAb}` — `NaN` if no sub-condition had both arm and baseline data |
| `missing_<competitor>` | bool | `True` iff `diff_<competitor>` is `NaN` |
| `label_<competitor>` | float64 | **Primary label** — `diff_<competitor>` where `is_binder & ~missing_<competitor> & depth_ok`, else `NaN` (Task 3's ranked recommendation: CONTINUOUS, gated to the usable population) |
| `binary_<competitor>` | float64 (1.0/0.0/NaN) | Downstream-derived binary call at the `|diff| >= 1.3` cutoff, same gating as `label_<competitor>` — carried for reporting only, **never the primary training target** (Task 3 S4) |

## Provenance header

`reports/phase2/labels_provenance.json` records: the exact differencing
formula, the sign convention (restated in full, not just referenced), the
baseline column, the cutoff magnitude and its documented-heuristic status,
the depth-filter threshold, the primary-formulation statement, the input
raw-CSV SHA-256 (reused from `data/reference/raw_manifest.yaml`, not
re-hashed), the frozen split's row count, and the output row count —
enough for a future session to reconstruct exactly what this table is and
why, without re-reading the full Phase 2 report.

## Assertions (checked at build time, `build_label_table()`)

1. **No aggregate zero leaked in as a real value.** `background_IE_score`
   and `target_IE_score` — the two columns with the documented `0.0`-as-
   missing sentinel (Task 2) — never appear in the output schema at all;
   asserted directly.
2. **Every label traces to a non-missing measurement.** For every
   competitor, wherever `label_<competitor>` is non-null,
   `missing_<competitor>` is asserted `False`.
3. **Primary labels are binder-only.** Wherever `label_<competitor>` is
   non-null, `is_binder` is asserted `True` — a non-binder cannot
   meaningfully "compete" for an epitope it doesn't occupy.
4. **Row IDs align exactly with the frozen split.** `set(labels["#ONU ID"])
   == set(splits["#ONU ID"])` and equal row counts, asserted after the
   join, not merely assumed from the join type.

All four passed on this build (verified by running `main_task4()` to
completion without an `AssertionError` — the function raises immediately
rather than writing a bad table if any assertion fails).

## Sanity-check against the Task 3 formulation-comparison numbers

`label_<competitor>` non-null counts reproduce
`reports/phase2/formulation_comparison.json`'s
`continuous_or_hurdle_usable_after_depth_filter` figures exactly (Trastuzumab
1,698; Pertuzumab 1,641; RabMAb 1,810), and `binary_<competitor>` non-null
counts reproduce `binary_usable_after_depth_filter` exactly (767 / 808 /
589) — confirming the label table is a faithful, non-drifted materialization
of the Task 3 decision, not a re-derivation with its own silent
discrepancies.
