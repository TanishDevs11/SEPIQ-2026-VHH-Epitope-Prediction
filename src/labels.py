"""Phase 2: competition-assay label construction.

Task 1: effective per-competitor sample size per fold (this module's first
piece - see `effective_sample_size_per_fold()` / `main_task1()`). Later
tasks (baseline differencing, threshold decision, label-table build) are
added to this module as the phase progresses; each task's entry point is
kept separate and documented inline rather than folded into one opaque
`main()`, per the project's existing per-task convention
(`src/splitting.py`, `src/redundancy.py`).

Read-only against data/raw/ and data/processed/splits.parquet (FROZEN,
never regenerated here - only read and joined against).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.clustering import ID_COLUMN, RAW_DATA_PATH
from src.redundancy import COMPETITOR_COLS, load_labeled_clone_table
from src.splitting import SPLITS_PATH

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports" / "phase2"
FIG_DIR = REPORTS_DIR / "figures"
LABELS_PATH = PROCESSED_DIR / "labels.parquet"

# The one Her2 baseline column measured in the same experimental phase
# ("1st") as every antibody-competition column - see docs/assay_dictionary.md
# S1/S2a. It is the ONLY phase-1st Her2 baseline (Her2_C1/C2 are phase 2nd),
# so it is used as the matched baseline for all 10 competition columns,
# regardless of which temperature the competition arm was measured at. This
# is itself a disclosed limitation for the 4C arms (Task 2 documents it):
# there is no phase-1st, 4C-specific Her2 baseline in this dataset at all.
HER2_BASELINE_COL = "Marin-Her2_37C-1st-B"
DEPTH_COLUMN = "total"


# ---------------------------------------------------------------------------
# Task 1: effective per-competitor sample size, per fold
# ---------------------------------------------------------------------------
def load_frozen_splits() -> pd.DataFrame:
    """Read the frozen split (never regenerated - read-only join key)."""
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"{SPLITS_PATH} not found. Phase 2 requires the Phase 1.5 frozen "
            "split; it is not regenerated here."
        )
    return pd.read_parquet(SPLITS_PATH)


def effective_sample_size_per_fold() -> dict[str, Any]:
    """Per competitor, per fold: independent clusters w/ a usable positive,
    and the raw positive clone count, using the frozen split's cluster/fold
    assignment. Extends reports/clustering/redundancy.md (which reported this
    aggregated across all folds, at 90/70/50% identity) to a per-fold
    breakdown at the one identity threshold that was actually frozen (90%).
    """
    splits = load_frozen_splits()
    clones = load_labeled_clone_table()

    # splits.parquet already carries is_binder; clones carries it too via
    # load_labeled_clone_table(). Merge on ID only, drop the duplicate.
    merged = splits.merge(
        clones.drop(columns=["is_binder"]) if "is_binder" in clones.columns else clones,
        on=ID_COLUMN,
        how="inner",
    )
    if len(merged) != len(splits):
        raise ValueError(
            f"Join dropped rows: splits has {len(splits)}, merged has {len(merged)}. "
            "Frozen split and labeled-clone table should align 1:1."
        )

    report: dict[str, Any] = {"per_fold": {}, "overall": {}}

    for fold_idx, group in merged.groupby("fold"):
        entry: dict[str, Any] = {"n_clones": int(len(group)), "n_clusters": int(group["cluster_id"].nunique())}
        for competitor in COMPETITOR_COLS:
            col = f"positive_{competitor}"
            positive = group[group[col]]
            entry[competitor] = {
                "raw_positive_clones": int(len(positive)),
                "independent_positive_clusters": int(positive["cluster_id"].nunique()),
                "shrinkage_ratio": (
                    round(positive["cluster_id"].nunique() / len(positive), 4)
                    if len(positive)
                    else None
                ),
            }
        report["per_fold"][f"fold_{fold_idx}"] = entry

    for competitor in COMPETITOR_COLS:
        col = f"positive_{competitor}"
        positive = merged[merged[col]]
        report["overall"][competitor] = {
            "raw_positive_clones": int(len(positive)),
            "independent_positive_clusters": int(positive["cluster_id"].nunique()),
            "shrinkage_ratio": (
                round(positive["cluster_id"].nunique() / len(positive), 4)
                if len(positive)
                else None
            ),
            "min_per_fold_clusters": min(
                report["per_fold"][f"fold_{i}"][competitor]["independent_positive_clusters"]
                for i in sorted(merged["fold"].unique())
            ),
            "max_per_fold_clusters": max(
                report["per_fold"][f"fold_{i}"][competitor]["independent_positive_clusters"]
                for i in sorted(merged["fold"].unique())
            ),
        }

    return report


def write_effective_sample_size_report() -> Path:
    report = effective_sample_size_per_fold()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "effective_sample_size.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")
    return out_path


def main_task1() -> None:
    write_effective_sample_size_report()


# ---------------------------------------------------------------------------
# Task 2: baseline differencing
# ---------------------------------------------------------------------------
ALL_COMPETITION_SUBCOLS = [c for cols in COMPETITOR_COLS.values() for c in cols]

# Hard invariant: this module's differencing formula reads only raw
# per-sublibrary IE-score columns and the single matched baseline column,
# never the two aggregate columns (background_IE_score / target_IE_score).
# Those aggregates carry a documented 0.0-as-missing sentinel (52.3% /
# 28.7% of their rows respectively, reports/eda/ie_scores.md) that a naive
# differencing formula could silently inject as a fake real value - this
# formula sidesteps that pitfall structurally, by construction, rather than
# by remembering to mask it. Asserted, not just claimed.
assert "target_IE_score" not in [HER2_BASELINE_COL, *ALL_COMPETITION_SUBCOLS]
assert "background_IE_score" not in [HER2_BASELINE_COL, *ALL_COMPETITION_SUBCOLS]


def load_competition_frame() -> pd.DataFrame:
    """All 19,367 labeled clones (binder + non-binder) with read depth, the
    matched Her2 baseline, and all 10 competition sub-columns. Restricted to
    labeled clones so this frame's row set matches splits.parquet exactly.
    """
    usecols = [ID_COLUMN, "binary_label", DEPTH_COLUMN, HER2_BASELINE_COL] + ALL_COMPETITION_SUBCOLS
    df = pd.read_csv(RAW_DATA_PATH, usecols=usecols)
    df = df[df["binary_label"].notna()].copy()
    df["is_binder"] = df["binary_label"] == 1.0
    return df


def compute_baseline_differenced(df: pd.DataFrame) -> pd.DataFrame:
    """For each of the 10 raw competition columns, diff = arm - matched baseline.

    Sign convention, restated explicitly (docs/assay_dictionary.md S2a):
    global rule STATED - lower IE-score = more binding-likely. A VHH whose
    epitope is occluded by a pre-bound competitor cannot enrich in that
    blocked arm, so its abundance stays flat or drops relative to the
    unblocked baseline (INFERRED chain from the global rule + the README's
    qualitative "signal may be reduced" statement). Formula, per raw
    competition column c:

        diff_c = IE(c) - IE(HER2_BASELINE_COL)

    diff_c > 0  => arm scored higher than the baseline => LESS enrichment
                   under the block => the competition signal (plausibly
                   COMPETES / blocked).
    diff_c <= 0 => arm as strong or stronger than baseline => unaffected by
                   the block => plausibly DOES NOT compete.

    HER2_BASELINE_COL is `Marin-Her2_37C-1st-B` - the only Her2 baseline
    column measured in the same experimental phase ("1st") as every
    competition column, per docs/assay_dictionary.md S1/S2a. It is used for
    ALL 10 competition columns, including the four 4C sub-conditions, for
    which no phase-1st, 4C-specific Her2 baseline exists in this dataset at
    all - a genuine, disclosed data gap (see the Task 2 report), not a
    convenience shortcut: the same-phase principle established in Phase 0D
    outranks a same-temperature-but-wrong-phase alternative, since phase
    (not temperature) was found to be the dominant batch-confound axis.

    Missing (NaN) iff EITHER the arm or the baseline column is null for that
    row - ordinary pandas subtraction already propagates NaN correctly, so
    no explicit fillna/sentinel logic is needed here.
    """
    out = df.copy()
    for col in ALL_COMPETITION_SUBCOLS:
        out[f"diff__{col}"] = out[col] - out[HER2_BASELINE_COL]
    return out


def aggregate_competitor_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse each competitor's replicate sub-column diffs to one score.

    diff_<competitor> = mean of available (non-null) replicate diffs for
    that competitor's sub-columns (skipna). This is a Phase 2 aggregation
    rule distinct from the dataset's own min-if-any-negative-else-max
    aggregation (docs/assay_dictionary.md S2), which was designed to
    aggregate single-condition enrichment scores, not differences - a mean
    is the more defensible choice here since replicate sub-columns measure
    the same underlying competition status with cycle/temperature noise,
    not different biological conditions to disjunctively combine.

    missing_<competitor> = True iff every one of that competitor's replicate
    diffs is NaN (no sub-condition had both the arm and the baseline
    present for that clone).
    """
    out = df.copy()
    for competitor, cols in COMPETITOR_COLS.items():
        diff_cols = [f"diff__{c}" for c in cols]
        out[f"diff_{competitor}"] = out[diff_cols].mean(axis=1, skipna=True)
        out[f"missing_{competitor}"] = out[diff_cols].isna().all(axis=1)
    return out


def build_differenced_frame() -> pd.DataFrame:
    """Task 2 end-to-end: load, difference, aggregate per competitor."""
    df = load_competition_frame()
    df = compute_baseline_differenced(df)
    df = aggregate_competitor_diff(df)
    return df


def baseline_differencing_summary() -> dict[str, Any]:
    """Quantify how far baseline-differencing shrinks the usable-label set
    beyond the raw "has competition data" count (G3's 2,874/2,768/3,024),
    since the matched baseline column (`Marin-Her2_37C-1st-B`) is itself the
    scarcest phase-1st column in the whole dataset (77,954 non-null over the
    full 1.84M-row corpus - the lowest of all 13 phase-1st columns,
    docs/assay_dictionary.md S3) - a clone needs BOTH the competition arm
    AND this scarce baseline to register for a differenced score to exist.
    """
    df = build_differenced_frame()
    n_labeled = len(df)
    n_binders = int(df["is_binder"].sum())
    baseline_present = df[HER2_BASELINE_COL].notna()

    result: dict[str, Any] = {
        "n_labeled_clones": n_labeled,
        "n_binders": n_binders,
        "baseline_col": HER2_BASELINE_COL,
        "baseline_present_among_labeled": int(baseline_present.sum()),
        "baseline_present_pct_of_labeled": round(100.0 * baseline_present.mean(), 2),
        "baseline_present_among_binders": int((baseline_present & df["is_binder"]).sum()),
        "baseline_present_pct_of_binders": round(
            100.0 * (baseline_present & df["is_binder"]).sum() / n_binders, 2
        ),
        "per_competitor": {},
    }

    for competitor, cols in COMPETITOR_COLS.items():
        has_arm_data = df[cols].notna().any(axis=1)
        has_arm_data_binder = has_arm_data & df["is_binder"]
        non_missing_diff = ~df[f"missing_{competitor}"]
        non_missing_diff_binder = non_missing_diff & df["is_binder"]

        result["per_competitor"][competitor] = {
            "raw_usable_binders_has_arm_data": int(has_arm_data_binder.sum()),
            "survives_baseline_differencing_binders": int(non_missing_diff_binder.sum()),
            "attrition_from_differencing_pct": round(
                100.0
                * (1 - non_missing_diff_binder.sum() / has_arm_data_binder.sum())
                if has_arm_data_binder.sum()
                else 0.0,
                2,
            ),
            "raw_usable_all_labeled_has_arm_data": int(has_arm_data.sum()),
            "survives_baseline_differencing_all_labeled": int(non_missing_diff.sum()),
        }

    return result


def write_baseline_differencing_summary() -> Path:
    summary = baseline_differencing_summary()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "baseline_differencing.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")
    return out_path


def main_task2() -> None:
    write_baseline_differencing_summary()


# ---------------------------------------------------------------------------
# Task 3: the threshold decision
# ---------------------------------------------------------------------------
# Magnitude reused from the dataset's own established label-assignment
# significance thresholds (data/raw/README.md: positive threshold 1.3,
# negative threshold -1.3, adjusted negative threshold -3, used to call
# Yes/Not/noise/non-sig. from background/target IE-score). No
# distribution-derived cutoff exists for the differenced score - both
# g3_verdict.md (full-range view) and reports/eda/ie_scores.md (fine-
# resolution view) already established that the raw and aggregate IE-score
# distributions have no natural valley to threshold at (unimodal at coarse
# resolution, near-discrete 2-level-dominant at fine resolution - neither
# shape offers a data-driven cut point). Reusing the dataset's own
# calibrated scale is a documented, non-arbitrary choice, not a rigorously
# re-derived null-hypothesis threshold for THIS specific
# difference-of-two-p-values quantity - that caveat is stated plainly in
# the Task 3 report, not glossed over.
PRINCIPLED_CUTOFF = 1.3

# Rule-of-thumb minimum total NGS reads for chi-square expected-cell-count
# validity (classical guidance: expected count >=5 per cell, >=2 cells in a
# before/after panning comparison) - not a data-driven optimum, a
# textbook-motivated floor, documented as such in the Task 3 report.
DEPTH_FILTER_THRESHOLD = 10

REPRESENTATIVE_DIFF_COLUMN = "Marin-Her2_Trastuzumab_C3_37C-1st-B"


def top_value_concentration(series: pd.Series, k: int = 4) -> dict[str, Any]:
    """Top-K exact-value mass concentration: the binning-independent
    discreteness diagnostic already established in reports/eda/ie_scores.md,
    recomputed here on the labeled/differenced subset."""
    non_null = series.dropna()
    n = len(non_null)
    if n == 0:
        return {"n": 0, "n_unique": 0, "top_k_values": [], "top_k_cum_pct": []}
    vc = non_null.value_counts().head(k)
    cum = 0
    cum_pct = []
    for v in vc.to_numpy():
        cum += v
        cum_pct.append(round(100.0 * cum / n, 2))
    return {
        "n": int(n),
        "n_unique": int(non_null.nunique()),
        "top_k_values": [round(float(x), 4) for x in vc.index.tolist()],
        "top_k_counts": [int(x) for x in vc.to_numpy()],
        "top_k_cum_pct": cum_pct,
    }


def discreteness_report() -> dict[str, Any]:
    """Show the discrete value structure at three stages: raw columns, the
    per-sub-column differences, and the per-competitor aggregated diff -
    plus how that structure degrades further at low sequencing depth."""
    df = build_differenced_frame()
    result: dict[str, Any] = {
        "raw_columns": {},
        "per_subcolumn_diffs": {},
        "aggregated_competitor_diffs": {},
    }

    result["raw_columns"][HER2_BASELINE_COL] = top_value_concentration(df[HER2_BASELINE_COL])
    for competitor, cols in COMPETITOR_COLS.items():
        for col in cols:
            result["raw_columns"][col] = top_value_concentration(df[col])
            result["per_subcolumn_diffs"][col] = top_value_concentration(df[f"diff__{col}"])
        result["aggregated_competitor_diffs"][competitor] = top_value_concentration(
            df[f"diff_{competitor}"]
        )

    rep_diff = f"diff__{REPRESENTATIVE_DIFF_COLUMN}"
    sub = df[[rep_diff, DEPTH_COLUMN]].dropna(subset=[rep_diff]).copy()
    bins = [0, 10, 30, 100, 300, np.inf]
    bin_labels = ["1-9", "10-29", "30-99", "100-299", "300+"]
    sub["depth_bin"] = pd.cut(sub[DEPTH_COLUMN], bins=bins, labels=bin_labels, right=False)
    depth_stratified = {}
    for label, group in sub.groupby("depth_bin", observed=True):
        depth_stratified[str(label)] = top_value_concentration(group[rep_diff])
    result["depth_stratified_discreteness"] = {
        "representative_column": REPRESENTATIVE_DIFF_COLUMN,
        "by_depth_bucket": depth_stratified,
    }
    return result


def formulation_comparison() -> dict[str, Any]:
    """Compare BINARY / CONTINUOUS / HURDLE usable-label counts per
    competitor, before and after the minimum-depth filter."""
    df = build_differenced_frame()
    binders = df[df["is_binder"]]
    n_binders = len(binders)

    result: dict[str, Any] = {
        "cutoff": PRINCIPLED_CUTOFF,
        "depth_filter_threshold": DEPTH_FILTER_THRESHOLD,
        "n_binders_total": n_binders,
        "per_competitor": {},
    }

    for competitor in COMPETITOR_COLS:
        diff_col = f"diff_{competitor}"
        missing_col = f"missing_{competitor}"
        sub = binders[~binders[missing_col]]
        n_continuous = len(sub)

        competes = sub[diff_col] >= PRINCIPLED_CUTOFF
        not_compete = sub[diff_col] <= -PRINCIPLED_CUTOFF
        n_binary_usable = int((competes | not_compete).sum())
        n_binary_positive = int(competes.sum())
        n_binary_negative = int(not_compete.sum())

        depth_ok = sub[DEPTH_COLUMN] >= DEPTH_FILTER_THRESHOLD
        n_continuous_depth = int(depth_ok.sum())
        n_binary_usable_depth = int((depth_ok & (competes | not_compete)).sum())

        result["per_competitor"][competitor] = {
            "n_missing_diff_of_binders": int(binders[missing_col].sum()),
            "pct_missing_diff_of_binders": round(100.0 * binders[missing_col].mean(), 2),
            "continuous_or_hurdle_usable": n_continuous,
            "continuous_or_hurdle_usable_after_depth_filter": n_continuous_depth,
            "pct_lost_to_depth_filter_continuous": round(
                100.0 * (1 - n_continuous_depth / n_continuous) if n_continuous else 0.0, 2
            ),
            "binary_usable_labeled": n_binary_usable,
            "binary_positive_competes": n_binary_positive,
            "binary_negative_not_compete": n_binary_negative,
            "binary_ambiguous_excluded": n_continuous - n_binary_usable,
            "pct_ambiguous_of_continuous": round(
                100.0 * (n_continuous - n_binary_usable) / n_continuous if n_continuous else 0.0, 2
            ),
            "binary_usable_after_depth_filter": n_binary_usable_depth,
            "pct_lost_to_depth_filter_binary": round(
                100.0 * (1 - n_binary_usable_depth / n_binary_usable) if n_binary_usable else 0.0,
                2,
            ),
            "median_depth_continuous_population": (
                float(sub[DEPTH_COLUMN].median()) if n_continuous else None
            ),
        }

    return result


def write_task3_reports() -> tuple[Path, Path]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    discreteness = discreteness_report()
    formulations = formulation_comparison()

    disc_path = REPORTS_DIR / "discreteness.json"
    disc_path.write_text(json.dumps(discreteness, indent=2))
    print(f"Wrote {disc_path}")

    form_path = REPORTS_DIR / "formulation_comparison.json"
    form_path.write_text(json.dumps(formulations, indent=2))
    print(json.dumps(formulations, indent=2))
    print(f"Wrote {form_path}")
    return disc_path, form_path


def main_task3() -> None:
    write_task3_reports()


# ---------------------------------------------------------------------------
# Task 4: the label table
# ---------------------------------------------------------------------------
RAW_MANIFEST_PATH = REPO_ROOT / "data" / "reference" / "raw_manifest.yaml"
PROVENANCE_PATH = REPORTS_DIR / "labels_provenance.json"


def _raw_csv_sha256_from_manifest() -> str:
    """Reuse the already-recorded raw-CSV hash rather than re-hashing a
    499 MB file on every build - the manifest is the read-only source of
    truth for data/raw/'s integrity (data/reference/raw_manifest.yaml)."""
    text = RAW_MANIFEST_PATH.read_text()
    # Simple, dependency-free YAML-subset parse: find the block for the CSV path.
    idx = text.find("path: data/raw/AVIDa-hHER2.csv")
    block = text[idx : idx + 400]
    for line in block.splitlines():
        line = line.strip()
        if line.startswith("sha256:"):
            return line.split("sha256:", 1)[1].strip()
    raise ValueError("Could not find AVIDa-hHER2.csv sha256 in raw_manifest.yaml")


def build_label_table() -> pd.DataFrame:
    """Task 4: one row per labeled clone (aligned exactly to splits.parquet),
    with cluster/fold metadata and, per competitor, the baseline-differenced
    continuous signal, its missingness mask, and the chosen primary label
    (Task 3's ranked recommendation: CONTINUOUS, gated to binder + non-missing
    + depth-ok). A downstream-derived binary call is also carried, computed
    from the continuous score at the Task 3 cutoff - never trained on
    directly, per the ranked recommendation, but useful for reporting.
    """
    splits = load_frozen_splits()
    diffed = build_differenced_frame()

    out = splits.merge(
        diffed.drop(columns=["binary_label"]) if "binary_label" in diffed.columns else diffed,
        on=ID_COLUMN,
        how="inner",
        suffixes=("", "_dup"),
    )
    if len(out) != len(splits):
        raise ValueError(
            f"Label table row count ({len(out)}) does not match frozen splits "
            f"({len(splits)}) after the join - alignment broken."
        )
    if set(out[ID_COLUMN]) != set(splits[ID_COLUMN]):
        raise ValueError("Label table row IDs do not exactly match the frozen split's row IDs.")

    out["depth_ok"] = out[DEPTH_COLUMN] >= DEPTH_FILTER_THRESHOLD

    keep_cols = [ID_COLUMN, "cluster_id", "fold", "split", "is_binder", DEPTH_COLUMN, "depth_ok"]
    for competitor in COMPETITOR_COLS:
        diff_col = f"diff_{competitor}"
        missing_col = f"missing_{competitor}"

        usable = out["is_binder"] & ~out[missing_col] & out["depth_ok"]
        out[f"label_{competitor}"] = np.where(usable, out[diff_col], np.nan)

        binary = pd.Series(np.nan, index=out.index, dtype="float64")
        binary = binary.mask(usable & (out[diff_col] >= PRINCIPLED_CUTOFF), 1.0)
        binary = binary.mask(usable & (out[diff_col] <= -PRINCIPLED_CUTOFF), 0.0)
        out[f"binary_{competitor}"] = binary

        keep_cols += [diff_col, missing_col, f"label_{competitor}", f"binary_{competitor}"]

    result = out[keep_cols].reset_index(drop=True)

    # ---- assertions -------------------------------------------------------
    for competitor in COMPETITOR_COLS:
        labeled = result[f"label_{competitor}"].notna()
        assert (~result.loc[labeled, f"missing_{competitor}"]).all(), (
            f"label_{competitor} has a value where missing_{competitor} is True - "
            "every label must trace to a non-missing measurement."
        )
        assert result.loc[labeled, "is_binder"].all(), (
            f"label_{competitor} has a value for a non-binder row - primary labels "
            "are defined only for binders."
        )
    assert "background_IE_score" not in result.columns and "target_IE_score" not in result.columns, (
        "Aggregate IE-score columns (with their 0.0-as-missing sentinel) must never "
        "appear in the label table."
    )
    assert set(result[ID_COLUMN]) == set(splits[ID_COLUMN]), "Row IDs must align exactly with the frozen split."
    assert len(result) == len(splits), "Row count must align exactly with the frozen split."

    return result


def write_provenance(n_rows: int) -> Path:
    from datetime import datetime, timezone

    record = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 2: competition-assay label construction",
        "source_module": "src/labels.py",
        "formula": "diff_c = IE(c) - IE(HER2_BASELINE_COL), per raw competition column c; "
        "diff_<competitor> = mean of available replicate diff_c (skipna)",
        "baseline_column": HER2_BASELINE_COL,
        "sign_convention": (
            "diff > 0: arm scored higher than baseline -> less enrichment under block -> "
            "plausibly COMPETES. diff <= 0: unaffected by block -> plausibly DOES NOT compete. "
            "Global rule (STATED): lower IE-score = more binding-likely. Competition-arm "
            "direction (INFERRED): docs/assay_dictionary.md S2a."
        ),
        "principled_cutoff_magnitude": PRINCIPLED_CUTOFF,
        "cutoff_source": (
            "Reused from the dataset's own established label-assignment significance "
            "thresholds (data/raw/README.md: +1.3/-1.3/-3), NOT a rigorously re-derived "
            "threshold for this specific difference-of-two-p-values quantity - documented "
            "heuristic, see reports/phase2/supervision_labels.md S2."
        ),
        "depth_filter_threshold_total_reads": DEPTH_FILTER_THRESHOLD,
        "primary_label_formulation": (
            "CONTINUOUS (baseline-differenced score), gated to is_binder & non-missing "
            "diff & depth_ok. BINARY (binary_<competitor>) is downstream-derived from the "
            "same gated population at the cutoff above, carried for reporting only - never "
            "the primary training target, per reports/phase2/supervision_labels.md S4."
        ),
        "input_raw_csv_sha256": _raw_csv_sha256_from_manifest(),
        "input_raw_csv_path": "data/raw/AVIDa-hHER2.csv",
        "input_splits_parquet_path": str(SPLITS_PATH.relative_to(REPO_ROOT)),
        "input_splits_row_count": len(load_frozen_splits()),
        "output_labels_parquet_path": str(LABELS_PATH.relative_to(REPO_ROOT)),
        "output_row_count": n_rows,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROVENANCE_PATH.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    print(f"Wrote {PROVENANCE_PATH}")
    return PROVENANCE_PATH


def main_task4() -> None:
    table = build_label_table()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(LABELS_PATH, index=False)
    print(f"Wrote {LABELS_PATH} ({len(table)} rows, {len(table.columns)} columns)")
    write_provenance(len(table))


if __name__ == "__main__":
    main_task1()
    main_task2()
    main_task3()
    main_task4()
