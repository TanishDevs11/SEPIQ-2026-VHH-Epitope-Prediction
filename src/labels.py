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


if __name__ == "__main__":
    main_task1()
    main_task2()
