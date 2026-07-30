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


if __name__ == "__main__":
    main_task1()
