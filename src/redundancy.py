"""Phase 1.5, Task 2: redundancy diagnostics on the labeled-clone clusters.

Reports cluster-size distributions at each identity threshold and the
critical diagnostic this session exists to answer: how many INDEPENDENT
clusters contain a labeled binder / non-binder / per-competitor
competition-usable positive, since that (not the raw clone count) is the
effective sample size once a cluster-grouped CV split is imposed.

Read-only against data/raw/. Aggregate-only output (cluster-size counts and
per-threshold summary numbers) - no sequences or per-clone identifiers are
written to reports/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.clustering import CLUSTERS_DIR, ID_COLUMN, RAW_DATA_PATH, THRESHOLDS, load_cluster_tsv

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports" / "clustering"

TRAS_COLS = [
    "Marin-Her2_Trastuzumab_C1_37C-1st-B",
    "Marin-Her2_Trastuzumab_C1_4C-1st-B",
    "Marin-Her2_Trastuzumab_C2_37C-1st-B",
    "Marin-Her2_Trastuzumab_C2_4C-1st-B",
    "Marin-Her2_Trastuzumab_C3_37C-1st-B",
    "Marin-Her2_Trastuzumab_C3_4C-1st-B",
]
PERT_COLS = [
    "Marin-Her2_Pertuzumab_C3_37C-1st-B",
    "Marin-Her2_Pertuzumab_C3_4C-1st-B",
]
RAB_COLS = [
    "Marin-Her2_RabMAb_C3_37C-1st-B",
    "Marin-Her2_RabMAb_C3_4C-1st-B",
]
COMPETITOR_COLS = {"Trastuzumab": TRAS_COLS, "Pertuzumab": PERT_COLS, "RabMAb": RAB_COLS}


def load_labeled_clone_table() -> pd.DataFrame:
    """Load labeled clones with binder status and per-competitor usable-data flags."""
    usecols = [ID_COLUMN, "binary_label"] + [c for cols in COMPETITOR_COLS.values() for c in cols]
    df = pd.read_csv(RAW_DATA_PATH, usecols=usecols)
    df = df[df["binary_label"].notna()].copy()
    df["is_binder"] = df["binary_label"] == 1.0
    for competitor, cols in COMPETITOR_COLS.items():
        df[f"usable_{competitor}"] = df[cols].notna().any(axis=1)
        df[f"positive_{competitor}"] = df["is_binder"] & df[f"usable_{competitor}"]
    return df[[ID_COLUMN, "is_binder"] + [f"positive_{c}" for c in COMPETITOR_COLS]]


def cluster_size_distribution(clusters: pd.DataFrame) -> dict[str, Any]:
    """Return summary stats + histogram bins for cluster sizes."""
    sizes = clusters.groupby("representative_id").size()
    bins = [1, 2, 3, 6, 11, 21, 51, sizes.max() + 1] if len(sizes) else [1]
    labels = ["1 (singleton)", "2-2", "3-5", "6-10", "11-20", "21-50", "51+"]
    binned = pd.cut(sizes, bins=bins, labels=labels[: len(bins) - 1], right=False)
    histogram = binned.value_counts().sort_index().to_dict()
    return {
        "n_clusters": int(len(sizes)),
        "n_members": int(sizes.sum()),
        "min": int(sizes.min()),
        "max": int(sizes.max()),
        "mean": float(sizes.mean()),
        "median": float(sizes.median()),
        "singleton_clusters": int((sizes == 1).sum()),
        "singleton_fraction": float((sizes == 1).mean()),
        "size_histogram": {str(k): int(v) for k, v in histogram.items()},
    }


def effective_sample_sizes(clusters: pd.DataFrame, clones: pd.DataFrame) -> dict[str, Any]:
    """Count independent clusters containing >=1 binder/non-binder/competitor-positive."""
    merged = clusters.merge(clones, left_on="member_id", right_on=ID_COLUMN, how="inner")
    result: dict[str, Any] = {}

    binder_clusters = merged.loc[merged["is_binder"], "representative_id"].nunique()
    nonbinder_clusters = merged.loc[~merged["is_binder"], "representative_id"].nunique()
    result["clone_count_binder"] = int(merged["is_binder"].sum())
    result["clone_count_nonbinder"] = int((~merged["is_binder"]).sum())
    result["cluster_count_binder"] = int(binder_clusters)
    result["cluster_count_nonbinder"] = int(nonbinder_clusters)

    for competitor in COMPETITOR_COLS:
        col = f"positive_{competitor}"
        clone_count = int(merged[col].sum())
        cluster_count = int(merged.loc[merged[col], "representative_id"].nunique())
        result[f"clone_count_{competitor}"] = clone_count
        result[f"cluster_count_{competitor}"] = cluster_count
        result[f"shrinkage_ratio_{competitor}"] = (
            round(cluster_count / clone_count, 4) if clone_count else None
        )

    result["shrinkage_ratio_binder"] = (
        round(binder_clusters / result["clone_count_binder"], 4)
        if result["clone_count_binder"]
        else None
    )
    result["shrinkage_ratio_nonbinder"] = (
        round(nonbinder_clusters / result["clone_count_nonbinder"], 4)
        if result["clone_count_nonbinder"]
        else None
    )
    return result


def main() -> None:
    """Run Task 2 across all three identity thresholds and write the report."""
    clones = load_labeled_clone_table()
    report: dict[str, Any] = {}

    for threshold in THRESHOLDS:
        tag = int(threshold * 100)
        tsv_path = CLUSTERS_DIR / f"labeled_clusters_id{tag}.tsv"
        clusters = load_cluster_tsv(tsv_path)
        size_stats = cluster_size_distribution(clusters)
        eff = effective_sample_sizes(clusters, clones)
        report[f"id{tag}"] = {"cluster_sizes": size_stats, "effective_sample_sizes": eff}
        print(f"=== Identity threshold {threshold} ===")
        print(json.dumps(report[f"id{tag}"], indent=2))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "redundancy.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
