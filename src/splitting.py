"""Phase 1.5, Tasks 4-5: cluster-aware split design, verification gate, and freeze.

Task 4 designs a cluster-aware StratifiedGroupKFold split (groups = MMseqs2
cluster ID at the chosen primary identity threshold, stratified by binder
label) with one fold reserved as a frozen held-out test set. Task 5 verifies
the design (zero group leakage, every fold non-empty for both classes)
before writing the FROZEN artifact, ``data/processed/splits.parquet``. Per
this session's explicit instruction, the final freeze is gated: if
verification fails, this script stops and reports instead of writing the
file.

Read-only against data/raw/. splits.parquet lives under data/processed/,
which is gitignored (parquet is also globally gitignored) - it is a local,
regenerable-from-documented-inputs artifact, not a git-tracked file, per
existing project convention (see .gitignore's DVC note).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.clustering import CLUSTERS_DIR, ID_COLUMN, PROCESSED_DIR, RAW_DATA_PATH, load_cluster_tsv
from src.redundancy import COMPETITOR_COLS, load_labeled_clone_table

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports" / "clustering"
SPLITS_PATH = PROCESSED_DIR / "splits.parquet"

# Primary threshold: 90%, not the originally-floated 50%. Set after Tasks
# 1-3's real numbers: at 50%/70% the labeled clones collapse into 17-30
# effective clusters for every label category (Task 2), dominated by two
# mega-clusters holding ~61-62% of all labeled data (Task 1) - not
# splittable into balanced folds at all. 90% gives 8,186 clusters (721
# binder-carrying, 450-490 per competitor), a usable size distribution
# (77% singletons, largest cluster 2.5% of the labeled set), and a 5x
# reduction in near-duplicate cross-partition leakage vs. a naive random
# split (Task 3) - the residual leakage risk at 90% is small and disclosed,
# not zero. See reports/clustering/{redundancy,leakage}.md and
# docs/research_log_29_07_26.md for the full reasoning.
PRIMARY_THRESHOLD = 0.9

# 5 folds total; fold 0 is reserved as a frozen, never-tuned-against held
# out test set, folds 1-4 are the CV pool used for model development. With
# 721 binder-carrying clusters and 450-490 per-competitor-positive clusters
# at 90% identity (Task 2), 5-way stratified-by-binder grouping leaves each
# fold ~140+ binder clusters and ~90-100 per-competitor clusters - a held
# out test set is affordable without starving the CV pool, and reserves a
# clean, never-tuned-against number for final reporting against the 5 blind
# targets, separate from whatever fold(s) are used for hyperparameter
# selection during development.
N_FOLDS = 5
TEST_FOLD_INDEX = 0
RANDOM_SEED = 42


def load_clone_frame(primary_threshold: float = PRIMARY_THRESHOLD) -> pd.DataFrame:
    """Join labeled clones (label + competitor flags + read depth) to cluster IDs."""
    clones = load_labeled_clone_table()
    depth = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, "total"])
    clones = clones.merge(depth, on=ID_COLUMN, how="left")

    tag = int(primary_threshold * 100)
    clusters = load_cluster_tsv(CLUSTERS_DIR / f"labeled_clusters_id{tag}.tsv")
    id_to_cluster = clusters.set_index("member_id")["representative_id"]
    clones["cluster_id"] = clones[ID_COLUMN].map(id_to_cluster)
    missing = clones["cluster_id"].isna().sum()
    if missing:
        raise ValueError(f"{missing} labeled clones have no cluster assignment")
    return clones


def assign_folds(
    clones: pd.DataFrame,
    n_folds: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Assign every clone to one of n_folds via StratifiedGroupKFold."""
    clones = clones.copy()
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    X = np.zeros(len(clones))
    y = clones["is_binder"].to_numpy()
    groups = clones["cluster_id"].to_numpy()
    fold = np.full(len(clones), -1, dtype=int)
    for fold_idx, (_, holdout_idx) in enumerate(splitter.split(X, y, groups)):
        fold[holdout_idx] = fold_idx
    clones["fold"] = fold
    clones["split"] = np.where(
        clones["fold"] == TEST_FOLD_INDEX, "frozen_test", "cv_pool"
    )
    return clones


def per_fold_report(clones: pd.DataFrame) -> dict[str, Any]:
    """Per-fold binder/non-binder/competitor-positive counts and median read depth."""
    report: dict[str, Any] = {}
    for fold_idx, group in clones.groupby("fold"):
        entry: dict[str, Any] = {
            "n_clones": int(len(group)),
            "n_clusters": int(group["cluster_id"].nunique()),
            "n_binder": int(group["is_binder"].sum()),
            "n_nonbinder": int((~group["is_binder"]).sum()),
            "median_read_depth": float(group["total"].median()),
            "mean_read_depth": float(group["total"].mean()),
        }
        for competitor in COMPETITOR_COLS:
            entry[f"n_positive_{competitor}"] = int(group[f"positive_{competitor}"].sum())
        report[f"fold_{fold_idx}"] = entry
    return report


def verification_gate(clones: pd.DataFrame) -> tuple[bool, list[str]]:
    """Task 5: hard gate. Must pass before the split is frozen."""
    issues: list[str] = []

    cluster_fold_counts = clones.groupby("cluster_id")["fold"].nunique()
    leaking_clusters = cluster_fold_counts[cluster_fold_counts > 1]
    if len(leaking_clusters):
        issues.append(
            f"GROUP LEAKAGE: {len(leaking_clusters)} cluster(s) span more than one fold."
        )

    for fold_idx, group in clones.groupby("fold"):
        if group["is_binder"].sum() == 0:
            issues.append(f"fold {fold_idx} has zero binders.")
        if (~group["is_binder"]).sum() == 0:
            issues.append(f"fold {fold_idx} has zero non-binders.")

    return (len(issues) == 0), issues


def competitor_coverage_warnings(clones: pd.DataFrame) -> list[str]:
    """Soft diagnostic: folds with zero competition-usable positives for a competitor."""
    warnings: list[str] = []
    for fold_idx, group in clones.groupby("fold"):
        for competitor in COMPETITOR_COLS:
            if group[f"positive_{competitor}"].sum() == 0:
                warnings.append(f"fold {fold_idx} has zero {competitor}-positive clones.")
    return warnings


def leave_one_bin_out_feasibility_note(clones: pd.DataFrame) -> dict[str, Any]:
    """Task 4: confirm folds don't preclude a later leave-one-bin-out design.

    Not built now, per scope - just confirms folds are assigned purely by
    cluster membership (independent of length or read-depth), so nothing
    about this split structurally prevents a later re-slice by any other
    bin (e.g. length or read-depth quantile) crossed with fold membership.
    """
    length_bin = pd.cut(clones["sequence_length"], bins=5)
    crosstab = pd.crosstab(clones["fold"], length_bin)
    all_bins_present_per_fold = bool((crosstab > 0).all(axis=None))
    return {
        "folds_assigned_independent_of_length": True,
        "all_length_bins_represented_in_every_fold": all_bins_present_per_fold,
        "note": (
            "Fold assignment depends only on cluster_id (Task 4), which in "
            "turn depends only on sequence identity (Task 1) - it carries no "
            "dependence on length, read depth, or any other covariate, so a "
            "later leave-one-bin-out analysis (crossing fold with any other "
            "bin) remains fully available and is not built this session."
        ),
    }


def design() -> pd.DataFrame:
    """Task 4: build the candidate fold assignment and write the design report.

    Does not write splits.parquet - that only happens in freeze(), gated on
    the Task 5 verification gate passing.
    """
    clones = load_clone_frame(PRIMARY_THRESHOLD)
    lengths = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, "sequence"])
    lengths["sequence_length"] = lengths["sequence"].str.len()
    clones = clones.merge(lengths[[ID_COLUMN, "sequence_length"]], on=ID_COLUMN, how="left")

    clones = assign_folds(clones)

    fold_report = per_fold_report(clones)
    passed, issues = verification_gate(clones)
    warnings = competitor_coverage_warnings(clones)
    bin_note = leave_one_bin_out_feasibility_note(clones)

    print(json.dumps(fold_report, indent=2))
    print(f"Gate would currently pass: {passed}")
    if issues:
        for issue in issues:
            print(f"  - {issue}")
    if warnings:
        print("WARNINGS (non-blocking):")
        for w in warnings:
            print(f"  - {w}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "split_design.json").write_text(
        json.dumps(
            {
                "primary_threshold": PRIMARY_THRESHOLD,
                "n_folds": N_FOLDS,
                "test_fold_index": TEST_FOLD_INDEX,
                "random_seed": RANDOM_SEED,
                "per_fold": fold_report,
                "gate_would_pass": passed,
                "gate_issues": issues,
                "competitor_coverage_warnings": warnings,
                "leave_one_bin_out_feasibility": bin_note,
                "frozen": False,
            },
            indent=2,
        )
    )
    return clones


def freeze(clones: pd.DataFrame | None = None) -> bool:
    """Task 5: re-verify the gate and write splits.parquet only if it passes."""
    if clones is None:
        clones = design()

    passed, issues = verification_gate(clones)
    if not passed:
        print("VERIFICATION GATE FAILED. Not writing splits.parquet.")
        for issue in issues:
            print(f"  - {issue}")
        return False

    print("Verification gate PASSED.")
    out_cols = [ID_COLUMN, "cluster_id", "fold", "split", "is_binder"]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clones[out_cols].to_parquet(SPLITS_PATH, index=False)
    print(f"Froze split assignment to {SPLITS_PATH}")
    return True


if __name__ == "__main__":
    design()
