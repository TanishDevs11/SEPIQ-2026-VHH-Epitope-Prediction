"""Phase 4 Task 4: probe the 90%-CV optimism against nearest-train-neighbor distance.

The headline risk this project has flagged since Phase 1 (`reports/
clustering/`): the frozen split groups clones by 90%-identity cluster so no
cluster crosses the train/test boundary, but blind leaderboard VHHs will
likely be far more diverse than that. If frozen-test performance is really
driven by near-duplicates that just happen to sit on the test side of a
90% cluster boundary, the ~0.9 PR-AUC headline numbers would not survive to
genuinely novel sequences.

Two complementary probes, because the coarse one turns out to be
under-powered on its own (see the first finding below):

1. Coarse, cluster-threshold-based (`data/processed/clusters/
   labeled_clusters_id{90,70,50}.tsv`, already computed in Phase 1.5): for
   each frozen-test clone, find the loosest threshold (90/70/50%) at which
   it still shares a cluster with ANY cv_pool clone. Zero test clones are
   "near" at 90% by construction (that's what a cluster-grouped split
   guarantees), so this only tells us how many test clones are more than
   70% distinct from every training clone. Answer, computed here: only
   58/3,874 (1.5%) frozen-test clones fail the 70% threshold, and of those
   58, ZERO carry a usable label for any of the three competitors - the
   coarse approach has no data to compute a pessimistic per-competitor
   estimate on. That absence is itself the finding: this single-alpaca,
   framework-dominated corpus (Phase 1's own headline result) does not
   contain enough sub-70%-identity diversity to test true novel-VHH
   generalization from held-out data alone.

2. Continuous, k-mer-similarity-based: since the coarse buckets are empty
   where it matters, this computes an actual continuous distance for every
   frozen-test clone - the maximum 3-mer Jaccard similarity to any cv_pool
   (training) clone, i.e. "how similar is this test clone to its single
   closest training relative." This has real spread even within the
   70-100% band the coarse thresholds can't resolve, and is what the
   decay analysis below actually stratifies on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score
from sklearn.feature_extraction.text import CountVectorizer

from src.clustering import ID_COLUMN, load_labeled_sequences_stripped
from src.model_sweep import (
    CV_POOL_FOLDS,
    FROZEN_TEST_FOLD,
    build_feature_arms,
    load_labels_with_features,
)
from src.models import build_model

REPO_ROOT = Path(__file__).resolve().parent.parent
CLUSTERS_DIR = REPO_ROOT / "data" / "processed" / "clusters"
RESULTS_DIR = REPO_ROOT / "reports" / "phase4"
COMPETITORS = ("Trastuzumab", "Pertuzumab", "RabMAb")
KMER_LENGTH = 3
BEST_MODEL_NAME = "random_forest"
FEATURE_ARM = "whole_sequence_plus_cdr"
SEED = 42


def load_cluster_map(threshold_pct: int) -> pd.Series:
    """Load one Phase 1.5 mmseqs cluster-assignment TSV as clone_id -> cluster_rep."""
    path = CLUSTERS_DIR / f"labeled_clusters_id{threshold_pct}.tsv"
    table = pd.read_csv(path, sep="\t", header=None, names=["cluster_rep", ID_COLUMN])
    return table.set_index(ID_COLUMN)["cluster_rep"]


def coarse_distance_bucket(
    test_ids: List[str],
    train_ids: set,
) -> pd.Series:
    """Bucket each test clone by the loosest identity threshold at which it
    still shares a cluster with some training clone (see module docstring).
    """
    cluster_maps = {threshold: load_cluster_map(threshold) for threshold in (90, 70, 50)}
    train_clusters = {
        threshold: set(cluster_map.loc[list(train_ids)])
        for threshold, cluster_map in cluster_maps.items()
    }

    buckets = {}
    for clone_id in test_ids:
        if cluster_maps[90].loc[clone_id] in train_clusters[90]:
            buckets[clone_id] = "shares_90pct_cluster_with_train"
        elif cluster_maps[70].loc[clone_id] in train_clusters[70]:
            buckets[clone_id] = "shares_70pct_cluster_with_train"
        elif cluster_maps[50].loc[clone_id] in train_clusters[50]:
            buckets[clone_id] = "shares_50pct_cluster_with_train"
        else:
            buckets[clone_id] = "no_shared_cluster_at_50pct"
    return pd.Series(buckets, name="coarse_bucket")


def kmer_matrix(sequences: pd.Series, vectorizer: CountVectorizer | None = None) -> tuple:
    """Build a binary k-mer presence matrix for a set of sequences."""
    if vectorizer is None:
        vectorizer = CountVectorizer(analyzer=lambda seq: [
            seq[i : i + KMER_LENGTH] for i in range(len(seq) - KMER_LENGTH + 1)
        ])
        matrix = vectorizer.fit_transform(sequences)
    else:
        matrix = vectorizer.transform(sequences)
    matrix = (matrix > 0).astype(np.float32)
    return matrix, vectorizer


def nearest_neighbor_identity(
    test_sequences: pd.Series,
    train_sequences: pd.Series,
) -> np.ndarray:
    """Max 3-mer Jaccard similarity from each test sequence to any train sequence.

    Computed via sparse matrix multiplication rather than an O(n_test *
    n_train) Python loop: intersection counts come from one sparse matmul,
    union sizes from the row/column k-mer-count totals (inclusion-exclusion).
    """
    train_matrix, vectorizer = kmer_matrix(train_sequences)
    test_matrix, _ = kmer_matrix(test_sequences, vectorizer)

    train_counts = np.asarray(train_matrix.sum(axis=1)).ravel()
    test_counts = np.asarray(test_matrix.sum(axis=1)).ravel()

    intersection = test_matrix @ train_matrix.T  # (n_test, n_train), sparse
    intersection = intersection.toarray()
    union = test_counts[:, None] + train_counts[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = np.where(union > 0, intersection / union, 0.0)

    return jaccard.max(axis=1)


def bucketed_pr_auc(result: pd.DataFrame, n_buckets: int = 2) -> pd.DataFrame:
    """Split by nearest-neighbor identity into equal-count buckets and score each."""
    result = result.sort_values("nn_identity").reset_index(drop=True)
    result["identity_bucket"] = pd.qcut(
        result["nn_identity"], q=n_buckets, labels=False, duplicates="drop"
    )
    rows = []
    for bucket_id, group in result.groupby("identity_bucket"):
        if group["y_true"].nunique() < 2:
            pr_auc = float("nan")
        else:
            pr_auc = average_precision_score(group["y_true"], group["y_score"])
        rows.append(
            {
                "identity_bucket": int(bucket_id),
                "identity_range": f"{group['nn_identity'].min():.3f}-{group['nn_identity'].max():.3f}",
                "n": len(group),
                "n_positive": int(group["y_true"].sum()),
                "pr_auc": pr_auc,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels_with_features().reset_index(drop=True)
    train_ids = set(labels.loc[labels["split"] == "cv_pool", ID_COLUMN])
    test_ids = list(labels.loc[labels["split"] == "frozen_test", ID_COLUMN])

    print("=== Probe 1: coarse cluster-threshold distance ===")
    coarse_buckets = coarse_distance_bucket(test_ids, train_ids)
    print(coarse_buckets.value_counts())
    far_ids = coarse_buckets[coarse_buckets != "shares_70pct_cluster_with_train"].index
    for competitor in COMPETITORS:
        binary_column = f"binary_{competitor}"
        far_usable = labels.set_index(ID_COLUMN).loc[far_ids, binary_column].notna().sum()
        print(f"  {competitor}: usable labels among non-70pct-clustered test clones: {far_usable}")

    print("\n=== Probe 2: continuous nearest-neighbor k-mer identity ===")
    sequences = load_labeled_sequences_stripped().set_index(ID_COLUMN)["sequence"]
    train_sequences = sequences.loc[list(train_ids)]
    test_sequences = sequences.loc[test_ids]
    nn_identity_values = nearest_neighbor_identity(test_sequences, train_sequences)
    nn_identity = pd.Series(nn_identity_values, index=test_sequences.index, name="nn_identity")
    print(nn_identity.describe())

    feature_arms = build_feature_arms(labels)
    feature_arm = feature_arms[FEATURE_ARM].set_index(labels[ID_COLUMN])

    labels_indexed = labels.set_index(ID_COLUMN)

    all_results = []
    for competitor in COMPETITORS:
        binary_column = f"binary_{competitor}"
        usable_mask = labels_indexed[binary_column].notna()
        X_all = feature_arm.loc[usable_mask]
        y_all = labels_indexed.loc[usable_mask, binary_column].astype(int)
        fold_all = labels_indexed.loc[usable_mask, "fold"].astype(int)

        train_mask = fold_all.isin(CV_POOL_FOLDS)
        test_mask = fold_all == FROZEN_TEST_FOLD

        model = build_model(BEST_MODEL_NAME, seed=SEED)
        model.fit(X_all[train_mask], y_all[train_mask])
        y_score = model.predict_proba(X_all[test_mask])[:, 1]

        result = pd.DataFrame(
            {
                "clone_id": X_all[test_mask].index,
                "y_true": y_all[test_mask].to_numpy(),
                "y_score": y_score,
            }
        )
        result["nn_identity"] = nn_identity.loc[result["clone_id"]].to_numpy()
        result["competitor"] = competitor
        all_results.append(result)

        print(f"\n{competitor}: frozen-test n={len(result)}, nn_identity range "
              f"[{result['nn_identity'].min():.3f}, {result['nn_identity'].max():.3f}]")

        overall_pr_auc = average_precision_score(result["y_true"], result["y_score"])
        print(f"  Overall frozen-test PR-AUC: {overall_pr_auc:.4f}")

        correlation = result[["nn_identity"]].assign(
            correct=(result["y_score"].round() == result["y_true"]).astype(int)
        )
        spearman = correlation["nn_identity"].corr(correlation["correct"], method="spearman")
        print(f"  Spearman(nn_identity, correct_classification): {spearman:.4f}")

        bucketed = bucketed_pr_auc(result, n_buckets=2)
        print("  PR-AUC by nearest-neighbor-identity half (low vs high):")
        print(bucketed.to_string(index=False))

        pessimistic_n = max(10, len(result) // 5)
        most_distant = result.nsmallest(pessimistic_n, "nn_identity")
        if most_distant["y_true"].nunique() == 2:
            pessimistic_pr_auc = average_precision_score(
                most_distant["y_true"], most_distant["y_score"]
            )
            print(
                f"  Pessimistic estimate (bottom {pessimistic_n} by nn_identity, "
                f"range [{most_distant['nn_identity'].min():.3f}, "
                f"{most_distant['nn_identity'].max():.3f}]): PR-AUC={pessimistic_pr_auc:.4f}"
            )
        else:
            print(
                f"  Pessimistic estimate (bottom {pessimistic_n} by nn_identity): "
                "degenerate (single class), PR-AUC undefined"
            )

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(RESULTS_DIR / "generalization_probe_scores.csv", index=False)
    print(f"\nPer-clone scores written to {RESULTS_DIR / 'generalization_probe_scores.csv'}")


if __name__ == "__main__":
    main()
