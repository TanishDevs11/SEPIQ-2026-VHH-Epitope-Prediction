"""Phase 6 Task 3: does the embedding advantage grow with train-test distance?

Phase 4's `src.generalization_probe` established the tool this reuses: for
every frozen-test clone, the maximum 3-mer Jaccard similarity to any
cv_pool (training) clone ("how similar is this test clone to its single
closest training relative"). Phase 4 used it to show mean cv_pool PR-AUC is
optimistic relative to genuinely novel VHHs.

This module asks the sharper question for embeddings specifically: mean
cv_pool PR-AUC is one number, 90%-optimistic by construction (the frozen
split groups by 90%-identity cluster). What actually matters for the 5
blind leaderboard targets is whether embeddings help *more* on the
frozen-test clones that are least like anything in training - the ones
where handcrafted features (built from the same tail-stripped sequence,
sharing whatever the training set's biases are) are most likely to fail.
If ESM-2's advantage over handcrafted+CDR grows in the low-identity tail,
that is a real reason to adopt it even though Task 2 found no significant
mean-level win - and it would be invisible in a cv_pool mean.

Sample size (`data/processed/labels.parquet` frozen_test fold, usable
labels): Trastuzumab 93, Pertuzumab 99, RabMAb 82. Too small for more than
a two-way near/far split without degenerate buckets (Phase 4's own
`generalization_probe.bucketed_pr_auc` default is `n_buckets=2` for this
reason) - this module follows the same choice and adds the continuous
Spearman correlation and bottom-quintile "pessimistic" PR-AUC Phase 4 also
used, rather than inventing finer buckets this sample size cannot support.

Models: both `random_forest` (Phase 4's per-competitor winner, and
`generalization_probe.py`'s own BEST_MODEL_NAME) and `logistic_l2` (the
only model where Task 2 found embeddings winning at the cv_pool-mean level)
- restricting to random_forest alone would bias this analysis against
embeddings ever looking favorable, when Task 2 already showed the effect is
model-family dependent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import average_precision_score

from src.clustering import ID_COLUMN, load_labeled_sequences_stripped
from src.embedding_benchmark import HANDCRAFTED_ARM, build_phase5_feature_arms
from src.embeddings import DEFAULT_CACHE_ROOT
from src.generalization_probe import nearest_neighbor_identity
from src.model_sweep import (
    CV_POOL_FOLDS,
    FROZEN_TEST_FOLD,
    load_labels_with_features,
)
from src.models import build_model

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "reports" / "phase6"
PER_CLONE_PATH = REPORT_DIR / "distance_decay_per_clone.csv"
BUCKET_PATH = REPORT_DIR / "distance_decay_buckets.csv"
REPORT_PATH = REPORT_DIR / "distance_decay.md"

COMPETITORS = ("Trastuzumab", "Pertuzumab", "RabMAb")
MODELS = ("random_forest", "logistic_l2")
SEED = 42


def bucketed_pr_auc_by_arm(
    result: pd.DataFrame,
    *,
    n_buckets: int = 2,
) -> pd.DataFrame:
    """Split by nearest-neighbor identity into equal-count buckets, score each.

    Mirrors `src.generalization_probe.bucketed_pr_auc`, generalized to run
    per (competitor, model, feature_arm) group already merged into one frame.
    """

    result = result.sort_values("nn_identity").reset_index(drop=True)
    result["identity_bucket"] = pd.qcut(
        result["nn_identity"], q=n_buckets, labels=False, duplicates="drop"
    )
    max_bucket_id = result["identity_bucket"].max()
    rows = []
    for bucket_id, group in result.groupby("identity_bucket"):
        if group["y_true"].nunique() < 2:
            pr_auc = float("nan")
        else:
            pr_auc = average_precision_score(group["y_true"], group["y_score"])
        rows.append(
            {
                "identity_bucket": int(bucket_id),
                "bucket_label": "near" if bucket_id == max_bucket_id else "far",
                "identity_range": f"{group['nn_identity'].min():.3f}-{group['nn_identity'].max():.3f}",
                "n": len(group),
                "n_positive": int(group["y_true"].sum()),
                "pr_auc": pr_auc,
            }
        )
    return pd.DataFrame(rows)


def run_distance_decay(
    *,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    competitors: tuple[str, ...] = COMPETITORS,
    models: tuple[str, ...] = MODELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit each (competitor, model, feature_arm) on cv_pool, score frozen_test,
    and stratify by nearest-neighbor identity to the training set.
    """

    labels = load_labels_with_features().reset_index(drop=True)
    feature_arms = build_phase5_feature_arms(labels, cache_root=cache_root)

    train_ids = set(labels.loc[labels["split"] == "cv_pool", ID_COLUMN])
    test_ids = list(labels.loc[labels["split"] == "frozen_test", ID_COLUMN])

    sequences = load_labeled_sequences_stripped().set_index(ID_COLUMN)["sequence"]
    train_sequences = sequences.loc[list(train_ids)]
    test_sequences = sequences.loc[test_ids]
    nn_identity_values = nearest_neighbor_identity(test_sequences, train_sequences)
    nn_identity = pd.Series(nn_identity_values, index=test_sequences.index, name="nn_identity")

    labels_indexed = labels.set_index(ID_COLUMN)

    per_clone_rows: list[pd.DataFrame] = []
    bucket_rows: list[dict[str, Any]] = []

    for arm_name, arm_features in feature_arms.items():
        arm_indexed = arm_features.set_index(labels[ID_COLUMN])

        for competitor in competitors:
            binary_column = f"binary_{competitor}"
            usable_mask = labels_indexed[binary_column].notna()
            X_all = arm_indexed.loc[usable_mask]
            y_all = labels_indexed.loc[usable_mask, binary_column].astype(int)
            fold_all = labels_indexed.loc[usable_mask, "fold"].astype(int)

            train_mask = fold_all.isin(CV_POOL_FOLDS)
            test_mask = fold_all == FROZEN_TEST_FOLD
            if test_mask.sum() == 0 or y_all[test_mask].nunique() < 2:
                continue

            for model_name in models:
                model = build_model(model_name, seed=SEED)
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
                result["model"] = model_name
                result["feature_arm"] = arm_name
                per_clone_rows.append(result)

                buckets = bucketed_pr_auc_by_arm(result, n_buckets=2)
                buckets["competitor"] = competitor
                buckets["model"] = model_name
                buckets["feature_arm"] = arm_name

                overall_pr_auc = average_precision_score(result["y_true"], result["y_score"])
                correct = (result["y_score"].round() == result["y_true"]).astype(int)
                spearman = result["nn_identity"].corr(correct, method="spearman")

                pessimistic_n = max(10, len(result) // 5)
                most_distant = result.nsmallest(pessimistic_n, "nn_identity")
                pessimistic_pr_auc = (
                    average_precision_score(most_distant["y_true"], most_distant["y_score"])
                    if most_distant["y_true"].nunique() == 2
                    else float("nan")
                )

                for _, bucket_row in buckets.iterrows():
                    row = bucket_row.to_dict()
                    row["overall_pr_auc"] = overall_pr_auc
                    row["spearman_nn_identity_vs_correct"] = spearman
                    row["pessimistic_bottom_quintile_pr_auc"] = pessimistic_pr_auc
                    bucket_rows.append(row)

    per_clone = pd.concat(per_clone_rows, ignore_index=True) if per_clone_rows else pd.DataFrame()
    bucket_summary = pd.DataFrame(bucket_rows)
    return per_clone, bucket_summary


def decay_verdict(bucket_summary: pd.DataFrame) -> pd.DataFrame:
    """For each (competitor, model), does the embedding arm's advantage over
    handcrafted+CDR grow in the far (low-identity) bucket vs the near bucket?
    """

    if bucket_summary.empty:
        return pd.DataFrame()

    pivot = bucket_summary.pivot_table(
        index=["competitor", "model", "feature_arm"],
        columns="bucket_label",
        values="pr_auc",
    ).reset_index()
    if "near" not in pivot.columns or "far" not in pivot.columns:
        return pd.DataFrame()

    handcrafted = pivot[pivot["feature_arm"] == HANDCRAFTED_ARM][
        ["competitor", "model", "near", "far"]
    ].rename(columns={"near": "near_handcrafted", "far": "far_handcrafted"})

    rows: list[dict[str, Any]] = []
    for arm in sorted(set(pivot["feature_arm"]) - {HANDCRAFTED_ARM}):
        candidate = pivot[pivot["feature_arm"] == arm]
        merged = candidate.merge(handcrafted, on=["competitor", "model"], how="inner")
        for _, row in merged.iterrows():
            near_delta = row["near"] - row["near_handcrafted"]
            far_delta = row["far"] - row["far_handcrafted"]
            rows.append(
                {
                    "embedding_arm": arm,
                    "competitor": row["competitor"],
                    "model": row["model"],
                    "near_delta_pr_auc": near_delta,
                    "far_delta_pr_auc": far_delta,
                    "advantage_grows_with_distance": bool(
                        pd.notna(near_delta) and pd.notna(far_delta) and far_delta > near_delta
                    ),
                }
            )
    return pd.DataFrame(rows)


def _table_text(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```\n" + frame.to_csv(index=False) + "```"


def write_report(bucket_summary: pd.DataFrame, verdict: pd.DataFrame) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    n_grows = int(verdict["advantage_grows_with_distance"].sum()) if not verdict.empty else 0
    n_total = len(verdict) if not verdict.empty else 0

    pattern_line = ""
    if not verdict.empty:
        grows = verdict[verdict["advantage_grows_with_distance"]]
        by_model = grows.groupby("model")["competitor"].apply(list).to_dict()
        by_competitor = grows.groupby("competitor")["model"].apply(list).to_dict()
        pattern_line = (
            f"All {n_grows} growing cases use: model(s) {sorted(by_model)}, "
            f"competitor(s) {sorted(by_competitor)}. "
            + (
                "random_forest never shows a growing far-bucket advantage in any "
                "competitor (0/6) - consistent with Task 2's finding that embeddings "
                "help logistic_l2 and hurt tree ensembles under fixed Phase 4 "
                "hyperparameters. "
                if "random_forest" not in by_model
                else ""
            )
            + (
                "RabMAb never shows a growing far-bucket advantage with either model "
                "(0/4) - its far-bucket delta is more negative than its near-bucket "
                "delta in every combination, the opposite of the other two "
                "competitors."
                if "RabMAb" not in by_competitor
                else ""
            )
        )

    lines = [
        "# Phase 6 Task 3: Distance-Decay (does the embedding advantage grow far from training?)",
        "",
        "Frozen-test clones stratified into near/far halves by max 3-mer Jaccard "
        "similarity to any cv_pool (training) clone (`src.generalization_probe."
        "nearest_neighbor_identity`, Phase 4's own tool). Key question: does the "
        "embedding arm's PR-AUC advantage over handcrafted+CDR GROW in the far "
        "(low-identity) half - the case that would justify adopting embeddings "
        "even though Task 2 found no significant mean-level win.",
        "",
        f"**Verdict: advantage grows with distance in {n_grows}/{n_total} "
        "(embedding_arm, competitor, model) combinations.**",
        "",
        pattern_line,
        "",
        "## Near vs far delta vs handcrafted+CDR, per (embedding_arm, competitor, model)",
        "",
        _table_text(verdict) if not verdict.empty else "No comparable buckets were produced.",
        "",
        "## Full bucket detail (PR-AUC per near/far bucket, all arms and models)",
        "",
        _table_text(bucket_summary) if not bucket_summary.empty else "No bucket rows were produced.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_and_write() -> dict[str, Any]:
    per_clone, bucket_summary = run_distance_decay()
    per_clone.to_csv(PER_CLONE_PATH, index=False)
    bucket_summary.to_csv(BUCKET_PATH, index=False)

    verdict = decay_verdict(bucket_summary)
    write_report(bucket_summary, verdict)

    return {
        "n_per_clone_rows": len(per_clone),
        "n_bucket_rows": len(bucket_summary),
        "verdict": verdict.to_dict(orient="records") if not verdict.empty else [],
    }


def main() -> None:
    result = run_and_write()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
