"""Phase 4 Task 3: classical model sweep, whole-sequence vs CDR feature ablation.

Extends `src/evaluate.py`'s frozen-split protocol from a single train/test
split into proper cluster-grouped cross-validation: `data/processed/
labels.parquet` already carries the frozen `fold` assignment from Phase 1's
`StratifiedGroupKFold` (fold 0 == `frozen_test`, folds 1-4 partition
`cv_pool`, verified 1:1 in `src/evaluate.py`'s docstring/research log). This
script trains on 3 of folds {1,2,3,4} and tests on the 4th, rotating so every
fold is held out exactly once - a real per-fold PR-AUC distribution, not one
number - then, separately, reports a single frozen-test (fold 0) PR-AUC per
config as the nearest thing to a genuinely held-out estimate.

Two feature arms, both built on tail-stripped sequences via the shared
`src.clustering.load_labeled_sequences_stripped()` helper (never on raw,
His-tag-contaminated sequences):
  - ``whole_sequence``: `src/features.py`'s 36 handcrafted descriptors (the
    Phase 3 baseline).
  - ``whole_sequence_plus_cdr``: the above plus `src/cdr_features.py`'s 86
    ANARCI/IMGT CDR-region descriptors (Phase 4's new lever).

Models come from `src/models/registry.py`. RabMAb is included per
`reports/phase4/rabmab_verdict.md`'s verdict: its labels passed every
quality check Phase 2 computed, so it stays in the sweep even though its
whole-sequence baseline is far weaker than Trastuzumab/Pertuzumab's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import cdr_features
from src import features as feature_engineering
from src.clustering import ID_COLUMN
from src.models import build_model, supported_models

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = REPO_ROOT / "data" / "processed" / "labels.parquet"
RESULTS_DIR = REPO_ROOT / "reports" / "phase4"
PER_FOLD_RESULTS_PATH = RESULTS_DIR / "model_sweep_per_fold.csv"
SUMMARY_RESULTS_PATH = RESULTS_DIR / "model_sweep_summary.csv"

COMPETITORS = ("Trastuzumab", "Pertuzumab", "RabMAb")
CV_POOL_FOLDS = (1, 2, 3, 4)
FROZEN_TEST_FOLD = 0
DEFAULT_SEED = 42


def load_labels_with_features() -> pd.DataFrame:
    """Load frozen labels with tail-stripped sequences attached."""
    labels = feature_engineering.load_labels(feature_engineering.get_labels_path())
    return feature_engineering.attach_stripped_sequences(labels)


def build_feature_arms(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build both feature arms, aligned to ``labels``'s index.

    Args:
        labels: Labels dataframe with a ``sequence`` column attached.

    Returns:
        ``{"whole_sequence": ..., "whole_sequence_plus_cdr": ...}``, each a
        dataframe of numeric feature columns only (no ID/label columns).
    """
    whole_sequence = feature_engineering.build_feature_dataframe(labels)

    numbering_cache = cdr_features.build_or_load_numbering_cache()
    cdr = cdr_features.build_cdr_feature_dataframe(labels[[ID_COLUMN]], numbering_cache)
    cdr_numeric = cdr.drop(columns=["numbering_success"])

    whole_plus_cdr = pd.concat([whole_sequence, cdr_numeric], axis=1)

    return {
        "whole_sequence": whole_sequence,
        "whole_sequence_plus_cdr": whole_plus_cdr,
    }


def evaluate_fold(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
) -> dict[str, float]:
    """Fit one model on one train split and score it on one test split."""
    model = build_model(model_name, seed=seed)
    model.fit(X_train, y_train)
    y_score = model.predict_proba(X_test)[:, 1]
    return {
        "pr_auc": float(average_precision_score(y_test, y_score)),
        "roc_auc": float(roc_auc_score(y_test, y_score))
        if y_test.nunique() == 2
        else float("nan"),
        "n_train": len(y_train),
        "n_test": len(y_test),
    }


def run_sweep(
    labels: pd.DataFrame,
    feature_arms: dict[str, pd.DataFrame],
    competitors: tuple[str, ...] = COMPETITORS,
    models: tuple[str, ...] = supported_models(),
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Run the full model x feature-arm x competitor x fold grid.

    Returns:
        Long-format per-fold results: one row per (competitor, feature_arm,
        model, fold) with ``fold == "frozen_test"`` rows alongside the
        numbered cv_pool folds.
    """
    rows: list[dict[str, Any]] = []

    for competitor in competitors:
        binary_column = f"binary_{competitor}"
        usable_mask = labels[binary_column].notna()
        y_all = labels.loc[usable_mask, binary_column].astype(int)
        fold_all = labels.loc[usable_mask, "fold"].astype(int)

        for arm_name, arm_features in feature_arms.items():
            X_all = arm_features.loc[usable_mask].reset_index(drop=True)
            y_reset = y_all.reset_index(drop=True)
            fold_reset = fold_all.reset_index(drop=True)

            for model_name in models:
                # Rotating cv_pool CV: each of folds 1-4 held out once.
                for held_out_fold in CV_POOL_FOLDS:
                    train_mask = fold_reset.isin(
                        [f for f in CV_POOL_FOLDS if f != held_out_fold]
                    )
                    test_mask = fold_reset == held_out_fold
                    if y_reset[test_mask].nunique() < 2 or y_reset[train_mask].nunique() < 2:
                        continue
                    metrics = evaluate_fold(
                        model_name,
                        X_all[train_mask],
                        y_reset[train_mask],
                        X_all[test_mask],
                        y_reset[test_mask],
                        seed,
                    )
                    rows.append(
                        {
                            "competitor": competitor,
                            "feature_arm": arm_name,
                            "model": model_name,
                            "fold": str(held_out_fold),
                            **metrics,
                        }
                    )

                # Frozen-test (fold 0): train on all of cv_pool, test once.
                train_mask = fold_reset.isin(CV_POOL_FOLDS)
                test_mask = fold_reset == FROZEN_TEST_FOLD
                if test_mask.sum() and y_reset[test_mask].nunique() == 2:
                    metrics = evaluate_fold(
                        model_name,
                        X_all[train_mask],
                        y_reset[train_mask],
                        X_all[test_mask],
                        y_reset[test_mask],
                        seed,
                    )
                    rows.append(
                        {
                            "competitor": competitor,
                            "feature_arm": arm_name,
                            "model": model_name,
                            "fold": "frozen_test",
                            **metrics,
                        }
                    )

    return pd.DataFrame(rows)


def summarize_sweep(per_fold_results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold results into mean/std PR-AUC over cv_pool folds,
    alongside the single frozen_test estimate, per (competitor, arm, model).
    """
    cv_pool = per_fold_results[per_fold_results["fold"] != "frozen_test"]
    frozen_test = per_fold_results[per_fold_results["fold"] == "frozen_test"]

    summary = (
        cv_pool.groupby(["competitor", "feature_arm", "model"])["pr_auc"]
        .agg(cv_pr_auc_mean="mean", cv_pr_auc_std="std", n_folds="count")
        .reset_index()
    )
    frozen_summary = frozen_test[
        ["competitor", "feature_arm", "model", "pr_auc", "roc_auc"]
    ].rename(columns={"pr_auc": "frozen_test_pr_auc", "roc_auc": "frozen_test_roc_auc"})

    summary = summary.merge(
        frozen_summary, on=["competitor", "feature_arm", "model"], how="left"
    )
    return summary.sort_values(["competitor", "model", "feature_arm"]).reset_index(drop=True)


def print_ablation_summary(summary: pd.DataFrame) -> None:
    """Print, per competitor and model, whether the CDR arm beats whole-sequence."""
    print("\nCDR ablation (whole_sequence -> whole_sequence_plus_cdr, cv_pool mean PR-AUC)")
    print("-" * 88)
    pivot = summary.pivot_table(
        index=["competitor", "model"],
        columns="feature_arm",
        values=["cv_pr_auc_mean", "cv_pr_auc_std"],
    )
    for (competitor, model_name), _ in pivot.iterrows():
        try:
            whole = pivot.loc[(competitor, model_name), ("cv_pr_auc_mean", "whole_sequence")]
            whole_std = pivot.loc[(competitor, model_name), ("cv_pr_auc_std", "whole_sequence")]
            cdr = pivot.loc[
                (competitor, model_name), ("cv_pr_auc_mean", "whole_sequence_plus_cdr")
            ]
            cdr_std = pivot.loc[
                (competitor, model_name), ("cv_pr_auc_std", "whole_sequence_plus_cdr")
            ]
        except KeyError:
            continue
        if pd.isna(whole) or pd.isna(cdr):
            continue
        delta = cdr - whole
        pooled_std = float(np.nanmean([whole_std, cdr_std]))
        beats_noise = abs(delta) > pooled_std
        verdict = "BEATS baseline" if delta > 0 and beats_noise else (
            "within fold noise" if abs(delta) <= pooled_std else "WORSE than baseline"
        )
        print(
            f"{competitor:12s} {model_name:20s} "
            f"whole={whole:.4f}±{whole_std:.4f}  "
            f"+CDR={cdr:.4f}±{cdr_std:.4f}  "
            f"delta={delta:+.4f}  fold_std~{pooled_std:.4f}  [{verdict}]"
        )


def main() -> None:
    """Run the full Phase 4 model sweep and write results to reports/phase4/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading labels and building feature arms (whole_sequence, whole_sequence_plus_cdr)...")
    labels = load_labels_with_features()
    feature_arms = build_feature_arms(labels)
    for arm_name, arm_features in feature_arms.items():
        print(f"  {arm_name}: {arm_features.shape[1]} features")

    print("\nRunning model sweep (this trains many small models, several minutes)...")
    per_fold_results = run_sweep(labels, feature_arms)
    per_fold_results.to_csv(PER_FOLD_RESULTS_PATH, index=False)
    print(f"Per-fold results written to {PER_FOLD_RESULTS_PATH}")

    summary = summarize_sweep(per_fold_results)
    summary.to_csv(SUMMARY_RESULTS_PATH, index=False)
    print(f"Summary written to {SUMMARY_RESULTS_PATH}")

    print("\nSummary (cv_pool mean±std PR-AUC, frozen_test PR-AUC)")
    print("-" * 88)
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(summary.to_string(index=False))

    print_ablation_summary(summary)


if __name__ == "__main__":
    main()
