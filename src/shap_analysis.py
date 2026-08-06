"""Phase 4 Task 3: SHAP analysis on the best tree model.

Trains the best-performing config from `src/model_sweep.py`'s sweep (by
cv_pool mean PR-AUC, whole_sequence_plus_cdr arm) on the full cv_pool for
each competitor, computes SHAP values on the held-out frozen_test fold via
``shap.TreeExplainer``, and reports the top features by mean |SHAP|.

This is also this project's leakage check for the CDR feature set: if a
framework-region or cluster-adjacent feature dominated instead of CDR3
features, that would indicate the model is keying off something it
shouldn't (e.g. an artifact correlated with cluster membership rather than
real antigen-recognition signal) - see module docstring notes in the
generated report for the actual finding.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.model_sweep import (
    COMPETITORS,
    CV_POOL_FOLDS,
    FROZEN_TEST_FOLD,
    build_feature_arms,
    load_labels_with_features,
)
from src.models import build_model

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "reports" / "phase4"
BEST_MODEL_NAME = "random_forest"
FEATURE_ARM = "whole_sequence_plus_cdr"
TOP_N_FEATURES = 20
SEED = 42


def region_of(feature_name: str) -> str:
    """Coarse-bucket a feature name for the leakage/CDR-dominance check."""
    if feature_name.startswith("cdr3_"):
        return "CDR3"
    if feature_name.startswith("cdr1_"):
        return "CDR1"
    if feature_name.startswith("cdr2_"):
        return "CDR2"
    if feature_name.startswith("hallmark_"):
        return "hallmark_tetrad"
    if "cysteine" in feature_name or "disulfide" in feature_name:
        return "cysteine"
    return "whole_sequence"


def run_shap_for_competitor(
    competitor: str,
    labels: pd.DataFrame,
    feature_arm: pd.DataFrame,
) -> pd.DataFrame:
    """Fit the best model on cv_pool, run SHAP on frozen_test, return ranked features."""
    binary_column = f"binary_{competitor}"
    usable_mask = labels[binary_column].notna()
    X_all = feature_arm.loc[usable_mask].reset_index(drop=True)
    y_all = labels.loc[usable_mask, binary_column].astype(int).reset_index(drop=True)
    fold_all = labels.loc[usable_mask, "fold"].astype(int).reset_index(drop=True)

    train_mask = fold_all.isin(CV_POOL_FOLDS)
    test_mask = fold_all == FROZEN_TEST_FOLD

    model = build_model(BEST_MODEL_NAME, seed=SEED)
    model.fit(X_all[train_mask], y_all[train_mask])

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_all[test_mask])
    # RandomForestClassifier: shap_values is [n_samples, n_features, n_classes]
    # for this shap version; select the positive class.
    if hasattr(shap_values, "ndim") and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    elif isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs_shap = pd.Series(
        abs(shap_values).mean(axis=0), index=X_all.columns, name="mean_abs_shap"
    ).sort_values(ascending=False)

    ranked = mean_abs_shap.reset_index()
    ranked.columns = ["feature", "mean_abs_shap"]
    ranked["region"] = ranked["feature"].map(region_of)
    ranked["competitor"] = competitor
    return ranked


def plot_top_features(ranked: pd.DataFrame, competitor: str, out_path: Path) -> None:
    """Save a horizontal bar chart of the top-N features by mean |SHAP|."""
    top = ranked.head(TOP_N_FEATURES).iloc[::-1]
    colors = top["region"].map(
        {
            "CDR3": "#d62728",
            "CDR1": "#ff7f0e",
            "CDR2": "#ffbb78",
            "hallmark_tetrad": "#9467bd",
            "cysteine": "#8c564b",
            "whole_sequence": "#1f77b4",
        }
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color=colors)
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"{competitor}: top {TOP_N_FEATURES} features ({BEST_MODEL_NAME}, {FEATURE_ARM})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def print_region_summary(ranked: pd.DataFrame, competitor: str) -> None:
    """Print the top-N feature region breakdown and full ranked list for one competitor."""
    top = ranked.head(TOP_N_FEATURES)
    print(f"\n{competitor}: top {TOP_N_FEATURES} features by mean |SHAP| ({BEST_MODEL_NAME})")
    print("-" * 72)
    for _, row in top.iterrows():
        print(f"  {row['feature']:35s} {row['mean_abs_shap']:.5f}  [{row['region']}]")
    region_share = top.groupby("region")["mean_abs_shap"].sum()
    region_share = (region_share / region_share.sum() * 100).sort_values(ascending=False)
    print(f"\n  Region share of top-{TOP_N_FEATURES} mean |SHAP|:")
    for region, share in region_share.items():
        print(f"    {region:16s} {share:5.1f}%")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading labels and building feature arms...")
    labels = load_labels_with_features()
    feature_arms = build_feature_arms(labels)
    feature_arm = feature_arms[FEATURE_ARM]

    all_ranked = []
    for competitor in COMPETITORS:
        print(f"\nRunning SHAP for {competitor} ({BEST_MODEL_NAME}, {FEATURE_ARM})...")
        ranked = run_shap_for_competitor(competitor, labels, feature_arm)
        all_ranked.append(ranked)
        print_region_summary(ranked, competitor)
        plot_path = RESULTS_DIR / f"shap_top_features_{competitor.lower()}.png"
        plot_top_features(ranked, competitor, plot_path)
        print(f"  Plot saved to {plot_path}")

    combined = pd.concat(all_ranked, ignore_index=True)
    combined.to_csv(RESULTS_DIR / "shap_feature_rankings.csv", index=False)
    print(f"\nFull rankings written to {RESULTS_DIR / 'shap_feature_rankings.csv'}")


if __name__ == "__main__":
    main()
