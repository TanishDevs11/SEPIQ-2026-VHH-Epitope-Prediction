"""Train and evaluate Phase 3 baseline classifiers on frozen Phase 2 data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = REPO_ROOT / "data" / "processed" / "labels.parquet"
SPLITS_PATH = REPO_ROOT / "data" / "processed" / "splits.parquet"
ID_COLUMN = "#ONU ID"
TEST_SPLIT_NAME = "frozen_test"
DEFAULT_SEED = 42


def load_data(
    labels_path: Path = LABELS_PATH,
    splits_path: Path = SPLITS_PATH,
) -> pd.DataFrame:
    """Load frozen Phase 2 labels and split assignments.

    Args:
        labels_path: Path to ``data/processed/labels.parquet``.
        splits_path: Path to ``data/processed/splits.parquet``.

    Returns:
        Labels dataframe with split metadata present.

    Raises:
        FileNotFoundError: If either frozen Phase 2 artifact is unavailable.
        KeyError: If split metadata cannot be joined by clone identifier.
    """
    # Phase 3 is read-only with respect to frozen Phase 2 parquet artifacts.
    if not labels_path.exists():
        raise FileNotFoundError(
            f"{labels_path} is unavailable. Skipping baseline training because "
            "Phase 2 labels must already be frozen."
        )
    if not splits_path.exists():
        raise FileNotFoundError(
            f"{splits_path} is unavailable. Skipping baseline training because "
            "Phase 2 train/test splits must already be frozen."
        )


    from src import features as feature_engineering

    labels = feature_engineering.load_labels(labels_path)
    if {"split", "fold"}.issubset(labels.columns):
        return labels

    splits = pd.read_parquet(splits_path)
    if ID_COLUMN not in labels.columns or ID_COLUMN not in splits.columns:
        raise KeyError(
            f"Cannot merge labels and splits without the '{ID_COLUMN}' column."
        )

    split_cols = [ID_COLUMN, "cluster_id", "fold", "split"]
    merged = labels.merge(
        splits[[column for column in split_cols if column in splits.columns]],
        on=ID_COLUMN,
        how="left",
        suffixes=("", "_split"),
    )
    if merged["split"].isna().any():
        missing = int(merged["split"].isna().sum())
        raise ValueError(f"{missing:,} labels rows do not have frozen split metadata.")
    return merged


def discover_targets(labels: pd.DataFrame) -> tuple[str, ...]:
    """Find binary target columns available for classifier baselines.

    Args:
        labels: Frozen labels dataframe.

    Returns:
        Stable tuple of ``binary_*`` target columns.

    Raises:
        ValueError: If no binary target columns are present.
    """
    # Baseline classifiers train on downstream binary labels, not continuous scores.
    targets = tuple(sorted(column for column in labels.columns if column.startswith("binary_")))
    if not targets:
        raise ValueError("No binary target columns found in labels.parquet.")
    return targets


def prepare_features(
    labels: pd.DataFrame,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Create feature matrix, target vector, and split labels for one target.

    Args:
        labels: Frozen labels dataframe with split metadata.
        target_column: Binary target column to model.

    Returns:
        Tuple of ``(X, y, split)`` aligned on usable labeled rows.

    Raises:
        KeyError: If the target or split columns are missing.
        ValueError: If no usable target rows remain.
    """
    # Feature extraction is delegated to src.features to avoid duplicate logic.
    from src import features as feature_engineering

    if target_column not in labels.columns:
        raise KeyError(f"Target column '{target_column}' is absent from labels.")
    if "split" not in labels.columns:
        raise KeyError("Frozen split metadata column 'split' is absent from labels.")

    # labels.parquet carries no `sequence` column by design (Phase 2 scope);
    # join it back and strip the vector tail before computing descriptors.
    labels = feature_engineering.attach_stripped_sequences(labels)
    feature_frame = feature_engineering.build_feature_dataframe(labels)
    usable = labels[target_column].notna()
    if not usable.any():
        raise ValueError(f"Target '{target_column}' has no non-missing labels.")

    X = feature_frame.loc[usable].reset_index(drop=True)
    y = labels.loc[usable, target_column].astype(int).reset_index(drop=True)
    split = labels.loc[usable, "split"].astype(str).reset_index(drop=True)
    return X, y, split


def train_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = DEFAULT_SEED,
) -> ClassifierMixin:
    """Build and fit one baseline model.

    Args:
        model_name: Registered model identifier.
        X_train: Training feature matrix.
        y_train: Binary training labels.
        seed: Random seed used for model construction.

    Returns:
        Fitted scikit-learn classifier.

    Raises:
        ValueError: If the training labels contain fewer than two classes.
    """
    # Classifiers and ROC/PR metrics require both classes in the training data.
    from src.models import build_model

    if y_train.nunique() < 2:
        raise ValueError("Training data contains fewer than two target classes.")
    model = build_model(model_name, seed=seed)
    model.fit(X_train, y_train)
    return model


def predict(
    model: ClassifierMixin,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict binary classes and positive-class probabilities.

    Args:
        model: Fitted scikit-learn classifier.
        X_test: Test feature matrix.

    Returns:
        Tuple of ``(predicted_class, positive_probability)`` arrays.
    """
    # All registered baselines expose predict_proba; keep the check explicit.
    import numpy as np

    y_pred = np.asarray(model.predict(X_test), dtype=int)
    if not hasattr(model, "predict_proba"):
        raise TypeError("Registered classifier must expose predict_proba().")
    y_score = np.asarray(model.predict_proba(X_test))[:, 1]
    return y_pred, y_score


def evaluate_model(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute reusable binary-classification evaluation metrics.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        y_score: Positive-class prediction scores.

    Returns:
        Dictionary containing scalar metrics and the confusion matrix.
    """
    # ROC-AUC is undefined when the test slice contains only one class.
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    has_two_classes = y_true.nunique() == 2
    metrics: dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y_true, y_score)) if has_two_classes else np.nan,
        "pr_auc": (
            float(average_precision_score(y_true, y_score))
            if has_two_classes
            else np.nan
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    return metrics


def train_test_partition(
    X: pd.DataFrame,
    y: pd.Series,
    split: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Partition rows according to the frozen Phase 2 split labels.

    Args:
        X: Feature matrix.
        y: Binary target vector.
        split: Frozen split labels aligned to ``X`` and ``y``.

    Returns:
        Tuple of ``(X_train, X_test, y_train, y_test)``.

    Raises:
        ValueError: If the frozen test split or training pool is empty.
    """
    # Do not create replacement random splits when the frozen split is missing.
    test_mask = split.eq(TEST_SPLIT_NAME)
    train_mask = ~test_mask
    if not test_mask.any():
        raise ValueError(f"No rows found for split == '{TEST_SPLIT_NAME}'.")
    if not train_mask.any():
        raise ValueError("No rows remain for training outside the frozen test split.")
    return X.loc[train_mask], X.loc[test_mask], y.loc[train_mask], y.loc[test_mask]


def print_evaluation_summary(
    model_name: str,
    target_column: str,
    n_train: int,
    n_test: int,
    metrics: dict[str, Any],
) -> None:
    """Print a concise stdout summary for one model-target run.

    Args:
        model_name: Registered model identifier.
        target_column: Evaluated target column.
        n_train: Number of training rows.
        n_test: Number of held-out test rows.
        metrics: Evaluation metrics from ``evaluate_model``.
    """
    # The concise format is meant for terminal scans and CI logs.
    print(f"\nModel: {model_name} | Target: {target_column}")
    print(f"Rows: train={n_train:,} test={n_test:,}")
    print(
        "Metrics: "
        f"ROC-AUC={metrics['roc_auc']:.4f} "
        f"PR-AUC={metrics['pr_auc']:.4f} "
        f"Accuracy={metrics['accuracy']:.4f} "
        f"Precision={metrics['precision']:.4f} "
        f"Recall={metrics['recall']:.4f} "
        f"F1={metrics['f1']:.4f}"
    )
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")


def run_baseline(
    labels: pd.DataFrame,
    model_name: str,
    target_column: str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run the full baseline workflow for one model and target.

    Args:
        labels: Frozen labels dataframe with split metadata.
        model_name: Registered model identifier.
        target_column: Binary target column to model.
        seed: Random seed used for model construction.

    Returns:
        Evaluation metrics for the held-out frozen test split.
    """
    # This function preserves the required load/prepare/train/predict/evaluate flow.
    X, y, split = prepare_features(labels, target_column)
    X_train, X_test, y_train, y_test = train_test_partition(X, y, split)
    model = train_model(model_name, X_train, y_train, seed=seed)
    y_pred, y_score = predict(model, X_test)
    metrics = evaluate_model(y_test, y_pred, y_score)
    print_evaluation_summary(model_name, target_column, len(y_train), len(y_test), metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for baseline evaluation.

    Returns:
        Parsed CLI namespace.
    """
    # Model choices come from the registry so future additions update the CLI.
    from src.models import supported_models

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(*supported_models(), "all"),
        default="all",
        help="Baseline model to run.",
    )
    parser.add_argument(
        "--target",
        default="all",
        help="Binary target column to run, or 'all' for every binary_* target.",
    )
    parser.add_argument(
        "--seed",
        default=DEFAULT_SEED,
        type=int,
        help="Random seed for registered model constructors.",
    )
    return parser.parse_args()


def main() -> None:
    """Run registered baseline evaluations from the command line."""
    # Missing local artifacts are reported as skips rather than regenerated.
    args = parse_args()
    try:
        labels = load_data()
        available_targets = discover_targets(labels)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"Baseline evaluation skipped: {error}")
        return

    from src.models import supported_models

    selected_models = supported_models() if args.model == "all" else (args.model,)
    selected_targets = available_targets if args.target == "all" else (args.target,)

    for target_column in selected_targets:
        for model_name in selected_models:
            try:
                run_baseline(labels, model_name, target_column, seed=args.seed)
            except (KeyError, TypeError, ValueError) as error:
                print(f"\nSkipped {model_name} | {target_column}: {error}")


if __name__ == "__main__":
    main()
