"""Phase 7 Task 1: the deployed bin classifier used to score the blind targets.

`src/model_sweep.py` (Phase 4) already established the winning config -
`random_forest` on `whole_sequence_plus_cdr` features, one classifier per
competitor (`configs/phase4_best_configs.yaml`) - but it never persisted a
checkpoint (`models/registry.yaml` was empty before this module). This
module retrains that exact config as a deployable artifact, with one
change the sweep didn't need: **the 5 blind challenge targets are excluded
from training**, not just held out of a CV fold.

Why that matters and wasn't obvious going in: 4 of the 5 published blind
target IDs (ONU13, ONU23, ONU24, ONU429 - all but ONU11, which has no
binder label) turn out to already be rows in the training data release,
carrying real competition-assay labels (see the leave-target-out report
this module prints). Training on them and then "predicting" on them would
not be a blind prediction at all - the model would have memorized their
labels. This module removes all 5 from the training frame before fitting,
so the resulting predictions are genuinely out-of-sample, and where a real
label exists (4 of 5), the module prints prediction-vs-truth as a small
but real validation of the classifier, not a leaderboard number.

RabMAb is trained too (for reporting completeness / uncertainty context)
but is never consumed by the footprint projection (`src/submit.py`) since
Task 0 established it has no structural footprint to weight.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml

from src import cdr_features
from src import features as feature_engineering
from src.clustering import ID_COLUMN, SEQUENCE_COLUMN, RAW_DATA_PATH, strip_vector_tail
from src.models import build_model

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = REPO_ROOT / "models" / "checkpoints"
REGISTRY_PATH = REPO_ROOT / "models" / "registry.yaml"
TARGETS_PATH = REPO_ROOT / "configs" / "targets.yaml"
BEST_CONFIGS_PATH = REPO_ROOT / "configs" / "phase4_best_configs.yaml"

ALL_COMPETITORS = ("Trastuzumab", "Pertuzumab", "RabMAb")
FOOTPRINT_COMPETITORS = ("Trastuzumab", "Pertuzumab")  # RabMAb has no footprint (Task 0)
MODEL_NAME = "random_forest"  # Phase 4 winner for every competitor
DEFAULT_SEED = 42


def load_target_ids() -> List[str]:
    with open(TARGETS_PATH, "r") as f:
        config = yaml.safe_load(f)
    return list(config["targets"])


def load_target_sequences() -> pd.DataFrame:
    """Load and tail-strip the raw sequence for every blind target ID.

    Uses `data/raw/` directly (not `load_labeled_sequences_stripped()`),
    because ONU11 has no binder label and would be silently dropped by that
    helper's `binary_label.notna()` filter.
    """
    target_ids = load_target_ids()
    raw = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN])
    targets = raw[raw[ID_COLUMN].isin(target_ids)].copy()
    missing = set(target_ids) - set(targets[ID_COLUMN])
    if missing:
        raise ValueError(f"Blind target ID(s) not found in raw data: {sorted(missing)}")
    targets[SEQUENCE_COLUMN] = targets[SEQUENCE_COLUMN].apply(strip_vector_tail)
    return targets.reset_index(drop=True)


def load_training_labels(exclude_ids: List[str]) -> pd.DataFrame:
    """Labels with sequences attached, minus the blind targets (leave-target-out)."""
    labels = feature_engineering.load_labels(feature_engineering.get_labels_path())
    labels = feature_engineering.attach_stripped_sequences(labels)
    before = len(labels)
    labels = labels[~labels[ID_COLUMN].isin(exclude_ids)].reset_index(drop=True)
    removed = before - len(labels)
    print(f"Leave-target-out: removed {removed} row(s) matching blind target IDs from training.")
    return labels


def build_training_cdr_arm(labels: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Build the CDR feature arm for the (already target-excluded) training labels.

    Returns:
        (cdr_features_numeric, cdr3_vocabulary) - the vocabulary must be
        reused, unchanged, when featurizing the blind targets.
    """
    numbering_cache = cdr_features.build_or_load_numbering_cache()
    train_numbering = numbering_cache[numbering_cache[ID_COLUMN].isin(labels[ID_COLUMN])]
    cdr3_vocabulary = cdr_features.top_cdr3_kmers(
        train_numbering.loc[train_numbering["numbering_success"], "cdr3"].tolist()
    )
    cdr = cdr_features.build_cdr_feature_dataframe(
        labels[[ID_COLUMN]], numbering_cache, cdr3_vocabulary=cdr3_vocabulary
    )
    return cdr.drop(columns=["numbering_success"]), cdr3_vocabulary


def build_feature_matrix(labels: pd.DataFrame, cdr3_vocabulary: List[str] | None = None) -> Tuple[pd.DataFrame, List[str]]:
    """Build the whole_sequence_plus_cdr feature matrix for a labels-like frame.

    If `cdr3_vocabulary` is None, one is derived from this frame (use only
    for the training call); otherwise the given vocabulary is reused
    (required when featurizing new sequences to score against a fit model).
    """
    whole = feature_engineering.build_feature_dataframe(labels)
    if cdr3_vocabulary is None:
        cdr, cdr3_vocabulary = build_training_cdr_arm(labels)
    else:
        numbering_cache = cdr_features.build_or_load_numbering_cache()
        cdr_full = cdr_features.build_cdr_feature_dataframe(
            labels[[ID_COLUMN]], numbering_cache, cdr3_vocabulary=cdr3_vocabulary
        )
        cdr = cdr_full.drop(columns=["numbering_success"])
    return pd.concat([whole, cdr], axis=1), cdr3_vocabulary


def build_target_feature_matrix(targets: pd.DataFrame, cdr3_vocabulary: List[str]) -> pd.DataFrame:
    """Build the whole_sequence_plus_cdr feature matrix for the blind targets.

    Runs ANARCI directly (not the training-corpus cache) since blind targets
    are not (all) in the labeled numbering cache, and reuses the training
    CDR3 vocabulary so columns align exactly with the fit model.
    """
    whole = feature_engineering.build_feature_dataframe(targets)
    cdr = cdr_features.build_cdr_features_for_sequences(
        targets[ID_COLUMN].tolist(), targets[SEQUENCE_COLUMN].tolist(), cdr3_vocabulary
    )
    cdr_numeric = cdr.drop(columns=["numbering_success"])
    cdr_numeric.index = whole.index
    return pd.concat([whole, cdr_numeric], axis=1)


def train_classifier(
    X: pd.DataFrame, y: pd.Series, seed: int = DEFAULT_SEED
) -> object:
    model = build_model(MODEL_NAME, seed=seed)
    model.fit(X, y)
    return model


def train_all_and_score_targets(seed: int = DEFAULT_SEED) -> Dict[str, object]:
    """Train one deployed classifier per competitor and score the blind targets.

    Returns:
        Dict with keys: "models" ({competitor: fitted estimator}),
        "cdr3_vocabulary", "feature_columns", "target_predictions"
        (DataFrame: ID_COLUMN, p_compete_<Competitor> for each competitor),
        "target_ground_truth" (DataFrame of any real binary_<Competitor>
        labels the 4/5 already-in-training-data targets carry, for
        validation - NaN where genuinely unknown).
    """
    target_ids = load_target_ids()
    targets = load_target_sequences()

    training_labels = load_training_labels(exclude_ids=target_ids)
    X_train, cdr3_vocabulary = build_feature_matrix(training_labels)
    X_target = build_target_feature_matrix(targets, cdr3_vocabulary)
    X_target = X_target.reindex(columns=X_train.columns, fill_value=0.0)

    models: Dict[str, object] = {}
    predictions = {ID_COLUMN: targets[ID_COLUMN].tolist()}
    for competitor in ALL_COMPETITORS:
        binary_column = f"binary_{competitor}"
        usable_mask = training_labels[binary_column].notna()
        y = training_labels.loc[usable_mask, binary_column].astype(int)
        X_usable = X_train.loc[usable_mask]
        print(f"Training {MODEL_NAME} for {competitor} on {len(y)} usable labeled clones "
              f"(blind targets excluded)...")
        model = train_classifier(X_usable, y, seed=seed)
        models[competitor] = model
        predictions[f"p_compete_{competitor}"] = model.predict_proba(X_target)[:, 1]

    target_predictions = pd.DataFrame(predictions)

    # Real ground truth for whichever blind targets happen to already carry
    # competition labels in the training release (see module docstring).
    full_labels = feature_engineering.load_labels(feature_engineering.get_labels_path())
    truth_cols = [ID_COLUMN] + [f"binary_{c}" for c in ALL_COMPETITORS]
    target_ground_truth = full_labels.loc[
        full_labels[ID_COLUMN].isin(target_ids), truth_cols
    ].reset_index(drop=True)

    return {
        "models": models,
        "cdr3_vocabulary": cdr3_vocabulary,
        "feature_columns": list(X_train.columns),
        "target_predictions": target_predictions,
        "target_ground_truth": target_ground_truth,
    }


def save_checkpoints(result: Dict[str, object], seed: int = DEFAULT_SEED) -> None:
    """Persist fitted models + vocabulary/columns to models/checkpoints/, register them."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    registry_entries = []
    for competitor, model in result["models"].items():
        checkpoint_path = CHECKPOINT_DIR / f"bin_classifier_{competitor.lower()}.joblib"
        payload = {
            "model": model,
            "cdr3_vocabulary": result["cdr3_vocabulary"],
            "feature_columns": result["feature_columns"],
            "competitor": competitor,
        }
        joblib.dump(payload, checkpoint_path)

        import hashlib
        checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

        registry_entries.append(
            {
                "model_id": f"MDL-bin-{competitor.lower()}",
                "exp_id": "EXP-phase7-task1",
                "type": f"{MODEL_NAME}_whole_sequence_plus_cdr",
                "checkpoint": str(checkpoint_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "checkpoint_sha256": checkpoint_sha256,
                "training_data": "data/processed/labels.parquet, minus the 5 blind target IDs (leave-target-out)",
                "config_snapshot": "configs/phase4_best_configs.yaml",
                "seed": seed,
                "notes": (
                    f"Deployed retrain of Phase 4's {competitor} winner "
                    f"({MODEL_NAME}, whole_sequence_plus_cdr) for Phase 7 Task 1 "
                    "bin-to-footprint scoring. Blind targets excluded from "
                    "training so scoring them is genuinely out-of-sample."
                ),
                "reproducible": True,
            }
        )

    with open(REGISTRY_PATH, "w") as f:
        yaml.safe_dump({"models": registry_entries}, f, sort_keys=False)
    print(f"Wrote {len(registry_entries)} checkpoint(s) to {CHECKPOINT_DIR} and registered them in {REGISTRY_PATH}")


def load_checkpoints() -> Dict[str, dict]:
    """Load persisted checkpoints, keyed by competitor name."""
    checkpoints = {}
    for competitor in ALL_COMPETITORS:
        path = CHECKPOINT_DIR / f"bin_classifier_{competitor.lower()}.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"No checkpoint at {path}. Run `python -m src.bin_classifier --train` first."
            )
        checkpoints[competitor] = joblib.load(path)
    return checkpoints


def score_targets_from_checkpoints(target_ids: List[str] | None = None) -> pd.DataFrame:
    """Score arbitrary VHH targets (default: the blind challenge targets)
    using the persisted checkpoints, for use by `src.submit`.

    Returns:
        DataFrame with ID_COLUMN and p_compete_<Competitor> per competitor.
    """
    checkpoints = load_checkpoints()
    if target_ids is None:
        targets = load_target_sequences()
    else:
        raw = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN])
        targets = raw[raw[ID_COLUMN].isin(target_ids)].copy()
        targets[SEQUENCE_COLUMN] = targets[SEQUENCE_COLUMN].apply(strip_vector_tail)
        targets = targets.reset_index(drop=True)

    reference = checkpoints[ALL_COMPETITORS[0]]
    X_target = build_target_feature_matrix(targets, reference["cdr3_vocabulary"])
    X_target = X_target.reindex(columns=reference["feature_columns"], fill_value=0.0)

    predictions = {ID_COLUMN: targets[ID_COLUMN].tolist()}
    for competitor, payload in checkpoints.items():
        predictions[f"p_compete_{competitor}"] = payload["model"].predict_proba(X_target)[:, 1]
    return pd.DataFrame(predictions)


def print_validation_report(target_predictions: pd.DataFrame, target_ground_truth: pd.DataFrame) -> None:
    print("\nBlind-target predictions vs. real labels (where the target happens to")
    print("already carry a training-release competition label - see module docstring)")
    print("-" * 88)
    merged = target_predictions.merge(target_ground_truth, on=ID_COLUMN, how="left")
    for _, row in merged.iterrows():
        parts = [f"{row[ID_COLUMN]:>8s}"]
        for competitor in ALL_COMPETITORS:
            pred = row[f"p_compete_{competitor}"]
            truth = row.get(f"binary_{competitor}")
            truth_str = "unknown" if pd.isna(truth) else ("competes" if truth == 1 else "no-compete")
            parts.append(f"{competitor}: p={pred:.3f} (truth={truth_str})")
        print("  ".join(parts))


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.bin_classifier",
        description="Train the Phase 7 deployed bin classifiers and score the blind targets.",
    )
    parser.add_argument("--train", action="store_true", help="Train, save checkpoints, and report.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    if not args.train:
        parser.print_help()
        return 1

    result = train_all_and_score_targets(seed=args.seed)
    save_checkpoints(result, seed=args.seed)
    print("\nBlind target predictions")
    print("-" * 88)
    print(result["target_predictions"].to_string(index=False))
    print_validation_report(result["target_predictions"], result["target_ground_truth"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
