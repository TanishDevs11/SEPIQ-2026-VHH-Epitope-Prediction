"""Registry-backed constructors for baseline and future ML models."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any, Callable, Literal


ModelName = Literal[
    "logistic_regression",
    "logistic_l1",
    "logistic_l2",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]
ModelFactory = Callable[[int], Any]


PLM_REGISTRY: dict[str, dict[str, int | str | bool]] = {
    "esm2": {
        "name": "esm2",
        "display_name": "ESM-2",
        "module": "src.esm2_embeddings",
        "embedding_dimension": 1280,
        "available": False,
        "status": "weights_not_installed",
    },
    "prott5": {
        "name": "prott5",
        "display_name": "ProtT5",
        "module": "src.prott5_embeddings",
        "embedding_dimension": 1024,
        "available": False,
        "status": "weights_not_installed",
    },
    "antiberty": {
        "name": "antiberty",
        "display_name": "AntiBERTy",
        "module": "src.antiberty_embeddings",
        "embedding_dimension": 512,
        "available": False,
        "status": "weights_not_installed",
    },
}


def _build_logistic_regression(seed: int) -> Any:
    """Build the standardized logistic-regression baseline (L2, kept for
    Phase 3 backward compatibility - identical to ``logistic_l2``).

    Args:
        seed: Random seed used by the classifier.

    Returns:
        A scikit-learn pipeline with scaling and logistic regression.
    """
    # Logistic regression benefits from scaling for the handcrafted features.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def _build_logistic_l1(seed: int) -> Any:
    """Build an L1 (sparse-feature-selecting) logistic-regression baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    penalty="l1",
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def _build_logistic_l2(seed: int) -> Any:
    """Build an L2 (ridge-regularized) logistic-regression baseline."""
    return _build_logistic_regression(seed)


def _build_random_forest(seed: int) -> Any:
    """Build the random-forest baseline classifier.

    Args:
        seed: Random seed used by the classifier.

    Returns:
        A configured scikit-learn random forest classifier.
    """
    # Defaults are intentionally conservative so this baseline stays cheap.
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        class_weight="balanced",
        n_estimators=300,
        n_jobs=-1,
        random_state=seed,
    )


def _build_xgboost(seed: int) -> Any:
    """Build an XGBoost gradient-boosted tree classifier."""
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
    )


def _build_lightgbm(seed: int) -> Any:
    """Build a LightGBM gradient-boosted tree classifier."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def _build_catboost(seed: int) -> Any:
    """Build a CatBoost gradient-boosted tree classifier."""
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=300,
        depth=4,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )


MODEL_REGISTRY: dict[str, ModelFactory] = {
    "logistic_regression": _build_logistic_regression,
    "logistic_l1": _build_logistic_l1,
    "logistic_l2": _build_logistic_l2,
    "random_forest": _build_random_forest,
    "xgboost": _build_xgboost,
    "lightgbm": _build_lightgbm,
    "catboost": _build_catboost,
}


def supported_models() -> tuple[str, ...]:
    """Return model names available through the registry.

    Returns:
        Stable tuple of supported model identifiers.
    """
    # Sorting keeps CLI help and tests deterministic as more models are added.
    return tuple(sorted(MODEL_REGISTRY))


def build_model(name: str, seed: int = 42) -> Any:
    """Instantiate a model by registry name.

    Args:
        name: Model identifier from ``supported_models()``.
        seed: Random seed passed to model constructors.

    Returns:
        A new unfitted scikit-learn estimator.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    # The registry isolates future XGBoost/LightGBM/CatBoost additions.
    try:
        factory = MODEL_REGISTRY[name]
    except KeyError as error:
        available = ", ".join(supported_models())
        raise ValueError(f"Unsupported model '{name}'. Available: {available}") from error
    return factory(seed)


def list_available_models() -> tuple[str, ...]:
    """Return PLM embedding backend names registered for Phase 5."""

    return tuple(sorted(PLM_REGISTRY))


def model_metadata(name: str) -> dict[str, int | str | bool]:
    """Return metadata for a registered PLM embedding backend."""

    normalized_name = name.strip().lower()
    try:
        metadata = PLM_REGISTRY[normalized_name]
    except KeyError as error:
        available = ", ".join(list_available_models())
        raise ValueError(f"Unsupported PLM model '{name}'. Available: {available}") from error
    return dict(metadata)


def get_model(name: str) -> ModuleType:
    """Return the registered PLM backend module without loading model weights."""

    metadata = model_metadata(name)
    return import_module(str(metadata["module"]))
