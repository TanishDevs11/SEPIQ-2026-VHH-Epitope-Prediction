"""Registry-backed constructors for baseline and future ML models."""

from __future__ import annotations

from typing import Any, Callable, Literal


ModelName = Literal["logistic_regression", "random_forest"]
ModelFactory = Callable[[int], Any]


def _build_logistic_regression(seed: int) -> Any:
    """Build the standardized logistic-regression baseline.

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


MODEL_REGISTRY: dict[str, ModelFactory] = {
    "logistic_regression": _build_logistic_regression,
    "random_forest": _build_random_forest,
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
