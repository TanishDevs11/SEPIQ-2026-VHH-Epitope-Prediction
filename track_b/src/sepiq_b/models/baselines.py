"""Baselines and the Stage-1 model, behind one small interface.

The floor matters more than the ceiling. A LightGBM AUPRC of 0.45 means
nothing until you know that predicting the majority class scores 0.08 and
sequence length alone scores 0.31 -- at which point 0.45 is a modest gain over
length, not a result. So the baselines here are not decoration; they are what
G5 compares against, and they are deliberately ordered by how little they
know:

1. :class:`MajorityBaseline` -- a constant. Fixes the AUPRC floor at the
   prevalence and AUROC at exactly 0.5.
2. :class:`LengthOnlyBaseline` -- one feature.
3. :class:`CompositionLogisticBaseline` -- 20 features, a linear model.
4. :class:`LightGBMModel` -- the Stage-1 model, all blocks.

Every model takes a :class:`~sepiq_b.features.matrix.FeatureMatrix`, so none
of them can reach a forbidden column: the matrix has already been through the
enforced builder.

Class imbalance (~3.5% positives) is handled by class weighting rather than
resampling. Resampling changes the base rate, which silently breaks
calibration and makes the predicted probabilities uninterpretable -- and G6
gates on calibration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse

from ..features.matrix import FeatureMatrix


@dataclass
class FitResult:
    """What a fit produced, for the record."""

    model_name: str
    n_train: int
    n_features: int
    n_positive: int
    fit_seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


class BaseModel(ABC):
    """Minimal interface: fit, predict a probability, name yourself."""

    name: str = "base"
    #: Which feature blocks this model wants. ``None`` means "all of them".
    required_blocks: tuple[str, ...] | None = None

    @abstractmethod
    def fit(
        self,
        matrix: FeatureMatrix,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> FitResult: ...

    @abstractmethod
    def predict_proba(self, matrix: FeatureMatrix) -> np.ndarray:
        """Probability of the positive class, shape ``(n,)``."""

    def set_seed(self, seed: int) -> None:
        """Override where the model has a seed to set."""
        self._seed = seed


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


class MajorityBaseline(BaseModel):
    """Predicts the training prevalence for every row.

    The absolute floor. Its AUROC is exactly 0.5 by construction (no ranking
    information) and its AUPRC equals the prevalence, which is what makes it
    the reference point for reading every other AUPRC in the report.
    """

    name = "majority"

    def __init__(self) -> None:
        self._prevalence = 0.0

    def fit(self, matrix, y, sample_weight=None) -> FitResult:
        y = np.asarray(y).astype(int)
        self._prevalence = float(y.mean()) if len(y) else 0.0
        return FitResult(
            model_name=self.name,
            n_train=len(y),
            n_features=0,
            n_positive=int(y.sum()),
            details={"predicted_constant": self._prevalence},
        )

    def predict_proba(self, matrix: FeatureMatrix) -> np.ndarray:
        return np.full(matrix.shape[0], self._prevalence, dtype=float)


class LengthOnlyBaseline(BaseModel):
    """Logistic regression on sequence length alone.

    Worth its own baseline because length is often quietly predictive on
    sequence tasks (longer CDR3s bind differently), and a model that cannot
    beat one feature has not learned anything structural.
    """

    name = "length_only"
    required_blocks = ("length",)

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed
        self._model: Any = None

    def fit(self, matrix, y, sample_weight=None) -> FitResult:
        from sklearn.linear_model import LogisticRegression

        import time

        started = time.perf_counter()
        y = np.asarray(y).astype(int)
        X = matrix.dense()
        self._model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=self._seed
        )
        self._model.fit(X, y, sample_weight=sample_weight)
        return FitResult(
            model_name=self.name,
            n_train=len(y),
            n_features=int(X.shape[1]),
            n_positive=int(y.sum()),
            fit_seconds=time.perf_counter() - started,
        )

    def predict_proba(self, matrix: FeatureMatrix) -> np.ndarray:
        return self._model.predict_proba(matrix.dense())[:, 1]


class CompositionLogisticBaseline(BaseModel):
    """Logistic regression on amino-acid composition (20 features).

    The "is there any compositional signal at all" test. Standardised first,
    because the AAC columns are fractions on wildly different scales (glycine
    ~8%, tryptophan ~1%) and an unscaled logistic regression would be
    dominated by the common residues.
    """

    name = "logistic_aac"
    required_blocks = ("aac",)

    def __init__(self, seed: int = 0, params: dict[str, Any] | None = None) -> None:
        # `params` is this model's OWN hyperparameters, not the whole pipeline
        # config. The distinction is in the name because getting it wrong is
        # silent in sklearn and a TypeError deep inside LightGBM: passing the
        # full pipeline.yaml here sends `cv: {...}` through as a model
        # parameter. build_model() is the thing that knows how to extract them.
        self._seed = seed
        self._params = dict(params or {})
        self._pipeline: Any = None

    def fit(self, matrix, y, sample_weight=None) -> FitResult:
        import time

        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        started = time.perf_counter()
        y = np.asarray(y).astype(int)
        X = matrix.dense()
        self._pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logit",
                    LogisticRegression(
                        C=float(self._params.get("C", 1.0)),
                        max_iter=int(self._params.get("max_iter", 2000)),
                        class_weight=self._params.get("class_weight", "balanced"),
                        random_state=self._seed,
                    ),
                ),
            ]
        )
        self._pipeline.fit(X, y, logit__sample_weight=sample_weight)
        return FitResult(
            model_name=self.name,
            n_train=len(y),
            n_features=int(X.shape[1]),
            n_positive=int(y.sum()),
            fit_seconds=time.perf_counter() - started,
        )

    def predict_proba(self, matrix: FeatureMatrix) -> np.ndarray:
        return self._pipeline.predict_proba(matrix.dense())[:, 1]


# ---------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------


class LightGBMModel(BaseModel):
    """Class-weighted LightGBM on all feature blocks. The Stage-1 model.

    Chosen over a neural model for three concrete reasons, not by habit:

    * It consumes the **sparse** matrix directly, so the 8,192-wide hashed
      k-mer block costs nothing to densify.
    * It handles **NaN natively** by learning a default direction, which is
      what makes the CDR block's honest NaNs usable rather than a problem to
      impute away.
    * It is **interpretable via SHAP**, which matters because the useful output
      of this pipeline is a statement about what makes a HER2 binder, not a
      leaderboard position.
    """

    name = "lightgbm"
    required_blocks = None

    def __init__(self, seed: int = 0, params: dict[str, Any] | None = None) -> None:
        # `params` is the LightGBM hyperparameter dict, NOT the whole pipeline
        # config -- see the note in CompositionLogisticBaseline.
        self._seed = seed
        self._params = dict(params or {})
        self._model: Any = None
        self._feature_names: list[str] = []

    def fit(self, matrix, y, sample_weight=None) -> FitResult:
        import time

        import lightgbm as lgb

        started = time.perf_counter()
        y = np.asarray(y).astype(int)
        X = matrix.X if matrix.is_sparse else np.asarray(matrix.X)
        self._feature_names = list(matrix.names)

        params = dict(self._params)
        params.setdefault("objective", "binary")
        params.setdefault("verbose", -1)
        params["random_state"] = self._seed
        # Determinism: LightGBM's default histogram construction is
        # thread-order dependent, so a repeat run can differ in the last bits.
        # G9 requires bit-for-bit reproducibility, so determinism is forced
        # here rather than hoped for.
        params.setdefault("deterministic", True)
        params.setdefault("force_row_wise", True)

        self._model = lgb.LGBMClassifier(**params)
        self._model.fit(
            X,
            y,
            sample_weight=sample_weight,
            feature_name=self._feature_names,
        )
        return FitResult(
            model_name=self.name,
            n_train=len(y),
            n_features=int(X.shape[1]),
            n_positive=int(y.sum()),
            fit_seconds=time.perf_counter() - started,
            details={
                "n_estimators": int(params.get("n_estimators", 100)),
                "num_leaves": int(params.get("num_leaves", 31)),
                "deterministic": True,
            },
        )

    def predict_proba(self, matrix: FeatureMatrix) -> np.ndarray:
        X = matrix.X if matrix.is_sparse else np.asarray(matrix.X)
        return self._model.predict_proba(X)[:, 1]

    def feature_importance(self, top_n: int = 30) -> list[tuple[str, float]]:
        """Gain-based importances, highest first.

        Gain, not split count: split count rewards high-cardinality features
        (every k-mer bucket) regardless of whether the splits helped.
        """
        if self._model is None:
            return []
        gains = self._model.booster_.feature_importance(importance_type="gain")
        pairs = sorted(
            zip(self._feature_names, (float(g) for g in gains)),
            key=lambda item: -item[1],
        )
        return pairs[:top_n]


# ---------------------------------------------------------------------------
# ESM-2 variants (reports/esm2_preregistration.md)
# ---------------------------------------------------------------------------


class PLMLogisticModel(CompositionLogisticBaseline):
    """Pre-registered variant E1: L2 logistic head on mean-pooled ESM-2.

    Identical machinery to the composition baseline -- standardise, then L2
    logistic with the same C, max_iter and class_weight -- pointed at the
    ``plm`` block instead of ``aac``. Reusing the class rather than writing a
    second one is deliberate: E1 must differ from the composition baseline in
    its *features only*, so that a difference in score cannot be attributed to
    a difference in the head.
    """

    name = "logistic_plm"
    required_blocks = ("plm",)


class PLMLightGBMModel(LightGBMModel):
    """Pre-registered variant E2: the baseline's LightGBM on ESM-2 alone."""

    name = "lightgbm_plm"
    required_blocks = ("plm",)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

#: Baselines G4 computes as the floor for G5 to beat.
BASELINE_NAMES = ("majority", "length_only", "logistic_aac")


def build_model(
    name: str, seed: int = 0, config: dict[str, Any] | None = None
) -> BaseModel:
    """Instantiate a model by name, with its params from ``pipeline.yaml``."""
    models_config = (config or {}).get("models", {})
    if name == "majority":
        return MajorityBaseline()
    if name == "length_only":
        return LengthOnlyBaseline(seed=seed)
    if name == "logistic_aac":
        return CompositionLogisticBaseline(
            seed=seed, params=models_config.get("logistic_aac", {})
        )
    if name == "lightgbm":
        return LightGBMModel(seed=seed, params=models_config.get("lightgbm", {}))
    # The ESM-2 variants take the SAME hyperparameters as the models they are
    # compared against (pre-registration section 3): no separate config key,
    # so they cannot be tuned while the baseline is not.
    if name == "logistic_plm":
        return PLMLogisticModel(seed=seed, params=models_config.get("logistic_aac", {}))
    if name == "lightgbm_plm":
        return PLMLightGBMModel(seed=seed, params=models_config.get("lightgbm", {}))
    raise ValueError(
        f"unknown model {name!r}; known: majority, length_only, logistic_aac, "
        "lightgbm, logistic_plm, lightgbm_plm"
    )


def matrix_for_model(
    model: BaseModel,
    frame: Any,
    schema: Any = None,
    config: dict[str, Any] | None = None,
    full_matrix: FeatureMatrix | None = None,
) -> FeatureMatrix:
    """The feature matrix a given model needs, reusing a prebuilt one if possible.

    Building the full matrix is the expensive step, so when a baseline needs
    only one block it is sliced out of the prebuilt matrix rather than
    recomputed. The sliced result keeps its block layout so the model's own
    ``required_blocks`` check still works.
    """
    from ..features.matrix import build_feature_matrix, length_only_matrix

    blocks = model.required_blocks

    if blocks == ("length",):
        return length_only_matrix(frame, schema=schema)

    if blocks is None:
        if full_matrix is not None:
            return full_matrix
        return build_feature_matrix(frame, schema=schema, config=config)

    if full_matrix is not None and all(b in full_matrix.blocks for b in blocks):
        pieces = []
        names: list[str] = []
        layout: dict[str, tuple[int, int]] = {}
        for block in blocks:
            start, stop = full_matrix.blocks[block]
            pieces.append(full_matrix.X[:, start:stop])
            layout[block] = (len(names), len(names) + (stop - start))
            names.extend(full_matrix.names[start:stop])
        X = (
            sparse.hstack(pieces, format="csr")
            if any(sparse.issparse(p) for p in pieces)
            else np.hstack([np.asarray(p) for p in pieces])
        )
        return FeatureMatrix(X=X, names=names, blocks=layout)

    return build_feature_matrix(frame, schema=schema, config=config, blocks=list(blocks))
