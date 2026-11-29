"""Tests for the baselines and the Stage-1 LightGBM model.

The properties worth pinning are the ones the gates depend on: the majority
baseline must be a genuine constant, every model must learn something on a
separable problem, LightGBM must consume sparse input and NaNs without
complaint, and fits must be reproducible for a fixed seed.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from sepiq_b.features.matrix import FeatureMatrix, build_feature_matrix
from sepiq_b.models.baselines import (
    BASELINE_NAMES,
    CompositionLogisticBaseline,
    LengthOnlyBaseline,
    LightGBMModel,
    MajorityBaseline,
    build_model,
    matrix_for_model,
)


@pytest.fixture(scope="module")
def lgbm_params(config):
    """LightGBM's own hyperparameters, extracted from pipeline.yaml.

    Passing the whole pipeline config as model params is the mistake the
    `params` rename was made to prevent: it sends `cv: {...}` through to
    LightGBM and raises `TypeError: Unknown type of parameter:cv`.
    """
    return config["models"]["lightgbm"]


@pytest.fixture(scope="module")
def separable():
    """A trivially separable dense problem, so "did it learn" is unambiguous."""
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    X = np.column_stack(
        [y + rng.normal(0, 0.25, n), rng.normal(0, 1, n), rng.normal(0, 1, n)]
    ).astype(np.float32)
    matrix = FeatureMatrix(
        X=X, names=["signal", "noise1", "noise2"], blocks={"all": (0, 3)}
    )
    return matrix, y


# ---------------------------------------------------------------------------
# Majority
# ---------------------------------------------------------------------------


def test_majority_predicts_a_single_constant(separable):
    matrix, y = separable
    model = MajorityBaseline()
    model.fit(matrix, y)
    predictions = model.predict_proba(matrix)
    assert len(np.unique(predictions)) == 1
    assert predictions[0] == pytest.approx(y.mean())


def test_majority_reports_what_it_predicted(separable):
    matrix, y = separable
    result = MajorityBaseline().fit(matrix, y)
    assert result.details["predicted_constant"] == pytest.approx(y.mean())
    assert result.n_positive == int(y.sum())


def test_majority_handles_an_empty_fit():
    empty = FeatureMatrix(X=np.zeros((0, 3), dtype=np.float32), names=["a", "b", "c"])
    model = MajorityBaseline()
    model.fit(empty, np.array([], dtype=int))
    assert model.predict_proba(empty).shape == (0,)


# ---------------------------------------------------------------------------
# The learning baselines
# ---------------------------------------------------------------------------


def test_logistic_learns_a_separable_problem(separable):
    from sklearn.metrics import roc_auc_score

    matrix, y = separable
    model = CompositionLogisticBaseline(seed=0)
    model.fit(matrix, y)
    assert roc_auc_score(y, model.predict_proba(matrix)) > 0.9


def test_logistic_standardises_before_fitting(separable):
    """AAC columns are fractions on very different scales (glycine ~8%,
    tryptophan ~1%); an unscaled fit would be dominated by the common
    residues. Scaling is checked by making one column enormous."""
    from sklearn.metrics import roc_auc_score

    matrix, y = separable
    scaled = FeatureMatrix(
        X=(matrix.X * np.array([1.0, 1000.0, 1000.0], dtype=np.float32)),
        names=list(matrix.names),
        blocks=dict(matrix.blocks),
    )
    model = CompositionLogisticBaseline(seed=0)
    model.fit(scaled, y)
    assert roc_auc_score(y, model.predict_proba(scaled)) > 0.85


def test_length_only_uses_exactly_one_feature(mock_frame, schema):
    from sepiq_b.features.matrix import length_only_matrix
    from sepiq_b.splits import label_to_binary

    subset, y, _ = label_to_binary(mock_frame, schema=schema)
    matrix = length_only_matrix(subset, schema=schema)
    result = LengthOnlyBaseline(seed=0).fit(matrix, y)
    assert result.n_features == 1


def test_models_accept_sample_weights(separable):
    """Needed for the soft-negative experiment."""
    matrix, y = separable
    weights = np.where(y == 1, 2.0, 1.0)
    model = CompositionLogisticBaseline(seed=0)
    assert model.fit(matrix, y, sample_weight=weights).n_train == len(y)


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------


def test_lightgbm_consumes_sparse_input_directly(lgbm_params):
    """The reason it was chosen: the 8,192-wide hashed k-mer block must never
    need densifying."""
    rng = np.random.default_rng(1)
    n = 300
    y = (rng.random(n) < 0.3).astype(int)
    dense = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(0, 1, n)])
    matrix = FeatureMatrix(
        X=sparse.csr_matrix(dense.astype(np.float32)),
        names=["signal", "noise"],
        blocks={"all": (0, 2)},
    )
    model = LightGBMModel(seed=0, params=lgbm_params)
    model.fit(matrix, y)
    assert matrix.is_sparse
    assert model.predict_proba(matrix).shape == (n,)


def test_lightgbm_handles_nan_features_natively(lgbm_params):
    """The reason the CDR block's honest NaNs are usable rather than a problem
    to impute away."""
    rng = np.random.default_rng(2)
    n = 300
    y = (rng.random(n) < 0.3).astype(int)
    X = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(0, 1, n)]).astype(float)
    X[::5, 1] = np.nan
    matrix = FeatureMatrix(X=X, names=["signal", "sometimes_nan"], blocks={"all": (0, 2)})
    model = LightGBMModel(seed=0, params=lgbm_params)
    model.fit(matrix, y)
    assert np.isfinite(model.predict_proba(matrix)).all()


def test_lightgbm_learns_a_separable_problem(separable, lgbm_params):
    from sklearn.metrics import roc_auc_score

    matrix, y = separable
    model = LightGBMModel(seed=0, params=lgbm_params)
    model.fit(matrix, y)
    assert roc_auc_score(y, model.predict_proba(matrix)) > 0.9


def test_lightgbm_fit_is_reproducible(separable, lgbm_params):
    """G9 requires bit-for-bit OOF reproduction, which requires this."""
    matrix, y = separable
    first = LightGBMModel(seed=11, params=lgbm_params)
    first.fit(matrix, y)
    second = LightGBMModel(seed=11, params=lgbm_params)
    second.fit(matrix, y)
    assert np.array_equal(first.predict_proba(matrix), second.predict_proba(matrix))


def test_lightgbm_forces_determinism(separable, lgbm_params):
    """LightGBM's default histogram construction is thread-order dependent, so
    determinism is forced rather than hoped for."""
    matrix, y = separable
    model = LightGBMModel(seed=0, params=lgbm_params)
    result = model.fit(matrix, y)
    assert result.details["deterministic"] is True


def test_lightgbm_importance_uses_gain_and_finds_the_signal(separable, lgbm_params):
    """Gain, not split count: split count rewards high-cardinality features
    (every k-mer bucket) whether or not the splits helped."""
    matrix, y = separable
    model = LightGBMModel(seed=0, params=lgbm_params)
    model.fit(matrix, y)
    importances = model.feature_importance(top_n=3)
    assert importances[0][0] == "signal"


def test_lightgbm_importance_is_empty_before_fitting(lgbm_params):
    assert LightGBMModel(seed=0, params=lgbm_params).feature_importance() == []


# ---------------------------------------------------------------------------
# Construction and matrix selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*BASELINE_NAMES, "lightgbm"])
def test_build_model_constructs_every_registered_model(name, config):
    model = build_model(name, seed=0, config=config)
    assert model.name == name


def test_build_model_rejects_an_unknown_name(config):
    with pytest.raises(ValueError, match="unknown model"):
        build_model("transformer_xl", seed=0, config=config)


def test_matrix_for_model_slices_rather_than_rebuilding(mock_frame, schema, config):
    """Building the full matrix is the expensive step, so a baseline needing
    one block must slice it out instead of recomputing."""
    subset = mock_frame.head(80)
    full = build_feature_matrix(subset, schema=schema, config=config)
    model = build_model("logistic_aac", seed=0, config=config)
    sliced = matrix_for_model(
        model, subset, schema=schema, config=config, full_matrix=full
    )
    assert sliced.shape[1] == 20
    assert sliced.names == full.names[:20]


def test_matrix_for_model_gives_lightgbm_everything(mock_frame, schema, config):
    subset = mock_frame.head(80)
    full = build_feature_matrix(subset, schema=schema, config=config)
    model = build_model("lightgbm", seed=0, config=config)
    assert (
        matrix_for_model(
            model, subset, schema=schema, config=config, full_matrix=full
        ).shape
        == full.shape
    )


def test_matrix_for_model_builds_length_only(mock_frame, schema, config):
    model = build_model("length_only", seed=0, config=config)
    matrix = matrix_for_model(model, mock_frame.head(40), schema=schema, config=config)
    assert matrix.names == ["length"]


def test_sliced_matrix_keeps_a_usable_block_layout(mock_frame, schema, config):
    subset = mock_frame.head(40)
    full = build_feature_matrix(subset, schema=schema, config=config)
    model = build_model("logistic_aac", seed=0, config=config)
    sliced = matrix_for_model(
        model, subset, schema=schema, config=config, full_matrix=full
    )
    assert sliced.block("aac").shape[1] == 20
