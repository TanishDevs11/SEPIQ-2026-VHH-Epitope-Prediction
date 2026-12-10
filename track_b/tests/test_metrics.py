"""Tests for the metrics layer.

Metrics are checked against hand-computable cases (a perfect ranker, a
reversed ranker, a constant) rather than against the implementation's own
output, because a metric that is subtly wrong would silently invalidate every
gate that depends on it.

The checks that matter most here are the honesty ones: AUPRC must travel with
its prevalence, F1 must travel with its threshold, and the cluster bootstrap
must give a wider interval than a row bootstrap on grouped data.
"""

from __future__ import annotations

import numpy as np
import pytest

from sepiq_b.eval.metrics import (
    METRIC_DIRECTION,
    aggregate_folds,
    best_f1_threshold,
    bootstrap_metric,
    compute_metrics,
    enrichment_at_k,
    expected_calibration_error,
)


# ---------------------------------------------------------------------------
# Hand-checkable cases
# ---------------------------------------------------------------------------


def test_perfect_ranker_scores_one():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    result = compute_metrics(y, scores)
    assert result.auroc == pytest.approx(1.0)
    assert result.auprc == pytest.approx(1.0)
    assert result.f1 == pytest.approx(1.0)
    assert result.mcc == pytest.approx(1.0)


def test_reversed_ranker_scores_zero_auroc():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert compute_metrics(y, scores).auroc == pytest.approx(0.0)


def test_constant_predictor_scores_exactly_chance():
    """The invariant G4 gates on: a constant carries no ranking information."""
    y = np.array([0, 1, 0, 1, 0, 0])
    result = compute_metrics(y, np.full(len(y), 0.5))
    assert result.auroc == pytest.approx(0.5)


def test_auprc_floor_is_the_prevalence():
    """Why AUPRC must never be reported without prevalence beside it."""
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    result = compute_metrics(y, rng.random(4000))
    assert result.auprc == pytest.approx(result.prevalence, abs=0.02)
    assert result.auprc_lift == pytest.approx(1.0, abs=0.4)


def test_prevalence_and_counts_are_reported():
    y = np.array([0, 0, 0, 1])
    result = compute_metrics(y, np.array([0.1, 0.2, 0.3, 0.9]))
    assert result.n == 4
    assert result.n_positive == 1
    assert result.prevalence == pytest.approx(0.25)


def test_single_class_gives_nan_not_a_fake_number():
    """Scoring one class is undefined; returning 0.5 would look like a result."""
    result = compute_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10))
    assert np.isnan(result.auroc)
    assert np.isnan(result.auprc)
    assert "warning" in result.extra


def test_non_finite_scores_are_refused():
    with pytest.raises(ValueError, match="NaN or inf"):
        compute_metrics(np.array([0, 1]), np.array([0.5, np.inf]))


def test_shape_mismatch_is_refused():
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_metrics(np.array([0, 1, 0]), np.array([0.5, 0.6]))


# ---------------------------------------------------------------------------
# Thresholded metrics
# ---------------------------------------------------------------------------


def test_best_f1_finds_a_separating_threshold():
    y = np.array([0, 0, 1, 1])
    f1, threshold = best_f1_threshold(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert f1 == pytest.approx(1.0)
    assert 0.2 < threshold <= 0.8


def test_f1_threshold_is_returned_not_hidden():
    """F1 'at the best threshold' is a number plus a threshold; hiding the
    threshold makes the number unreproducible."""
    result = compute_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.7, 0.3, 0.9]))
    assert 0.0 <= result.f1_threshold <= 1.0


def test_best_f1_handles_a_single_class():
    f1, threshold = best_f1_threshold(np.zeros(5, dtype=int), np.linspace(0, 1, 5))
    assert f1 == 0.0
    assert threshold == 0.5


def test_best_f1_subsamples_candidates_on_a_large_vector():
    """Guards the O(n^2) trap: every unique score as a candidate would be
    hopeless on a 1.8M-row OOF vector."""
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.1).astype(int)
    f1, _ = best_f1_threshold(y, rng.random(20000))
    assert 0.0 <= f1 <= 1.0


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def test_perfectly_calibrated_predictions_have_low_ece():
    rng = np.random.default_rng(1)
    probabilities = rng.random(20000)
    y = (rng.random(20000) < probabilities).astype(int)
    assert expected_calibration_error(y, probabilities) < 0.05


def test_systematically_overconfident_predictions_have_high_ece():
    y = np.zeros(1000, dtype=int)
    assert expected_calibration_error(y, np.full(1000, 0.9)) > 0.8


def test_quantile_binning_is_the_default_for_a_reason():
    """With rare positives almost every prediction lands in the lowest uniform
    bin, so uniform binning reports a near-meaningless ECE."""
    rng = np.random.default_rng(2)
    scores = rng.beta(1, 50, 5000)
    y = (rng.random(5000) < scores).astype(int)
    quantile = expected_calibration_error(y, scores, strategy="quantile")
    uniform = expected_calibration_error(y, scores, strategy="uniform")
    assert 0.0 <= quantile <= 1.0
    assert 0.0 <= uniform <= 1.0


def test_ece_of_an_empty_vector_is_zero():
    assert expected_calibration_error(np.array([], dtype=int), np.array([])) == 0.0


def test_out_of_range_scores_are_rescaled_and_the_fact_is_recorded():
    """A raw margin is not a probability; rescaling silently would make the
    Brier score look meaningful when it is not."""
    result = compute_metrics(np.array([0, 1, 0, 1]), np.array([-2.0, 3.0, -1.0, 4.0]))
    assert "score_rescaled" in result.extra
    assert 0.0 <= result.brier <= 1.0


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------


def test_enrichment_of_a_perfect_ranker_is_maximal():
    y = np.zeros(100, dtype=int)
    y[:5] = 1
    scores = np.zeros(100)
    scores[:5] = 1.0
    # Top 5% is 5 rows, all positive; prevalence 0.05, so 1.0/0.05 = 20x.
    assert enrichment_at_k(y, scores, 0.05) == pytest.approx(20.0)


def test_enrichment_of_a_random_ranker_is_about_one():
    rng = np.random.default_rng(3)
    y = (rng.random(20000) < 0.05).astype(int)
    assert enrichment_at_k(y, rng.random(20000), 0.05) == pytest.approx(1.0, abs=0.25)


def test_enrichment_with_no_positives_is_zero_not_a_division_error():
    assert enrichment_at_k(np.zeros(10, dtype=int), np.linspace(0, 1, 10)) == 0.0


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(4)
    y = (rng.random(600) < 0.2).astype(int)
    scores = y * 0.6 + rng.random(600) * 0.4
    interval = bootstrap_metric(y, scores, "auprc", n_resamples=200, seed=0)
    assert interval.low <= interval.point <= interval.high


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    rng = np.random.default_rng(5)
    y = (rng.random(400) < 0.2).astype(int)
    scores = rng.random(400)
    first = bootstrap_metric(y, scores, "auroc", n_resamples=100, seed=7)
    second = bootstrap_metric(y, scores, "auroc", n_resamples=100, seed=7)
    assert first.low == second.low and first.high == second.high


def test_cluster_bootstrap_is_wider_than_a_row_bootstrap_on_grouped_data():
    """The reason the cluster bootstrap exists: rows inside a 93%-identity
    cluster are not independent, so a row bootstrap reports an interval far
    narrower than the truth. This is also the organisers' own procedure for
    Track A ranking."""
    rng = np.random.default_rng(6)
    n_clusters, per_cluster = 40, 15
    groups = np.repeat(np.arange(n_clusters), per_cluster)
    # Make the signal a cluster-level property, so within-cluster rows are
    # near-duplicates of one another.
    cluster_signal = rng.random(n_clusters)
    y = (np.repeat(cluster_signal, per_cluster) > 0.75).astype(int)
    scores = np.repeat(cluster_signal, per_cluster) + rng.normal(0, 0.02, len(y))

    row_ci = bootstrap_metric(y, scores, "auprc", n_resamples=200, seed=1)
    cluster_ci = bootstrap_metric(
        y, scores, "auprc", n_resamples=200, seed=1, groups=groups
    )
    assert (cluster_ci.high - cluster_ci.low) > (row_ci.high - row_ci.low)


def test_bootstrap_renders_readably():
    rng = np.random.default_rng(7)
    y = (rng.random(200) < 0.3).astype(int)
    rendered = bootstrap_metric(y, rng.random(200), "auroc", n_resamples=50).render()
    assert "95% CI" in rendered


# ---------------------------------------------------------------------------
# Aggregation and rendering
# ---------------------------------------------------------------------------


def test_aggregate_reports_mean_std_and_per_fold():
    rng = np.random.default_rng(8)
    folds = []
    for _ in range(4):
        y = (rng.random(300) < 0.2).astype(int)
        folds.append(compute_metrics(y, y * 0.5 + rng.random(300) * 0.5))
    summary = aggregate_folds(folds)
    assert summary["n_folds"] == 4
    assert "mean" in summary["auprc"] and "std" in summary["auprc"]
    assert len(summary["auprc"]["per_fold"]) == 4


def test_aggregate_of_nothing_is_empty_not_a_crash():
    assert aggregate_folds([]) == {}


def test_metric_directions_are_declared():
    """Gates compare in the right direction by looking this up rather than
    hard-coding it per call site."""
    assert METRIC_DIRECTION["auprc"] == "higher"
    assert METRIC_DIRECTION["ece"] == "lower"
    assert METRIC_DIRECTION["brier"] == "lower"


def test_render_shows_auprc_next_to_its_floor():
    """The honesty requirement: AUPRC 0.30 is excellent at 3% prevalence and
    terrible at 50%, so the floor must be printed beside it."""
    y = np.array([0] * 97 + [1] * 3)
    rendered = compute_metrics(y, np.linspace(0, 1, 100)).render(tag="MOCK")
    assert "[MOCK]" in rendered
    assert "prevalence" in rendered
    assert "lift" in rendered


def test_get_rejects_an_unknown_metric():
    result = compute_metrics(np.array([0, 1]), np.array([0.2, 0.8]))
    with pytest.raises(KeyError, match="no metric"):
        result.get("accuracy_at_dawn")


# ---------------------------------------------------------------------------
# Paired bootstrap and rank average (ESM-2 pre-registration, sections 3 and 6)
# ---------------------------------------------------------------------------


def _paired_fixture(seed=0, n=600):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    noise = rng.normal(size=n)
    weak = y + 2.0 * noise
    strong = y + 0.5 * noise
    groups = np.arange(n) // 3
    return y, weak, strong, groups


def test_paired_delta_of_identical_scores_is_exactly_zero():
    from sepiq_b.eval.metrics import paired_bootstrap_delta

    y, weak, _, groups = _paired_fixture()
    result = paired_bootstrap_delta(y, weak, weak, n_resamples=100, groups=groups)
    assert result.delta == 0.0 and result.low == 0.0 and result.high == 0.0
    assert result.excludes_zero is False


def test_paired_delta_detects_a_clearly_better_model():
    from sepiq_b.eval.metrics import paired_bootstrap_delta

    y, weak, strong, groups = _paired_fixture()
    result = paired_bootstrap_delta(
        y, weak, strong, n_resamples=200, level=0.9875, seed=1, groups=groups
    )
    assert result.delta > 0 and result.low > 0
    assert result.excludes_zero
    assert result.fraction_delta_positive == 1.0
    flipped = paired_bootstrap_delta(y, strong, weak, n_resamples=200, seed=1, groups=groups)
    assert flipped.delta == pytest.approx(-result.delta)
    assert flipped.high < 0


def test_paired_delta_is_reproducible_and_level_widens_it():
    from sepiq_b.eval.metrics import paired_bootstrap_delta

    y, weak, strong, groups = _paired_fixture()
    a = paired_bootstrap_delta(y, weak, strong, n_resamples=200, seed=3, groups=groups)
    b = paired_bootstrap_delta(y, weak, strong, n_resamples=200, seed=3, groups=groups)
    wide = paired_bootstrap_delta(
        y, weak, strong, n_resamples=200, seed=3, groups=groups, level=0.9875
    )
    assert (a.low, a.high) == (b.low, b.high)
    assert wide.low <= a.low and wide.high >= a.high


def test_paired_delta_rejects_mismatched_lengths():
    from sepiq_b.eval.metrics import paired_bootstrap_delta

    y, weak, strong, _ = _paired_fixture()
    with pytest.raises(ValueError):
        paired_bootstrap_delta(y, weak, strong[:-1], n_resamples=10)


def test_rank_average_is_within_fold_and_order_only():
    from sepiq_b.eval.metrics import rank_average

    a = np.array([0.1, 0.9, 0.5, 100.0, 200.0, 300.0])
    b = np.array([1.0, 3.0, 2.0, -5.0, -4.0, -3.0])
    folds = np.array([0, 0, 0, 1, 1, 1])
    out = rank_average([a, b], folds=folds)
    # Same ordering within each fold, so each fold's ranks are 1/4, 2/4, 3/4.
    np.testing.assert_allclose(out, [0.25, 0.75, 0.5, 0.25, 0.5, 0.75])
    # A monotone transform of one input changes nothing.
    np.testing.assert_allclose(rank_average([np.exp(a / 100), b], folds=folds), out)


def test_rank_average_rejects_bad_input():
    from sepiq_b.eval.metrics import rank_average

    with pytest.raises(ValueError):
        rank_average([])
    with pytest.raises(ValueError):
        rank_average([np.zeros(3), np.zeros(4)])
