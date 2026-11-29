"""Tests for cluster-grouped splitting.

The property under test is the one that protects every downstream metric: a
93%-identity cluster must never straddle the train/validation line. A test
that only checked "the splitter returned 5 folds" would pass on a random
split, so these tests check the leakage property directly, and also check that
a deliberately *broken* (random) split is detected -- otherwise the check
could be vacuously true.
"""

from __future__ import annotations

import numpy as np
import pytest

from sepiq_b.splits import (
    FoldAssignment,
    check_split_integrity,
    estimate_max_identity_proxy,
    find_organizer_split,
    label_to_binary,
    make_grouped_folds,
)


# ---------------------------------------------------------------------------
# The leakage property
# ---------------------------------------------------------------------------


def test_no_cluster_spans_two_folds(supervised, folds):
    frame, y, _ = supervised
    report = check_split_integrity(frame, y, folds)
    assert report.shared_clusters == 0


def test_no_sequence_spans_two_folds(supervised, folds):
    frame, y, _ = supervised
    report = check_split_integrity(frame, y, folds)
    assert report.shared_sequences == 0


def test_a_random_split_would_be_caught(supervised, schema):
    """Guard against a vacuous check.

    If ``check_split_integrity`` could not detect leakage, the two tests above
    would pass no matter what the splitter did. So build a deliberately random
    (ungrouped) assignment and assert the check flags it.
    """
    frame, y, _ = supervised
    rng = np.random.default_rng(0)
    broken = FoldAssignment(
        fold_of_row=rng.integers(0, 5, size=len(frame)),
        n_splits=5,
        group_column=schema.column("cluster"),
        label_column=schema.column("binary_label"),
        holdout_fold=0,
    )
    report = check_split_integrity(frame, y, broken)
    assert report.shared_clusters > 0, (
        "a random split must show clusters spanning folds; if it does not, the "
        "integrity check is not actually measuring leakage"
    )


# ---------------------------------------------------------------------------
# Fold composition
# ---------------------------------------------------------------------------


def test_every_fold_has_both_classes(supervised, folds):
    frame, y, _ = supervised
    report = check_split_integrity(frame, y, folds)
    assert report.empty_class_folds == []


def test_per_fold_positive_rate_tracks_the_global_rate(supervised, folds, config):
    frame, y, _ = supervised
    report = check_split_integrity(frame, y, folds)
    tolerance = float(config["gates"]["g3_splits"]["class_ratio_tolerance"])
    assert report.max_class_ratio_deviation <= tolerance


def test_every_row_is_assigned_exactly_one_fold(supervised, folds):
    frame, _, _ = supervised
    assert len(folds.fold_of_row) == len(frame)
    assert set(np.unique(folds.fold_of_row)) <= set(range(folds.n_splits))
    assert (folds.fold_of_row >= 0).all()


def test_train_and_valid_indices_are_disjoint(folds):
    for fold, train_idx, valid_idx in folds.cv_folds():
        assert len(np.intersect1d(train_idx, valid_idx)) == 0, f"fold {fold} overlaps"


def test_holdout_fold_is_excluded_from_cv(folds):
    """The hold-out must not appear as a training OR validation fold during
    development; scoring it would stop it being a hold-out."""
    seen_valid = {fold for fold, _, _ in folds.cv_folds()}
    assert folds.holdout_fold not in seen_valid
    for _, train_idx, _ in folds.cv_folds():
        holdout_rows = np.flatnonzero(folds.fold_of_row == folds.holdout_fold)
        assert len(np.intersect1d(train_idx, holdout_rows)) == 0


def test_splitter_refuses_fewer_clusters_than_folds(supervised, schema, config):
    """A grouped split into more folds than there are groups is impossible and
    must raise rather than silently produce empty folds."""
    frame, y, _ = supervised
    cluster_column = schema.column("cluster")
    tiny = frame.copy()
    tiny[cluster_column] = "Cluster_000000"  # one group
    with pytest.raises(ValueError, match="grouped split is impossible"):
        make_grouped_folds(tiny, y, schema=schema, config=config)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_folds_are_deterministic_for_a_fixed_seed(supervised, schema, config):
    frame, y, _ = supervised
    first = make_grouped_folds(frame, y, schema=schema, config=config)
    second = make_grouped_folds(frame, y, schema=schema, config=config)
    assert np.array_equal(first.fold_of_row, second.fold_of_row)


def test_identity_proxy_is_deterministic(supervised, folds):
    """Reproducibility (G9) requires the proxy not to depend on PYTHONHASHSEED;
    it uses blake2b rather than the builtin ``hash`` for exactly this reason."""
    frame, _, _ = supervised
    first = estimate_max_identity_proxy(frame, folds, 1, sample_size=120, seed=3)
    second = estimate_max_identity_proxy(frame, folds, 1, sample_size=120, seed=3)
    assert first["max"] == second["max"]
    assert first["mean"] == second["mean"]


def test_identity_proxy_labels_itself_as_a_proxy(supervised, folds):
    """A caller must not be able to mistake the number for real identity."""
    frame, _, _ = supervised
    result = estimate_max_identity_proxy(frame, folds, 1, sample_size=120)
    assert result["is_proxy"] is True
    assert "under-report" in result["caveat"]
    assert 0.0 <= result["max"] <= 1.0


# ---------------------------------------------------------------------------
# Supervised subset selection
# ---------------------------------------------------------------------------


def test_default_training_set_is_yes_and_not_only(mock_frame, schema):
    subset, y, weights = label_to_binary(mock_frame, schema=schema)
    kept = set(subset[schema.column("label")].unique())
    assert kept == {"Yes", "Not"}
    assert set(np.unique(y)) == {0, 1}
    assert (weights == 1.0).all()


def test_noise_is_never_included_even_as_a_soft_negative(mock_frame, schema):
    """noise rows are assay artifacts (enriched in negative controls) and
    carry no binding information, so the soft-negative option must not pull
    them in."""
    subset, _, _ = label_to_binary(mock_frame, schema=schema, include_non_sig=True)
    assert "noise" not in set(subset[schema.column("label")].unique())


def test_soft_negatives_are_down_weighted(mock_frame, schema, config):
    subset, y, weights = label_to_binary(mock_frame, schema=schema, include_non_sig=True)
    expected = float(config["training"]["soft_negative_weight"])
    non_sig = (subset[schema.column("label")] == "non-sig.").to_numpy()
    assert non_sig.any()
    assert np.allclose(weights[non_sig], expected)
    assert np.allclose(weights[~non_sig], 1.0)
    # Soft negatives must be labelled 0, not dropped from y.
    assert set(np.unique(y[non_sig])) == {0}


def test_organizer_split_detection_returns_none_when_absent(mock_frame):
    assert find_organizer_split(mock_frame) is None


def test_organizer_split_detection_finds_a_split_column(mock_frame):
    """If the real file ships a split, it takes priority over ours, so the
    detector has to actually find it."""
    with_split = mock_frame.copy()
    with_split["split"] = "train"
    assert find_organizer_split(with_split) == "split"
