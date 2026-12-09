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
    GROUPING_LINKAGE,
    GROUPING_RELEASED,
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
    # Pinned to the released grouping: the thing under test is what happens
    # when the *cluster column* offers too few groups. Linkage grouping would
    # ignore that column and derive groups from the sequences instead.
    with pytest.raises(ValueError, match="grouped split is impossible"):
        make_grouped_folds(
            tiny, y, schema=schema, config=config, grouping=GROUPING_RELEASED
        )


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


# ---------------------------------------------------------------------------
# Rows with no cluster id
# ---------------------------------------------------------------------------


def test_unclustered_rows_each_get_their_own_group(mock_frame, schema):
    """104 rows of the real corpus have no cluster. They must not be dropped,
    and they must not be pooled into a single NaN "cluster" -- pooling would
    force them all into one fold and assert they are 93%-identical to each
    other, which nothing in the data says."""
    import numpy as np

    from sepiq_b.splits import assign_group_ids

    frame = mock_frame.head(50).copy()
    cluster = schema.column("cluster")
    frame[cluster] = frame[cluster].astype(object)
    frame.loc[frame.index[:3], cluster] = None

    grouping = assign_group_ids(frame, schema=schema)

    assert grouping.n_rows == 50, "no row may be dropped"
    assert grouping.n_singletons == 3
    prefix = schema.singleton_group_prefix
    singletons = [g for g in grouping.group_of_row if g.startswith(prefix)]
    assert len(singletons) == 3
    assert len(set(singletons)) == 3, "each unclustered row gets a DISTINCT group"
    assert len(grouping.group_of_row) == len(frame)
    assert not any(g == "nan" or g == "None" for g in grouping.group_of_row)
    # Deterministic for a given frame.
    again = assign_group_ids(frame, schema=schema)
    assert np.array_equal(grouping.group_of_row, again.group_of_row)


def test_grouped_folds_use_the_singleton_ids(mock_frame, schema, config):
    """The fold assignment must carry the ids it actually grouped by, so the
    integrity check cannot silently re-read the NaN cluster column."""
    from sepiq_b.splits import check_split_integrity, label_to_binary, make_grouped_folds

    frame, y, _ = label_to_binary(mock_frame, schema=schema)
    frame = frame.copy()
    cluster = schema.column("cluster")
    frame[cluster] = frame[cluster].astype(object)
    frame.loc[frame.index[:5], cluster] = None

    # The singleton substitution is a property of the released grouping only:
    # under linkage grouping a row with no cluster id needs no substitution,
    # because its group comes from its sequence.
    assignment = make_grouped_folds(
        frame, y, schema=schema, config=config, grouping=GROUPING_RELEASED
    )
    assert assignment.grouping == GROUPING_RELEASED
    assert assignment.group_of_row is not None
    assert assignment.n_singleton_groups == 5

    report = check_split_integrity(frame, y, assignment, schema=schema)
    assert report.n_singleton_groups == 5
    # The property grouping exists to guarantee still holds with singletons in.
    assert report.shared_clusters == 0
    assert report.shared_sequences == 0


# ---------------------------------------------------------------------------
# Linkage grouping -- the leak-free split
# ---------------------------------------------------------------------------


def test_default_grouping_comes_from_the_config(supervised, schema, config):
    """The grouping is a configured decision, not a hard-coded one.

    It matters that this is read from `cv.grouping` rather than defaulted in
    code: the released-cluster grouping leaks and the linkage grouping does
    not, so which one ran has to be visible in the config and in the report.
    """
    frame, y, _ = supervised
    assignment = make_grouped_folds(frame, y, schema=schema, config=config)
    assert assignment.grouping == config["cv"]["grouping"]


def test_linkage_grouping_leaves_no_near_duplicate_across_folds(
    supervised, schema, config
):
    """The defining property: under linkage grouping the near-duplicate rate is
    zero, and zero by construction rather than by luck.

    Single linkage is the transitive closure of the >=threshold relation, so
    two sequences above the threshold are in the same component and therefore
    the same fold. If this ever fails, the splitter and `true_identity`
    disagree and the split's guarantee is void.
    """
    from sepiq_b.splits import near_duplicate_audit

    frame, y, _ = supervised
    assignment = make_grouped_folds(
        frame, y, schema=schema, config=config, grouping=GROUPING_LINKAGE
    )
    assert assignment.grouping == GROUPING_LINKAGE
    audit = near_duplicate_audit(frame, assignment, schema=schema, identity_threshold=0.93)
    if audit.get("computed"):
        assert audit["fraction_with_near_identical_training_neighbour"] == 0.0


def test_splitter_refuses_a_group_bigger_than_one_fold(supervised, schema, config):
    """A group holding more than 1/n_splits of the rows cannot fit in a fold.

    Single linkage can produce one by chaining, which is its known failure
    mode. The splitter must refuse rather than hand back folds of the wrong
    size, because a caller has no way to notice the difference.
    """
    frame, y, _ = supervised
    cluster_column = schema.column("cluster")
    lopsided = frame.copy()
    groups = np.array(
        [f"Cluster_{i:06d}" for i in range(len(lopsided))], dtype=object
    )
    # Half of all rows in one group, with 5 folds: cannot be placed.
    groups[: len(groups) // 2] = "Cluster_giant"
    lopsided[cluster_column] = groups

    with pytest.raises(ValueError, match="more than the"):
        make_grouped_folds(
            lopsided, y, schema=schema, config=config, grouping=GROUPING_RELEASED
        )


def test_linkage_group_ids_are_deterministic(supervised, schema):
    """Same rows in, same group ids out -- including through the disk cache."""
    from sepiq_b.splits import assign_group_ids

    frame, _, _ = supervised
    first = assign_group_ids(frame, schema=schema, grouping=GROUPING_LINKAGE)
    second = assign_group_ids(frame, schema=schema, grouping=GROUPING_LINKAGE)
    assert np.array_equal(first.group_of_row, second.group_of_row)
    assert first.n_groups == second.n_groups


def test_assign_group_ids_rejects_an_unknown_grouping(supervised, schema):
    from sepiq_b.splits import assign_group_ids

    frame, _, _ = supervised
    with pytest.raises(ValueError, match="grouping must be one of"):
        assign_group_ids(frame, schema=schema, grouping="random")
