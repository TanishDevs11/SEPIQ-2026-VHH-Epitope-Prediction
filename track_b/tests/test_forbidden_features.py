"""Tests for forbidden-feature enforcement -- the anti-leakage machinery.

This is the most important test file for model validity. The dataset card's
label rules make ``Label`` a deterministic function of the two IE-score
columns, so a model that sees them scores near-perfectly and is worthless. The
tests below deliberately inject each forbidden column and assert the failure,
exactly as the task specification requires.

Two layers are tested separately because they fail differently:

* **Projection** -- builders receive strings, not the DataFrame, so a forbidden
  column is out of scope. Tested by proving the matrix is identical whether or
  not the forbidden columns are present at all.
* **Assertion** -- the feature names are checked against the forbidden set.
  Tested by calling it directly with injected names.
"""

from __future__ import annotations

import numpy as np
import pytest

from sepiq_b import load_schema

from sepiq_b.features.matrix import (
    ForbiddenFeatureError,
    assert_no_forbidden_features,
    build_feature_matrix,
    forbidden_columns_for,
    length_only_matrix,
)
# Physical column names, resolved from configs/schema.yaml at import time.
#
# Tests must not hard-code a CSV header. The dataset card and the shipped
# files disagree about spelling (`Sequence` vs `sequence`, `Cluster size` vs
# `Cluster_size`, ...), so a hard-coded literal silently asserts the wrong
# thing as soon as the other spelling appears -- which is what happened when
# the real headers were read on 2026-12-09. Resolved at module scope rather
# than via a fixture so that `@pytest.mark.parametrize` can use them too.
_COLUMN = load_schema().column
ID = _COLUMN("id")
SEQ = _COLUMN("sequence")
TOTAL = _COLUMN("total_reads")
LABEL = _COLUMN("label")
BINARY_LABEL = _COLUMN("binary_label")
CLUSTER = _COLUMN("cluster")
CLUSTER_NUMBER = _COLUMN("cluster_number")
CLUSTER_SIZE = _COLUMN("cluster_size")
BACKGROUND_IE = _COLUMN("background_ie")
TARGET_IE = _COLUMN("target_ie")


# ---------------------------------------------------------------------------
# The forbidden set itself
# ---------------------------------------------------------------------------


def test_every_leakage_column_is_forbidden(schema):
    """The four categories that make a model worthless, all present."""
    forbidden = set(schema.forbidden_features)
    assert BACKGROUND_IE in forbidden, "Label is a function of this"
    assert TARGET_IE in forbidden, "Label is a function of this"
    assert TOTAL in forbidden, "read count from the same panning experiment"
    assert ID in forbidden, "IDs are ordered by descending read count"
    assert LABEL in forbidden and BINARY_LABEL in forbidden


def test_cluster_columns_are_forbidden_by_default(schema):
    """Clusters are the CV grouping variable; as a feature they let a model
    memorise group identity. Cluster size is also a corpus-level statistic
    unavailable for a novel sequence at inference time."""
    forbidden = set(schema.forbidden_features)
    assert {CLUSTER, CLUSTER_NUMBER, CLUSTER_SIZE} <= forbidden


def test_sublibrary_columns_are_detected_by_pattern(mock_frame, schema):
    """The card describes the naming scheme but does not enumerate the
    columns, so they can only be found by pattern -- and all of them are
    assay readouts."""
    forbidden = forbidden_columns_for(mock_frame.columns, schema)
    marin = [c for c in mock_frame.columns if c.startswith("Marin")]
    assert marin
    assert set(marin) <= set(forbidden)


def test_sublibrary_detection_survives_a_dropped_prefix(schema):
    """Belt and braces: a real header that omits the `Marin` prefix but keeps
    a library group name must still be caught."""
    assert schema.is_sublibrary_column("Her2_Trastuzumab_C1")
    assert schema.is_sublibrary_column("NC3_C2")
    assert schema.is_sublibrary_column("Comparator_C1")
    assert not schema.is_sublibrary_column(SEQ)


# ---------------------------------------------------------------------------
# Layer 2: the assertion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "injected",
    [
        TOTAL,
        BACKGROUND_IE,
        TARGET_IE,
        LABEL,
        BINARY_LABEL,
        ID,
        CLUSTER,
        CLUSTER_SIZE,
    ],
)
def test_injecting_a_forbidden_name_raises(injected, mock_frame, schema):
    """The test the specification asks for: inject one, expect the failure."""
    with pytest.raises(ForbiddenFeatureError, match="Forbidden column"):
        assert_no_forbidden_features(
            ["aac_A", injected, "length"], mock_frame.columns, schema
        )


def test_injecting_a_sublibrary_name_raises(mock_frame, schema):
    """A sublibrary column that is present in the frame is caught by the
    explicit set (it was detected when the forbidden set was computed), so the
    message names the column rather than mentioning 'sublibrary'. Either path
    is a correct refusal; what matters is that it names the offender."""
    with pytest.raises(ForbiddenFeatureError, match="Marin-B-1st-4"):
        assert_no_forbidden_features(
            ["aac_A", "Marin-B-1st-4"], mock_frame.columns, schema
        )


def test_a_future_sublibrary_column_is_still_caught(mock_frame, schema):
    """A new sublibrary in a future data release is NOT in the frame and not in
    the static list, so only the shape-based rule can catch it. This is the
    test that exercises that second rule."""
    with pytest.raises(ForbiddenFeatureError, match="[Ss]ublibrary-shaped"):
        assert_no_forbidden_features(
            ["aac_A", "Marin-D-3rd-20"], mock_frame.columns, schema
        )


def test_legitimate_feature_names_pass(mock_frame, schema):
    assert_no_forbidden_features(
        ["aac_A", "dpc_AA", "length", "mean_hydropathy", "cdr3_length", "kmer3_h7"],
        mock_frame.columns,
        schema,
    )


def test_error_message_explains_why(mock_frame, schema):
    """A bare assertion failure would get worked around; the message has to
    say what the harm is."""
    with pytest.raises(ForbiddenFeatureError) as excinfo:
        assert_no_forbidden_features([TOTAL], mock_frame.columns, schema)
    message = str(excinfo.value)
    assert "leakage" in message.lower()
    assert "held-out" in message
    assert "schema.yaml" in message


# ---------------------------------------------------------------------------
# Layer 1: projection
# ---------------------------------------------------------------------------


def test_no_forbidden_column_name_appears_in_the_feature_matrix(mock_frame, schema, config):
    matrix = build_feature_matrix(mock_frame.head(60), schema=schema, config=config)
    forbidden = set(forbidden_columns_for(mock_frame.columns, schema))
    assert not (set(matrix.names) & forbidden)


def test_features_are_identical_with_the_forbidden_columns_removed(
    mock_frame, schema, config
):
    """The strongest statement available: dropping every forbidden column from
    the input cannot change the output, because the builders never saw them."""
    subset = mock_frame.head(60)
    full = build_feature_matrix(subset, schema=schema, config=config)

    droppable = [
        c for c in forbidden_columns_for(subset.columns, schema) if c in subset.columns
    ]
    # Keep only the sequence column plus what the schema needs to compute the
    # forbidden set; drop every actual leakage column.
    stripped = subset.drop(columns=droppable)
    reduced = build_feature_matrix(stripped, schema=schema, config=config)

    assert full.names == reduced.names
    assert full.content_hash() == reduced.content_hash()


def test_scrambling_a_forbidden_column_cannot_change_the_features(
    mock_frame, schema, config
):

    """A complementary check: if the features did depend on a forbidden
    column, randomising it would change the matrix."""
    subset = mock_frame.head(60).copy()
    before = build_feature_matrix(subset, schema=schema, config=config).content_hash()

    rng = np.random.default_rng(0)
    for column in (TOTAL, BACKGROUND_IE, TARGET_IE, ID):
        subset[column] = rng.permutation(subset[column].to_numpy())
    after = build_feature_matrix(subset, schema=schema, config=config).content_hash()

    assert before == after


def test_matrix_requires_the_sequence_column(mock_frame, schema, config):
    with pytest.raises(KeyError, match=SEQ):
        build_feature_matrix(
            mock_frame.drop(columns=[SEQ]).head(10), schema=schema, config=config
        )


def test_length_only_baseline_is_also_enforced(mock_frame, schema):
    matrix = length_only_matrix(mock_frame.head(20), schema=schema)
    assert matrix.names == ["length"]
    assert matrix.shape == (20, 1)


def test_provenance_records_the_forbidden_columns_it_saw(mock_frame, schema, config):
    """So a model card can state what was excluded, not just what was used."""
    matrix = build_feature_matrix(mock_frame.head(30), schema=schema, config=config)
    recorded = set(matrix.provenance["forbidden_columns_in_source"])
    assert TOTAL in recorded
    assert any(c.startswith("Marin") for c in recorded)


# ---------------------------------------------------------------------------
# NGS_read_count_table.csv -- analysis only, never a model input
# ---------------------------------------------------------------------------


def test_every_read_count_column_is_forbidden(schema):
    """The second file is the rawest form of the panning signal.

    `NGS_read_count_table.csv` holds per-library NGS read counts -- the counts
    the IE-scores are computed *from*. It is permitted for analysis (auditing
    the aggregation, describing the assay) and must never reach a model, so
    all 30 of its columns are in the forbidden set unconditionally, not only
    when that table happens to be the frame in hand.
    """
    read_counts = schema.forbidden_read_count_columns
    assert len(read_counts) == 30, "the real header has 30 columns"
    forbidden = set(schema.all_forbidden_columns([]))
    assert set(read_counts) <= forbidden
    assert schema.read_counts_forbidden_as_features is True


@pytest.mark.parametrize(
    "injected",
    [
        "Marin-Mother-1st-B",
        "Marin-Her2_Companion_C3_37C-1st-B",
        "Marin-NC3_C1_37C-2nd-C",
        "Marin-Her2_Trastuzumab_C3_4C-1st-B",
    ],
)
def test_injecting_a_read_count_column_raises(injected, mock_frame, schema):
    """The injection test the specification asks for, for the second file.

    These four are real headers of `NGS_read_count_table.csv`. Two of them
    (`Mother`, `Companion`) do not appear in the main table at all, so a
    pipeline that joined the read-count table in would be the only way they
    could show up -- which is exactly the mistake this guard exists to catch.
    """
    with pytest.raises(ForbiddenFeatureError):
        assert_no_forbidden_features(
            ["aac_A", injected, "length"], mock_frame.columns, schema
        )


def test_read_count_columns_are_refused_even_when_absent_from_the_frame(
    mock_frame, schema
):
    """The guard must not depend on the offending column being present.

    `forbidden_columns_for` detects sublibrary columns in the frame it is
    given. If the read-count prohibition relied on that, then features built
    from the main table -- which has no `Mother` column -- would accept a
    `Marin-Mother-1st-B` feature. The static enumeration is what closes that
    gap, and this test is what proves it is doing so.
    """
    assert "Marin-Mother-1st-B" not in set(mock_frame.columns)
    with pytest.raises(ForbiddenFeatureError):
        assert_no_forbidden_features(
            ["aac_A", "Marin-Mother-1st-B"], mock_frame.columns, schema
        )


def test_the_only_allowed_feature_source_is_the_sequence(schema):
    assert schema.allowed_feature_source_columns == [schema.column("sequence")]
