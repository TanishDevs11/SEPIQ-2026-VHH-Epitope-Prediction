"""Tests for G1, the schema and integrity gate.

A schema gate that only passes on good data is half a gate. Each test below
corrupts the mock corpus in one specific way and asserts G1 notices -- because
the real corpus is gated and unseen, so G1's sensitivity is the only thing
standing between a schema surprise and a silently wrong pipeline.
"""

from __future__ import annotations

import pytest

from sepiq_b import load_schema

from sepiq_b.gates.base import GateContext, GateStatus
from sepiq_b.gates.g1_schema import G1SchemaGate, quarantined_indices
from sepiq_b.io import Dataset, frame_hash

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



def _run(frame, schema, config):
    dataset = Dataset(
        frame=frame, source="mock", data_hash=frame_hash(frame), schema=schema
    )
    context = GateContext(
        source="mock", schema=schema, config=config, dataset=dataset
    )
    return G1SchemaGate().run(context), context


def _measurement(result, name):
    return next(m for m in result.measurements if m.name == name)


# ---------------------------------------------------------------------------
# Clean data
# ---------------------------------------------------------------------------


def test_clean_mock_corpus_passes(mock_frame, schema, config):
    result, _ = _run(mock_frame, schema, config)
    assert result.status is GateStatus.PASS, [m.as_dict() for m in result.measurements if m.status is not GateStatus.PASS]


def test_reports_row_and_label_counts(mock_frame, schema, config):
    result, _ = _run(mock_frame, schema, config)
    assert _measurement(result, "n_rows").value == len(mock_frame)
    counts = _measurement(result, "label_counts").value
    assert set(counts) == {"Yes", "Not", "noise", "non-sig."}


def test_reports_cluster_count(mock_frame, schema, config):
    result, _ = _run(mock_frame, schema, config)
    assert _measurement(result, "n_clusters").value == mock_frame[CLUSTER].nunique()


# ---------------------------------------------------------------------------
# Required columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("column", [SEQ, LABEL, BACKGROUND_IE])
def test_missing_required_column_fails(mock_frame, schema, config, column):
    result, _ = _run(mock_frame.drop(columns=[column]), schema, config)
    assert result.status is GateStatus.FAIL
    assert column in _measurement(result, "missing_required_columns").value


def test_missing_column_message_points_at_the_config(mock_frame, schema, config):
    """The fix for a header mismatch is the config, not the gate."""
    result, _ = _run(mock_frame.drop(columns=[LABEL]), schema, config)
    assert any("configs/schema.yaml" in m for m in result.messages)


def test_absent_optional_column_warns_but_does_not_fail(mock_frame, schema, config):
    result, _ = _run(mock_frame.drop(columns=[CLUSTER_SIZE]), schema, config)
    assert result.status is GateStatus.WARN
    assert CLUSTER_SIZE in _measurement(result, "absent_optional_columns").value


# ---------------------------------------------------------------------------
# Sequences
# ---------------------------------------------------------------------------


def test_non_canonical_residues_are_quarantined_not_dropped(mock_frame, schema, config):
    """The row count must be unchanged; quarantine means recorded and excluded
    from features, never deleted from the table."""
    corrupted = mock_frame.copy()
    corrupted.loc[corrupted.index[:3], SEQ] = "QVQLQESGGGXXXBZ" + "A" * 95
    result, context = _run(corrupted, schema, config)
    assert result.details["non_canonical"]["n_rows"] == 3
    assert set(result.details["non_canonical"]["offending_characters"]) == {"X", "B", "Z"}
    assert len(quarantined_indices(context)) == 3
    assert _measurement(result, "n_rows").value == len(corrupted)


def test_many_non_canonical_sequences_fail(mock_frame, schema, config):
    corrupted = mock_frame.copy()
    n_bad = int(0.05 * len(corrupted))
    corrupted.loc[corrupted.index[:n_bad], SEQ] = "X" * 110
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.FAIL


def test_empty_sequence_fails(mock_frame, schema, config):
    corrupted = mock_frame.copy()
    corrupted.loc[corrupted.index[0], SEQ] = ""
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.FAIL
    assert _measurement(result, "n_empty_sequences").value >= 1


def test_length_outliers_warn(mock_frame, schema, config):
    """A 40-aa or 400-aa "VHH" is a data problem, but it is recoverable by
    filtering, so it warns rather than failing."""
    corrupted = mock_frame.copy()
    n_bad = int(0.05 * len(corrupted))
    corrupted.loc[corrupted.index[:n_bad], SEQ] = "ACDEFGHIKL"
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.WARN
    assert _measurement(result, "fraction_length_outliers").value > 0


def test_duplicate_sequences_warn(mock_frame, schema, config):
    """The card calls the corpus unique, so a duplicate is a surprise worth
    reporting -- but deduplicating blindly could destroy real rows."""
    corrupted = mock_frame.copy()
    corrupted.loc[corrupted.index[1], SEQ] = corrupted.loc[corrupted.index[0], SEQ]
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.WARN
    assert _measurement(result, "n_duplicate_sequences").value == 1
    assert any("unique" in m for m in result.messages)


# ---------------------------------------------------------------------------
# Identifiers and clusters
# ---------------------------------------------------------------------------


def test_duplicate_onu_id_fails(mock_frame, schema, config):
    corrupted = mock_frame.copy()
    corrupted.loc[corrupted.index[1], ID] = corrupted.loc[corrupted.index[0], ID]
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.FAIL


def test_cluster_size_mismatch_warns(mock_frame, schema, config):
    """A mismatch is expected on a subset of the corpus (sizes were computed on
    the whole), so it warns -- but it must be visible."""
    corrupted = mock_frame.copy()
    corrupted.loc[corrupted.index[0], CLUSTER_SIZE] = 999
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.WARN
    assert _measurement(result, "n_cluster_size_mismatches").value >= 1


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_unexpected_label_value_fails(mock_frame, schema, config):
    """An unknown label means either the card's vocabulary is incomplete or
    our config is wrong; both need a human, so it fails."""
    corrupted = mock_frame.copy()
    corrupted[LABEL] = corrupted[LABEL].astype(object)
    corrupted.loc[corrupted.index[0], LABEL] = "maybe"
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.FAIL
    assert "maybe" in _measurement(result, "unexpected_label_values").value


def test_non_numeric_ie_score_warns(mock_frame, schema, config):
    corrupted = mock_frame.copy()
    corrupted[TARGET_IE] = corrupted[TARGET_IE].astype(object)
    corrupted.loc[corrupted.index[0], TARGET_IE] = "n/a"
    result, _ = _run(corrupted, schema, config)
    assert result.status is GateStatus.WARN
    assert _measurement(result, "n_target_ie_non_numeric").value == 1


def test_ie_score_range_is_reported(mock_frame, schema, config):
    """-500 is the documented negative-infinity substitute and must show up in
    the reported range rather than being silently clipped."""
    result, _ = _run(mock_frame, schema, config)
    low, _high = _measurement(result, "background_ie_min_max").value
    assert low == -500.0


# ---------------------------------------------------------------------------
# No sequences in the report
# ---------------------------------------------------------------------------


def test_report_contains_no_sequence_data(mock_frame, schema, config):
    """gates.json is committed, so G1's output must be aggregate-only."""
    result, _ = _run(mock_frame, schema, config)
    blob = str(result.as_dict())
    for sequence in mock_frame[SEQ].head(20):
        assert sequence not in blob
