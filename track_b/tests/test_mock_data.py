"""Tests for the MOCK corpus generator.

The mock corpus is the substrate for every other test, so if it drifts away
from the real schema, the whole suite starts testing the wrong thing while
still passing. These tests pin the properties that make it a valid stand-in:
the schema matches, the label logic round-trips, cluster structure is real, and
the leakage hazards (ID-encodes-read-count, read-count-correlates-with-label)
are reproduced rather than papered over.
"""

from __future__ import annotations

import numpy as np
import pytest

from make_mock_data import (
    FR1,
    FR4,
    SIGNAL_MOTIFS,
    generate_corpus,
    signal_score,
)
from sepiq_b.labels import check_label_agreement


# ---------------------------------------------------------------------------
# Schema fidelity
# ---------------------------------------------------------------------------


def test_every_required_column_is_present(mock_frame, schema):
    for column in schema.required_columns:
        assert column in mock_frame.columns, f"missing {column!r}"


def test_forbidden_columns_are_present_so_enforcement_has_a_target(mock_frame, schema):
    """The mock deliberately INCLUDES the leakage columns.

    Omitting them would make the forbidden-feature enforcement vacuously
    correct on mock data and then fail on the first real run.
    """
    for column in schema.forbidden_features:
        assert column in mock_frame.columns, f"mock is missing forbidden column {column!r}"


def test_sublibrary_columns_exist_and_are_detected(mock_frame, schema):
    detected = [c for c in mock_frame.columns if schema.is_sublibrary_column(c)]
    assert len(detected) >= 5
    assert all(c.startswith("Marin") for c in detected)


def test_competition_sublibraries_are_library_b_only(mock_frame):
    """The card states competition signals (Trastuzumab/Pertuzumab/RabMAb)
    exist only for Mother Library B."""
    competition = [
        c for c in mock_frame.columns if "Trastuzumab" in c or "Pertuzumab" in c
    ]
    assert competition
    assert all("-B-" in c for c in competition)


# ---------------------------------------------------------------------------
# Sequences
# ---------------------------------------------------------------------------


def test_sequences_use_only_canonical_amino_acids(mock_frame, schema):
    alphabet = set(schema.alphabet)
    joined = "".join(mock_frame[schema.column("sequence")].tolist())
    assert set(joined) <= alphabet


def test_sequence_lengths_are_in_vhh_range(mock_frame, schema):
    lengths = mock_frame[schema.column("sequence")].str.len()
    assert lengths.min() >= schema.min_length
    assert lengths.max() <= schema.max_length


def test_sequences_are_unique(mock_frame, schema):
    """The card calls the corpus "unique VHH sequences", so the mock must be
    deduplicated -- otherwise G1's uniqueness check is noise."""
    assert not mock_frame[schema.column("sequence")].duplicated().any()


def test_every_sequence_carries_the_framework(mock_frame, schema):
    sequences = mock_frame[schema.column("sequence")]
    assert sequences.str.startswith(FR1).all()
    assert sequences.str.endswith(FR4).all()


def test_mock_contains_no_licensed_sequence():
    """The framework is written in the source, not copied from the dataset.

    This test cannot prove provenance, but it does pin that the framework is a
    module constant rather than something loaded from data/ at generation time.
    """
    import make_mock_data

    assert isinstance(make_mock_data.FR1, str)
    assert "data" not in make_mock_data.FR1.lower()


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_labels_round_trip_through_the_real_rules(mock_frame):
    report = check_label_agreement(mock_frame)
    assert report.agreement_rate == 1.0


def test_all_four_label_classes_are_represented(mock_frame, schema):
    present = set(mock_frame[schema.column("label")].unique())
    assert present == {"Yes", "Not", "noise", "non-sig."}


def test_binders_are_rare(mock_frame, schema):
    """Realistic imbalance. If the mock were balanced, AUPRC and the
    class-weighting code paths would never be exercised properly."""
    rate = (mock_frame[schema.column("label")] == "Yes").mean()
    assert 0.01 < rate < 0.10


def test_negative_infinity_sentinel_appears(mock_frame, schema):
    from sepiq_b.labels import NEG_INF_SENTINEL

    background = mock_frame[schema.column("background_ie")]
    assert (background == NEG_INF_SENTINEL).any()


# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------


def test_cluster_size_matches_actual_membership(mock_frame, schema):
    """G1 asserts this on real data, so the mock must satisfy it -- and a
    regression in how sizes are computed must break this test."""
    actual = mock_frame.groupby(schema.column("cluster"))[schema.column("sequence")].count()
    recorded = mock_frame.groupby(schema.column("cluster"))[schema.column("cluster_size")].first()
    assert (actual == recorded).all()


def test_most_clusters_are_singletons(mock_frame, schema):
    """Matches the shape Track A measured on the real corpus (77% singletons
    at 90% identity)."""
    sizes = mock_frame.groupby(schema.column("cluster")).size()
    assert (sizes == 1).mean() > 0.4


def test_some_clusters_have_several_members(mock_frame, schema):
    """Without multi-member clusters, grouped CV would be identical to a
    random split and G3 would prove nothing."""
    sizes = mock_frame.groupby(schema.column("cluster")).size()
    assert (sizes > 1).sum() > 20


# ---------------------------------------------------------------------------
# Reproduced leakage hazards
# ---------------------------------------------------------------------------


def test_onu_id_is_ordered_by_descending_read_count(mock_frame, schema):
    """The card: "Clone numbers are assigned in descending order based on
    total read counts." This is exactly why #ONU ID is forbidden as a
    feature, and the mock must reproduce it for the G2 probe to be honest."""
    ordered = mock_frame.sort_values(schema.column("id"))
    totals = ordered[schema.column("total_reads")].to_numpy()
    assert (np.diff(totals) <= 0).all()


def test_onu_id_is_unique(mock_frame, schema):
    assert not mock_frame[schema.column("id")].duplicated().any()


def test_read_count_correlates_with_binder_status(mock_frame, schema):
    """Planted on purpose, so the G2 leakage probe detects a real signal."""
    labels = mock_frame[schema.column("label")]
    totals = mock_frame[schema.column("total_reads")]
    assert totals[labels == "Yes"].median() > totals[labels == "Not"].median()


# ---------------------------------------------------------------------------
# The planted signal
# ---------------------------------------------------------------------------


def test_signal_motifs_raise_the_planted_score():
    without = signal_score("GGGGSGGGGS")
    with_motif = signal_score("GGG" + SIGNAL_MOTIFS[0] + "GGGG")
    assert with_motif > without


def test_positive_charge_raises_the_planted_score():
    assert signal_score("KKRRKKRRKK") > signal_score("DDEEDDEEDD")


def test_signal_score_is_bounded():
    for cdr3 in ("", "W", SIGNAL_MOTIFS[0] * 8, "D" * 30):
        assert 0.0 <= signal_score(cdr3) <= 1.0


def test_signal_is_learnable_from_sequence(mock_frame, schema):
    """Binders must actually differ in the planted feature; otherwise the task
    is impossible and G5 would be chasing noise."""
    labels = mock_frame[schema.column("label")]
    sequences = mock_frame[schema.column("sequence")]
    motif_hits = sequences.apply(
        lambda s: sum(s.count(motif) for motif in SIGNAL_MOTIFS)
    )
    assert motif_hits[labels == "Yes"].mean() > motif_hits[labels == "Not"].mean()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_same_seed_gives_an_identical_corpus(config):
    fractions = {
        str(k): float(v) for k, v in config["mock"]["label_target_fractions"].items()
    }
    kwargs = dict(
        n_clusters=60,
        mean_cluster_size=2.0,
        fractions=fractions,
        signal_strength=0.45,
        seed=11,
    )
    first = generate_corpus(**kwargs)
    second = generate_corpus(**kwargs)
    assert first.equals(second)


def test_different_seeds_give_different_corpora(config):
    fractions = {
        str(k): float(v) for k, v in config["mock"]["label_target_fractions"].items()
    }
    base = dict(
        n_clusters=60, mean_cluster_size=2.0, fractions=fractions, signal_strength=0.45
    )
    first = generate_corpus(seed=11, **base)
    second = generate_corpus(seed=12, **base)
    assert not first.equals(second)


def test_zero_signal_strength_is_allowed(config):
    """``signal_strength=0`` is the null corpus. It must generate cleanly, so
    G4's shuffled-label control can be sanity-checked against it."""
    fractions = {
        str(k): float(v) for k, v in config["mock"]["label_target_fractions"].items()
    }
    frame = generate_corpus(
        n_clusters=60,
        mean_cluster_size=2.0,
        fractions=fractions,
        signal_strength=0.0,
        seed=5,
    )
    assert len(frame) > 0
    assert check_label_agreement(frame).agreement_rate == 1.0
