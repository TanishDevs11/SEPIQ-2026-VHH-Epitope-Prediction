"""Tests for the pure CDR-feature helper functions (src/cdr_features.py).

These deliberately avoid anything that touches ANARCI/WSL - they exercise
the feature-computation logic against synthetic numbered residues, so they
run in any environment (including CI without the WSL bridge configured).
"""

from src.cdr_features import (
    _cdr3_composition,
    _physicochemical_aggregates,
    cdr3_kmer_features,
    extra_cysteine_features,
    hallmark_one_hot,
    top_cdr3_kmers,
)


def test_physicochemical_aggregates_empty_sequence_is_zero():
    result = _physicochemical_aggregates("", "cdr1")
    assert result == {
        "cdr1_net_charge_ph7_4": 0.0,
        "cdr1_gravy": 0.0,
        "cdr1_aromaticity": 0.0,
        "cdr1_fraction_aromatic": 0.0,
        "cdr1_fraction_charged": 0.0,
    }


def test_physicochemical_aggregates_fraction_charged_and_aromatic():
    # D (charged), F (aromatic), A (neither), K (charged), W (aromatic)
    result = _physicochemical_aggregates("DFAKW", "cdr3")
    assert result["cdr3_fraction_charged"] == 2 / 5
    assert result["cdr3_fraction_aromatic"] == 2 / 5


def test_cdr3_composition_sums_to_one_for_nonempty_sequence():
    composition = _cdr3_composition("AAADDD")
    assert composition["cdr3_aa_A_frequency"] == 0.5
    assert composition["cdr3_aa_D_frequency"] == 0.5
    assert sum(composition.values()) == 1.0


def test_cdr3_composition_empty_sequence_is_all_zero():
    composition = _cdr3_composition("")
    assert all(value == 0.0 for value in composition.values())


def test_hallmark_one_hot_known_category():
    encoded = hallmark_one_hot({37: "Y", 44: "Q", 45: "A", 47: "G"})
    assert encoded["hallmark_37_Y"] == 1
    assert encoded["hallmark_37_N"] == 0
    assert encoded["hallmark_37_other"] == 0
    assert encoded["hallmark_47_G"] == 1


def test_hallmark_one_hot_unseen_residue_goes_to_other():
    encoded = hallmark_one_hot({37: "W", 44: "Q", 45: "A", 47: "G"})
    assert encoded["hallmark_37_other"] == 1
    assert all(
        encoded[f"hallmark_37_{category}"] == 0
        for category in ("Y", "N", "S", "F", "D")
    )


def test_hallmark_one_hot_missing_position_is_all_zero_not_other():
    encoded = hallmark_one_hot({})
    assert encoded["hallmark_37_other"] == 0
    assert sum(encoded[key] for key in encoded if key.startswith("hallmark_37")) == 0


def test_extra_cysteine_features_canonical_pair_no_extra():
    pairs = [(1, "C"), (2, "A"), (104, "C")]
    regions = {"CDR1": "A", "CDR2": "", "CDR3": ""}
    result = extra_cysteine_features(pairs, regions)
    assert result["total_cysteine_count"] == 2
    assert result["extra_cysteine_count"] == 0
    assert result["has_extra_disulfide_candidate"] == 0


def test_extra_cysteine_features_detects_extra_pair():
    pairs = [(1, "C"), (30, "C"), (104, "C"), (110, "C")]
    regions = {"CDR1": "C", "CDR2": "", "CDR3": "C"}
    result = extra_cysteine_features(pairs, regions)
    assert result["total_cysteine_count"] == 4
    assert result["extra_cysteine_count"] == 2
    assert result["cdr_cysteine_count"] == 2
    assert result["has_extra_disulfide_candidate"] == 1


def test_top_cdr3_kmers_ranks_by_frequency():
    sequences = ["AAAA", "AAAB", "CCCC"]
    top = top_cdr3_kmers(sequences, top_n=2, k=3)
    assert top[0] == "AAA"


def test_cdr3_kmer_features_counts_occurrences():
    vocabulary = ["AAA", "CCC"]
    features = cdr3_kmer_features("AAAAA", vocabulary, k=3)
    assert features["cdr3_kmer_AAA"] == 3
    assert features["cdr3_kmer_CCC"] == 0


def test_cdr3_kmer_features_short_sequence_is_zero():
    vocabulary = ["AAA"]
    features = cdr3_kmer_features("AA", vocabulary, k=3)
    assert features["cdr3_kmer_AAA"] == 0
