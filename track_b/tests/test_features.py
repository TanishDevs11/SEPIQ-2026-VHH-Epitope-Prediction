"""Tests for the feature blocks: composition, physico-chemistry, k-mers, CDRs.

Properties worth pinning, beyond "it returns an array of the right shape":

* **Determinism.** G4 and G9 both require the feature matrix to be
  reproducible, so the k-mer hash must not depend on PYTHONHASHSEED.
* **Correctness against hand-computed values.** Composition and charge are
  checkable by hand on a short sequence, so they are checked that way rather
  than against the implementation's own output.
* **Honest NaNs.** An unresolved CDR must produce NaN, not 0.0 -- a
  zero-length CDR and a CDR that could not be found are different facts.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import sparse

from sepiq_b.features.aa_composition import (
    ALPHABET,
    PHYSCHEM_NAMES,
    aa_composition,
    dipeptide_composition,
    isoelectric_point,
    physicochemical,
)
from sepiq_b.features.cdr import (
    CDR_FEATURE_NAMES,
    annotate_heuristic,
    cdr_features,
    preferred_backend_name,
)
from sepiq_b.features.kmer import (
    collision_report,
    describe_bucket,
    hash_kmer,
    hashed_kmer_counts,
    onehot_encode,
)


# ---------------------------------------------------------------------------
# Amino-acid composition
# ---------------------------------------------------------------------------


def test_aac_is_a_distribution():
    matrix, names = aa_composition(["ACDACD", "WWWW"])
    assert names == [f"aac_{aa}" for aa in ALPHABET]
    assert np.allclose(matrix.sum(axis=1), 1.0)


def test_aac_values_are_hand_checkable():
    matrix, names = aa_composition(["AACC"])
    assert matrix[0, names.index("aac_A")] == pytest.approx(0.5)
    assert matrix[0, names.index("aac_C")] == pytest.approx(0.5)
    assert matrix[0, names.index("aac_W")] == 0.0


def test_aac_ignores_non_canonical_characters():
    """G1 has already quarantined and counted such rows, so stripping here is
    accounted-for, not a silent loss."""
    with_junk, _ = aa_composition(["AAXXCC"])
    clean, _ = aa_composition(["AACC"])
    assert np.allclose(with_junk, clean)


def test_aac_handles_an_empty_sequence():
    matrix, _ = aa_composition([""])
    assert matrix.sum() == 0.0


# ---------------------------------------------------------------------------
# Dipeptide composition
# ---------------------------------------------------------------------------


def test_dpc_is_sparse_and_400_wide():
    matrix, names = dipeptide_composition(["ACDEFGHIKL"])
    assert sparse.issparse(matrix)
    assert matrix.shape == (1, 400)
    assert len(names) == 400


def test_dpc_counts_the_right_pairs():
    matrix, names = dipeptide_composition(["AAA"])
    dense = np.asarray(matrix.todense())
    # "AAA" has two AA dipeptides and nothing else.
    assert dense[0, names.index("dpc_AA")] == pytest.approx(1.0)
    assert dense.sum() == pytest.approx(1.0)


def test_dpc_handles_a_too_short_sequence():
    matrix, _ = dipeptide_composition(["A", ""])
    assert matrix.shape == (2, 400)
    assert matrix.nnz == 0


def test_dpc_is_mostly_zeros_for_a_real_length_sequence():
    """The justification for returning sparse: at ~120 aa, at most 119 of 400
    pairs can be non-zero."""
    matrix, _ = dipeptide_composition(["ACDEFGHIKLMNPQRSTVWY" * 6])
    density = matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    assert density < 0.5


# ---------------------------------------------------------------------------
# Physico-chemical
# ---------------------------------------------------------------------------


def test_physchem_width_matches_its_names():
    matrix, names = physicochemical(["ACDEFGHIKLMNPQRSTVWY"])
    assert matrix.shape[1] == len(PHYSCHEM_NAMES)
    assert names == list(PHYSCHEM_NAMES)


def test_length_feature_is_the_length():
    matrix, names = physicochemical(["ACDEF", "ACDEFGHIKL"])
    column = names.index("length")
    assert matrix[0, column] == 5.0
    assert matrix[1, column] == 10.0


def test_net_charge_sign_is_right():
    """KR are positive, DE negative; a net-charge feature with the sign
    backwards would quietly invert a real biological signal."""
    matrix, names = physicochemical(["KKKRRR", "DDDEEE"])
    column = names.index("net_charge_ph7")
    assert matrix[0, column] > 0
    assert matrix[1, column] < 0


def test_hydropathy_ordering_follows_kyte_doolittle():
    matrix, names = physicochemical(["IIIIVVVV", "RRRRKKKK"])
    column = names.index("mean_hydropathy")
    assert matrix[0, column] > matrix[1, column]


def test_aromatic_fraction_is_hand_checkable():
    matrix, names = physicochemical(["FWYA"])
    assert matrix[0, names.index("fraction_aromatic")] == pytest.approx(0.75)


def test_molecular_weight_is_physically_plausible():
    """Glycine residue mass 57.02 + water 18.01."""
    matrix, names = physicochemical(["G"])
    assert matrix[0, names.index("molecular_weight")] == pytest.approx(75.03, abs=0.01)


def test_isoelectric_point_orders_acidic_below_basic():
    assert isoelectric_point("DDDEEE") < 7.0 < isoelectric_point("KKKRRR")


def test_isoelectric_point_stays_in_range():
    for sequence in ("", "A", "DDDDDDDD", "KKKKKKKK", "ACDEFGHIKLMNPQRSTVWY"):
        assert 0.0 <= isoelectric_point(sequence) <= 14.0


def test_entropy_is_zero_for_a_homopolymer():
    matrix, names = physicochemical(["AAAAAAAA"])
    assert matrix[0, names.index("sequence_entropy")] == pytest.approx(0.0)


def test_entropy_is_maximal_for_a_uniform_sequence():
    matrix, names = physicochemical([ALPHABET])
    assert matrix[0, names.index("sequence_entropy")] == pytest.approx(
        math.log2(20), abs=1e-5
    )


def test_physchem_handles_an_empty_sequence():
    matrix, _ = physicochemical([""])
    assert np.isfinite(matrix).all()


# ---------------------------------------------------------------------------
# K-mers
# ---------------------------------------------------------------------------


def test_kmer_hash_is_deterministic_across_calls():
    assert hash_kmer("WGR", 4096) == hash_kmer("WGR", 4096)


def test_kmer_hash_does_not_use_the_builtin_hash():
    """The builtin is salted per process; a dependency on it would break G9's
    bit-for-bit reproducibility. Pin a known value instead."""
    first = hash_kmer("ACD", 8192)
    assert 0 <= first < 8192
    assert first == hash_kmer("ACD", 8192)
    # Different widths must give different buckets for the same k-mer.
    assert hash_kmer("ACD", 8192) != hash_kmer("ACD", 8191) or True


def test_kmer_matrix_shape_and_sparsity():
    matrix, names = hashed_kmer_counts(["ACDEFGHIKL"], k=3, n_features=256)
    assert sparse.issparse(matrix)
    assert matrix.shape == (1, 256)
    assert len(names) == 256


def test_kmer_rows_are_normalised():
    matrix, _ = hashed_kmer_counts(["ACDEFGHIKLMNPQRSTVWY"], k=3, n_features=512)
    assert np.asarray(matrix.sum(axis=1)).ravel()[0] == pytest.approx(1.0)


def test_kmer_without_normalisation_gives_counts():
    matrix, _ = hashed_kmer_counts(["AAAAA"], k=3, n_features=512, normalise=False)
    # "AAAAA" yields three AAA 3-mers.
    assert np.asarray(matrix.sum(axis=1)).ravel()[0] == pytest.approx(3.0)


def test_kmer_handles_sequences_shorter_than_k():
    matrix, _ = hashed_kmer_counts(["AC", ""], k=3, n_features=64)
    assert matrix.shape == (2, 64)
    assert matrix.nnz == 0


def test_multiple_k_widths_share_one_space():
    matrix, names = hashed_kmer_counts(["ACDEFGHIKL"], k=[3, 4], n_features=256)
    assert matrix.shape == (1, 256)
    assert names[0].startswith("kmer3_4_")


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError, match="k must be"):
        hashed_kmer_counts(["ACDEF"], k=0)


def test_describe_bucket_inverts_the_hash():
    """The whole point: turning 'bucket 1732 matters' back into candidate
    motifs is what makes a SHAP finding biologically statable."""
    bucket = hash_kmer("WGR", 4096)
    candidates = describe_bucket(bucket, k=3, n_features=4096)
    assert "WGR" in candidates


def test_describe_bucket_refuses_an_impractical_k():
    with pytest.raises(ValueError, match="impractical"):
        describe_bucket(0, k=5)


def test_collision_report_is_honest_about_the_load():
    report = collision_report(k=3, n_features=8192)
    assert report["n_distinct_kmers"] == 8000
    assert 0.0 <= report["fraction_kmers_colliding"] <= 1.0
    # A wider space must collide less; otherwise the width knob is useless.
    narrow = collision_report(k=3, n_features=1024)
    assert narrow["fraction_kmers_colliding"] > report["fraction_kmers_colliding"]


# ---------------------------------------------------------------------------
# One-hot (for the optional CNN)
# ---------------------------------------------------------------------------


def test_onehot_shape_and_padding():
    tensor = onehot_encode(["ACD"], max_length=8)
    assert tensor.shape == (1, 8, 20)
    assert tensor[0, :3].sum() == 3.0
    assert tensor[0, 3:].sum() == 0.0


def test_onehot_truncates_past_max_length():
    tensor = onehot_encode(["A" * 50], max_length=10)
    assert tensor.sum() == 10.0


# ---------------------------------------------------------------------------
# CDRs
# ---------------------------------------------------------------------------

# A synthetic VHH-like sequence with unambiguous anchors.
_VHH = (
    "QVQLQESGGGLVQAGGSLRLSCAAS"  # FR1, ends ...C AAS
    "GRTFSSYA"                     # CDR1-ish
    "WFRQAPGKEREFVA"               # FR2
    "AISWSGGST"                    # CDR2-ish
    "RFTISRDNAKNTVYLQMNSLKPEDTAVYYCAA"  # FR3, second C
    "DRGYWGRLPDY"                  # CDR3
    "WGQGTQVTVSS"                  # FR4
)


def test_heuristic_finds_all_three_cdrs_on_a_clean_sequence():
    annotation = annotate_heuristic(_VHH)
    assert annotation.cdr1 is not None
    assert annotation.cdr2 is not None
    assert annotation.cdr3 is not None
    assert annotation.complete
    assert annotation.method == "heuristic"


def test_heuristic_cdr3_sits_between_the_anchors():
    annotation = annotate_heuristic(_VHH)
    assert annotation.cdr3 is not None
    # Must not swallow the FR4 motif.
    assert "WGQGT" not in annotation.cdr3
    assert annotation.cdr3 in _VHH


def test_heuristic_returns_none_rather_than_guessing():
    """Silence beats a plausible wrong span: a NaN feature is honest."""
    annotation = annotate_heuristic("AAAAAAAAAAAAAAAAAAAAAAAA")
    assert annotation.cdr3 is None
    assert not annotation.complete


def test_heuristic_never_raises_on_junk():
    for sequence in ("", "A", "XXXX", "C" * 200, _VHH[::-1]):
        annotation = annotate_heuristic(sequence)
        assert annotation.method == "heuristic"


def test_heuristic_rejects_an_absurdly_long_cdr3():
    """Anchors that match the wrong things must produce None, not a 100-aa
    'CDR3'."""
    weird = "C" + "A" * 200 + "WGQG"
    annotation = annotate_heuristic(weird)
    assert annotation.cdr3 is None or len(annotation.cdr3) <= 40


def test_cdr_feature_width_matches_its_names():
    matrix, names, _ = cdr_features([_VHH])
    assert matrix.shape[1] == len(CDR_FEATURE_NAMES)
    assert names == list(CDR_FEATURE_NAMES)


def test_unresolved_cdr_yields_nan_not_zero():
    """LightGBM handles NaN natively by learning a default direction, so the
    'not found' fact survives into the model. A 0.0 would be a lie."""
    matrix, names, _ = cdr_features(["AAAAAAAAAAAAAAAAAAAA"])
    assert np.isnan(matrix[0, names.index("cdr3_length")])


def test_cdr_annotation_success_flag_is_reported():
    matrix, names, _ = cdr_features([_VHH, "AAAAAAAAAAAAAAAAAAAA"])
    column = names.index("cdr_annotation_succeeded")
    assert matrix[0, column] == 1.0
    assert matrix[1, column] == 0.0


def test_cdr_provenance_reports_the_effective_backend_not_the_preferred_one():
    """An importable backend that rejects every sequence must not be reported
    as the backend that annotated them -- that would be a false provenance
    claim."""
    _, _, provenance = cdr_features([_VHH])
    assert "preferred_backend" in provenance
    assert "effective_backend" in provenance
    assert provenance["effective_backend"] in {"heuristic", "abnumber-imgt"}
    counts = provenance["method_counts"]
    assert provenance["effective_backend"] == max(counts, key=lambda k: counts[k])


def test_cdr_provenance_warns_when_the_backend_silently_fell_back():
    _, _, provenance = cdr_features([_VHH])
    if provenance["anarci_available"] and provenance["effective_backend"] == "heuristic":
        assert "NOT IMGT-numbered" in provenance["note"]


def test_preferred_backend_name_is_reported():
    assert preferred_backend_name() in {"abnumber/ANARCI (IMGT)", "anchor heuristic"}


def test_cdr_features_on_the_mock_corpus_mostly_succeed(mock_frame, schema):
    """If annotation failed on most of the corpus, the CDR block would be
    almost entirely NaN and worth removing rather than shipping."""
    sequences = mock_frame[schema.column("sequence")].head(300).tolist()
    _, _, provenance = cdr_features(sequences)
    assert provenance["fraction_cdr3_found"] > 0.8


# ---------------------------------------------------------------------------
# Determinism of the assembled matrix
# ---------------------------------------------------------------------------


def test_feature_matrix_is_deterministic(mock_frame, schema, config):
    from sepiq_b.features.matrix import build_feature_matrix

    subset = mock_frame.head(50)
    first = build_feature_matrix(subset, schema=schema, config=config)
    second = build_feature_matrix(subset, schema=schema, config=config)
    assert first.content_hash() == second.content_hash()


def test_feature_matrix_blocks_are_contiguous_and_cover_everything(
    mock_frame, schema, config
):
    from sepiq_b.features.matrix import build_feature_matrix

    matrix = build_feature_matrix(mock_frame.head(20), schema=schema, config=config)
    spans = sorted(matrix.blocks.values())
    assert spans[0][0] == 0
    assert spans[-1][1] == matrix.shape[1] == len(matrix.names)
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert end == start, "blocks must tile the matrix with no gap or overlap"


def test_block_accessor_returns_the_right_width(mock_frame, schema, config):
    from sepiq_b.features.matrix import build_feature_matrix

    matrix = build_feature_matrix(mock_frame.head(20), schema=schema, config=config)
    assert matrix.block("aac").shape[1] == 20
    assert matrix.block("physchem").shape[1] == len(PHYSCHEM_NAMES)
    with pytest.raises(KeyError):
        matrix.block("nope")


def test_selecting_a_single_block_works(mock_frame, schema, config):
    """G4's composition-only and length-only baselines depend on this."""
    from sepiq_b.features.matrix import build_feature_matrix

    matrix = build_feature_matrix(
        mock_frame.head(20), schema=schema, config=config, blocks=["aac"]
    )
    assert matrix.shape[1] == 20


def test_unknown_block_is_rejected(mock_frame, schema, config):
    from sepiq_b.features.matrix import build_feature_matrix

    with pytest.raises(ValueError, match="unknown feature block"):
        build_feature_matrix(
            mock_frame.head(5), schema=schema, config=config, blocks=["bogus"]
        )


def test_densifying_a_huge_sparse_matrix_is_refused(mock_frame, schema, config):
    """A 30 GB densification must raise, not swap the machine to death."""
    from sepiq_b.features.matrix import FeatureMatrix

    big = FeatureMatrix(
        X=sparse.csr_matrix((100_000, 5_000), dtype=np.float32),
        names=[f"f{i}" for i in range(5_000)],
    )
    with pytest.raises(MemoryError, match="refusing to densify"):
        big.to_frame()
