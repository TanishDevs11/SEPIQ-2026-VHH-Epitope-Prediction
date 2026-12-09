"""Tests for single-linkage identity grouping.

The property that matters is **exactness**: the three cheap bounds in
``linkage.py`` must be necessary conditions, so that the components they
produce are identical to those a brute-force all-pairs comparison would give.
Two real bugs were shipped before this file existed, and both were of exactly
that kind -- a bound that looked right, discarded real edges, and produced a
split that reported itself leak-free while leaking:

1. ``difflib.SequenceMatcher.ratio`` is asymmetric, so a pair sat above the
   threshold in one argument order and below it in the other.
2. The dipeptide bound assumed every gap between matching blocks costs a
   skipped character in *both* sequences. ``difflib`` only collapses blocks
   adjacent in both, so a gap costs a skip in one *or* the other, and the
   bound was far too aggressive.

A "returns some components" test would have passed in both cases. The
brute-force equivalence test below fails in both.
"""

from __future__ import annotations

import numpy as np
import pytest

from sepiq_b.linkage import (
    component_size_report,
    single_linkage_components,
)
from sepiq_b.splits import true_identity

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def brute_force_components(sequences, threshold):
    """Reference implementation: every pair, no filters, no shortcuts."""
    n = len(sequences)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if true_identity(sequences[i], sequences[j]) >= threshold:
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def relabel_canonically(labels):
    """Component ids are arbitrary; compare the partitions, not the numbers."""
    labels = np.asarray(labels)
    first_seen: dict[int, int] = {}
    out = np.empty(len(labels), dtype=np.int64)
    for i, value in enumerate(labels.tolist()):
        if value not in first_seen:
            first_seen[value] = len(first_seen)
        out[i] = first_seen[value]
    return out


def mutate(sequence: str, n_substitutions: int, rng) -> str:
    chars = list(sequence)
    positions = rng.choice(len(chars), size=n_substitutions, replace=False)
    for pos in positions:
        current = chars[pos]
        choices = [c for c in ALPHABET if c != current]
        chars[pos] = choices[int(rng.integers(len(choices)))]
    return "".join(chars)


# ---------------------------------------------------------------------------
# Exactness -- the property the bounds exist to preserve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_matches_brute_force_on_mixed_length_corpus(seed):
    """The filtered implementation and all-pairs must agree exactly.

    The corpus is built to contain the hard cases on purpose: near-duplicates
    that differ by a handful of substitutions, near-duplicates that also differ
    in *length* (which is the path through ``SequenceMatcher`` and the three
    bounds), and unrelated sequences.
    """
    rng = np.random.default_rng(seed)
    founders = [
        "".join(ALPHABET[i] for i in rng.integers(0, 20, size=120))
        for _ in range(8)
    ]
    sequences: list[str] = []
    for founder in founders:
        sequences.append(founder)
        # same length, a few substitutions: above threshold
        sequences.append(mutate(founder, 4, rng))
        # same length, many substitutions: below threshold
        sequences.append(mutate(founder, 30, rng))
        # different length, small edit: the SequenceMatcher path
        sequences.append(mutate(founder, 3, rng) + ALPHABET[int(rng.integers(20))] * 2)
        sequences.append(mutate(founder, 2, rng)[:-3])
        # different length, large edit
        sequences.append(mutate(founder, 25, rng)[:-8])

    expected = relabel_canonically(brute_force_components(sequences, 0.93))
    actual = relabel_canonically(single_linkage_components(sequences, 0.93).labels)
    assert np.array_equal(expected, actual), (
        "filtered linkage disagrees with brute force; one of the three bounds "
        "is not a necessary condition and is discarding real edges"
    )


@pytest.mark.parametrize("threshold", [0.80, 0.90, 0.93, 0.97])
def test_matches_brute_force_across_thresholds(threshold):
    """The bounds are parameterised by the threshold, so vary it."""
    rng = np.random.default_rng(17)
    founders = [
        "".join(ALPHABET[i] for i in rng.integers(0, 20, size=100)) for _ in range(5)
    ]
    sequences: list[str] = []
    for founder in founders:
        sequences.append(founder)
        for n_sub in (1, 5, 10, 18):
            sequences.append(mutate(founder, n_sub, rng))
            sequences.append(mutate(founder, n_sub, rng)[: 100 - n_sub // 3])

    expected = relabel_canonically(brute_force_components(sequences, threshold))
    actual = relabel_canonically(
        single_linkage_components(sequences, threshold).labels
    )
    assert np.array_equal(expected, actual)


def hard_unequal_length_pairs(rng, threshold=0.93, wanted=12):
    """Pairs in the regime where a loose bound actually loses edges.

    Found empirically: the dangerous pairs are *not* "two near-identical
    sequences of different length" -- those share so many dipeptides that even
    a far-too-aggressive bound keeps them. The dangerous ones sit just above
    the threshold with the differences **scattered**, so ``difflib`` returns
    many short matching blocks and the shared-dipeptide count falls close to
    its lower limit: 7-9 substitutions spread across the sequence plus a short
    indel in the middle. The real corpus's 11 leaked pairs looked exactly like
    this (identity 0.930-0.936).
    """
    pairs: list[tuple[str, str]] = []
    guard = 0
    while len(pairs) < wanted and guard < 20_000:
        guard += 1
        length = int(rng.integers(110, 145))
        base = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=length))
        other = mutate(base, int(rng.integers(7, 10)), rng)
        cut = length // 2
        mode = guard % 3
        if mode == 0:
            other = other[:cut] + ALPHABET[int(rng.integers(20))] + other[cut:]
        elif mode == 1:
            other = other[: cut - 1] + other[cut:]
        else:
            other = other[:cut] + ALPHABET[int(rng.integers(20))] * 2 + other[cut:]
        if len(other) == len(base):
            continue
        if true_identity(base, other) < threshold:
            continue
        pairs.append((base, other))
    assert len(pairs) == wanted, "could not build the adversarial fixture"
    return pairs


def test_scattered_unequal_length_near_duplicates_are_all_linked():
    """Regression: the dipeptide bound once discarded this whole class of pair.

    Each pair here clears the threshold under ``true_identity``, so single
    linkage must put the two members in one component -- every time, not
    mostly. Before the bound was corrected this test fails on roughly half the
    pairs, which is precisely the failure that let 11 validation rows keep a
    near-identical training neighbour in a split advertised as leak-free.
    """
    rng = np.random.default_rng(3)
    pairs = hard_unequal_length_pairs(rng, wanted=12)
    for index, (base, other) in enumerate(pairs):
        result = single_linkage_components([base, other], 0.93)
        assert result.n_components == 1, (
            f"pair {index} has identity {true_identity(base, other):.4f} >= 0.93 "
            "but was not linked; a prefilter bound is not a necessary condition"
        )


def test_matches_brute_force_on_adversarial_pairs():
    """Brute-force equivalence on the hard regime, as one corpus.

    The generic mixed-length corpus above is not sufficient on its own: a
    too-aggressive dipeptide bound passes it, because its near-duplicates
    differ by only a few *clustered* edits. This corpus is built from the
    scattered-edit pairs that sit near the threshold, which is where a loose
    bound shows.
    """
    rng = np.random.default_rng(101)
    sequences: list[str] = []
    for base, other in hard_unequal_length_pairs(rng, wanted=10):
        sequences.extend([base, other])

    expected = relabel_canonically(brute_force_components(sequences, 0.93))
    actual = relabel_canonically(single_linkage_components(sequences, 0.93).labels)
    assert np.array_equal(expected, actual)


def test_identity_is_symmetric():
    """An asymmetric identity is not an identity.

    ``SequenceMatcher.ratio`` is asymmetric for most unequal-length pairs; the
    symmetrisation in ``true_identity`` is what makes a single-linkage split
    well defined at all.
    """
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(200):
        a = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=int(rng.integers(90, 140))))
        b = mutate(a, 5, rng)[: len(a) - int(rng.integers(1, 8))]
        if len(a) == len(b):
            continue
        checked += 1
        assert true_identity(a, b) == true_identity(b, a)
    assert checked > 50, "fixture produced too few unequal-length pairs to be a test"


# ---------------------------------------------------------------------------
# Transitivity, and the chaining risk it brings
# ---------------------------------------------------------------------------


def test_single_linkage_chains_transitively():
    """A~B and B~C must merge A and C even when A and C are far apart.

    This is the defining property -- it is what makes the near-duplicate rate
    zero by construction -- and simultaneously the risk, which is why
    ``component_size_report`` exists and is read before the groups are used.
    """
    rng = np.random.default_rng(5)
    a = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=200))
    b = mutate(a, 12, rng)
    c = mutate(b, 12, rng)
    assert true_identity(a, b) >= 0.93
    assert true_identity(b, c) >= 0.93
    assert true_identity(a, c) < 0.93, "fixture does not exercise chaining"

    result = single_linkage_components([a, b, c], 0.93)
    assert result.n_components == 1


def test_identical_sequences_collapse():
    rng = np.random.default_rng(9)
    base = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=110))
    result = single_linkage_components([base] * 4, 0.93)
    assert result.n_components == 1
    assert result.component_sizes.tolist() == [4]
    assert result.giant_component_fraction == 1.0


def test_unrelated_sequences_stay_apart():
    rng = np.random.default_rng(13)
    sequences = [
        "".join(ALPHABET[i] for i in rng.integers(0, 20, size=130)) for _ in range(12)
    ]
    result = single_linkage_components(sequences, 0.93)
    assert result.n_components == 12
    assert result.n_edges == 0


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def test_component_size_report_surfaces_the_giant_fraction():
    rng = np.random.default_rng(21)
    founder = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=120))
    family = [founder] + [mutate(founder, 3, rng) for _ in range(9)]
    loners = [
        "".join(ALPHABET[i] for i in rng.integers(0, 20, size=120)) for _ in range(10)
    ]
    result = single_linkage_components(family + loners, 0.93)
    report = component_size_report(result)

    assert report["giant_component_size"] == 10
    assert report["giant_component_fraction"] == pytest.approx(0.5)
    assert report["n_singletons"] == 10
    assert sum(report["size_histogram_components_per_bucket"].values()) == (
        report["n_components"]
    )


def test_empty_input_is_handled():
    result = single_linkage_components([], 0.93)
    assert result.n_components == 0
    assert result.giant_component_fraction == 0.0
    assert component_size_report(result) == {"empty": True}


def test_labels_are_ordered_by_descending_size():
    rng = np.random.default_rng(31)
    big_founder = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=120))
    small_founder = "".join(ALPHABET[i] for i in rng.integers(0, 20, size=120))
    sequences = (
        [big_founder] + [mutate(big_founder, 2, rng) for _ in range(5)]
        + [small_founder] + [mutate(small_founder, 2, rng) for _ in range(2)]
    )
    result = single_linkage_components(sequences, 0.93)
    sizes = result.component_sizes.tolist()
    assert sizes == sorted(sizes, reverse=True)
    assert result.labels[0] == 0  # the first sequence is in the largest component
