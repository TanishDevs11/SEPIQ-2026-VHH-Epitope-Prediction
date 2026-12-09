"""Single-linkage grouping at an identity threshold — the split the released
cluster ids do not give you.

Why this module exists
----------------------

The corpus ships a ``Cluster`` column built by greedy centroid clustering
(USEARCH-style) at 93% identity. Grouping folds by that column guarantees that
no *cluster* spans the train/validation line. It does **not** guarantee that
two sequences in different clusters are dissimilar, because greedy centroid
assignment is not transitive: A and B can each sit below 93% identity to their
own centroids while being above 93% identity to each other. Measured on the
labelled corpus on 2026-12-09, 46.2% of validation rows had a training
neighbour at >=93% true identity under exactly that split.

Single linkage fixes the *definition*: put A and B in the same group whenever
``identity(A, B) >= threshold``, then take connected components. By
construction, no pair above the threshold can straddle a fold boundary, so the
near-duplicate rate of the resulting split is zero at that threshold — not
"low", but zero, as an identity rather than an empirical result.

The price is that single linkage chains: A~B and B~C merge A and C even when
``identity(A, C)`` is far below the threshold. On a redundant antibody corpus
that can collapse most of the data into one giant component, which destroys the
split in the opposite direction. That is a real outcome, not a bug, so
:func:`component_size_report` exists to be read *before* the grouping is used,
and :func:`giant_component_fraction` is the number to judge it by.

Identity
--------

The same definition the near-duplicate audit uses,
:func:`sepiq_b.splits.true_identity`: ungapped position-wise identity when the
two lengths match, and ``difflib.SequenceMatcher`` ratio when they do not. The
split and the measurement of the split therefore agree by construction; if the
definition changed in one place and not the other, a split could report itself
clean while leaking.

Cost
----

Exhaustive pairwise comparison of 19,367 sequences is 187.5M pairs, which is
too slow to evaluate directly with ``SequenceMatcher``. No external clustering
tool (vsearch, MMseqs2, USEARCH, CD-HIT) is installed on this machine, so the
work is done here in two parts:

* **Equal-length pairs** are solved *exactly and exhaustively* by one-hot
  matrix multiplication within each length group. ``H @ H.T`` counts matching
  positions directly, so there is no filter and nothing to miss. This covers
  13.9M of the 187.5M pairs.
* **Unequal-length pairs** are reduced by three bounds, each a proven
  *necessary* condition for ``ratio >= t`` (so a pair they reject cannot have
  been a hit), and the survivors are then scored exactly:

  1. **Length ratio.** ``ratio = 2M/(la+lb) <= 2*min/(la+lb)``, so
     ``ratio >= t`` requires ``max <= min * (2/t - 1)``.
  2. **Composition.** Matched characters of amino acid ``a`` cannot exceed
     ``min(count_A(a), count_B(a))``, so
     ``sum_a min(cA, cB) >= M >= t*(la+lb)/2``. Since
     ``sum_a min(cA, cB) = (la + lb - ||cA - cB||_1)/2``, the condition is
     ``||cA - cB||_1 <= (1 - t)(la + lb)``.
  3. **Dipeptide.** ``SequenceMatcher``'s matching blocks are exact common
     substrings, so the shared dipeptide multiset is large whenever ``M`` is.
     See :func:`_dipeptide_ok` for the derivation of
     ``shared >= t*(la + lb) - min(la, lb) - 1``.

  Measured on the labelled corpus: ~6.1M unequal-length pairs survive (1) and
  (2); ~614k survive (3). Those are scored exactly.

Note that ``true_identity`` is the *symmetrised* ``SequenceMatcher`` ratio --
the maximum over both argument orders. The raw ratio is asymmetric for 70% of
this corpus's unequal-length pairs, which is enough to let a pair sit above the
threshold in one direction and below it in the other, and therefore enough to
break the leak-free guarantee this module exists to provide. All three bounds
above are order-independent, so they remain necessary conditions for the
symmetrised definition.

Union-find over the surviving edges yields the components.

No sequence leaves this module. Callers receive integer component labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import numpy as np

from .splits import true_identity

# Comparison is done in blocks so peak memory stays flat regardless of corpus
# size. 512 rows x 19,367 columns of int32 is ~40 MB.
BLOCK_ROWS = 512

# Dipeptide L1 distances are gathered for at most this many pairs at a time:
# 200,000 x 400 int32 is ~320 MB of transient gather.
PAIR_BLOCK = 200_000


class _UnionFind:
    """Union-find with path halving and union by size."""

    __slots__ = ("parent", "size")

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)
        self.size = np.ones(n, dtype=np.int64)

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def labels(self) -> np.ndarray:
        roots = np.array([self.find(i) for i in range(len(self.parent))], dtype=np.int64)
        _, labels = np.unique(roots, return_inverse=True)
        return labels.astype(np.int64)


@dataclass
class LinkageResult:
    """Connected components at an identity threshold, plus the audit trail.

    ``labels`` is one integer component id per input sequence, renumbered so
    that 0 is the largest component. ``edges`` is the number of linking pairs
    found, and the ``n_pairs_*`` fields record how much work each bound saved,
    so a reader can confirm the filters were necessary conditions rather than
    heuristics that might have dropped a real edge.
    """

    labels: np.ndarray
    threshold: float
    n_sequences: int
    n_components: int
    n_edges: int
    n_pairs_total: int
    n_pairs_equal_length: int
    n_pairs_unequal_candidates: int
    n_pairs_unequal_scored: int
    component_sizes: np.ndarray = field(repr=False)

    @property
    def giant_component_fraction(self) -> float:
        """Share of all sequences in the single largest component."""
        if self.n_sequences == 0:
            return 0.0
        return float(self.component_sizes[0]) / float(self.n_sequences)

    def as_dict(self) -> dict[str, Any]:
        sizes = self.component_sizes
        return {
            "threshold": self.threshold,
            "n_sequences": self.n_sequences,
            "n_components": self.n_components,
            "n_linking_pairs": self.n_edges,
            "giant_component_size": int(sizes[0]) if len(sizes) else 0,
            "giant_component_fraction": round(self.giant_component_fraction, 6),
            "n_singleton_components": int((sizes == 1).sum()),
            "largest_ten_component_sizes": [int(s) for s in sizes[:10]],
            "median_component_size": float(np.median(sizes)) if len(sizes) else 0.0,
            "pairs_examined": {
                "all_pairs": self.n_pairs_total,
                "equal_length_pairs_scored_exactly": self.n_pairs_equal_length,
                "unequal_length_candidates_after_cheap_bounds": (
                    self.n_pairs_unequal_candidates
                ),
                "unequal_length_pairs_scored_exactly": self.n_pairs_unequal_scored,
            },
        }


def _alphabet(sequences: Sequence[str]) -> list[str]:
    return sorted({c for s in sequences for c in str(s)})


def _composition(sequences: Sequence[str], index: dict[str, int]) -> np.ndarray:
    comp = np.zeros((len(sequences), len(index)), dtype=np.int32)
    for i, s in enumerate(sequences):
        for c in str(s):
            comp[i, index[c]] += 1
    return comp


def _dipeptides(sequences: Sequence[str], index: dict[str, int]) -> np.ndarray:
    width = len(index)
    di = np.zeros((len(sequences), width * width), dtype=np.int32)
    for i, s in enumerate(sequences):
        text = str(s)
        for j in range(len(text) - 1):
            di[i, index[text[j]] * width + index[text[j + 1]]] += 1
    return di


def _onehot(sequences: Sequence[str], length: int, index: dict[str, int]) -> np.ndarray:
    """(n, length * |alphabet|) one-hot, so ``H @ H.T`` counts equal positions."""
    width = len(index)
    out = np.zeros((len(sequences), length * width), dtype=np.float32)
    for i, s in enumerate(sequences):
        for p, c in enumerate(str(s)):
            out[i, p * width + index[c]] = 1.0
    return out


def _equal_length_edges(
    sequences: np.ndarray,
    lengths: np.ndarray,
    index: dict[str, int],
    threshold: float,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Exact, exhaustive edges among same-length sequences.

    No prefilter is involved: the matrix product counts matching positions, so
    every same-length pair is scored. ``threshold * length`` is compared
    against an integer match count, which is the ungapped identity definition
    multiplied through by the length.
    """
    for length in np.unique(lengths):
        members = np.flatnonzero(lengths == length)
        if len(members) < 2:
            continue
        hot = _onehot(sequences[members], int(length), index)
        need = threshold * float(length)
        for a in range(0, len(members), BLOCK_ROWS):
            b = min(a + BLOCK_ROWS, len(members))
            matches = hot[a:b] @ hot.T
            local_rows, local_cols = np.nonzero(matches >= need)
            keep = (local_rows + a) < local_cols  # upper triangle, drops self
            if not keep.any():
                continue
            yield (
                members[local_rows[keep] + a],
                members[local_cols[keep]],
            )


def _unequal_length_candidates(
    lengths: np.ndarray,
    composition: np.ndarray,
    threshold: float,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Pairs of differing length that survive the length-ratio and composition
    bounds. Both are necessary conditions, so no real edge is lost."""
    n = len(lengths)
    ratio_cap = 2.0 / threshold - 1.0
    for a in range(0, n, BLOCK_ROWS):
        b = min(a + BLOCK_ROWS, n)
        la = lengths[a:b, None]
        lb = lengths[None, :]
        total = la + lb
        l1 = np.abs(composition[a:b, None, :] - composition[None, :, :]).sum(-1)
        hit = l1 <= (1.0 - threshold) * total
        hit &= la != lb
        hit &= np.maximum(la, lb) <= np.minimum(la, lb) * ratio_cap
        rows, cols = np.nonzero(hit)
        rows = rows + a
        keep = rows < cols
        if keep.any():
            yield rows[keep], cols[keep]


def _dipeptide_ok(
    rows: np.ndarray,
    cols: np.ndarray,
    lengths: np.ndarray,
    dipeptides: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """The dipeptide necessary condition, evaluated on an explicit pair list.

    The matched region is a set of ``B`` exact common substrings of total
    length ``M``. A run of length ``r`` carries ``r - 1`` dipeptides, and the
    runs occupy disjoint positions in both strings, so the common dipeptide
    multiset has size at least ``M - B``.

    Bounding ``B`` is where this is easy to get wrong. ``difflib`` collapses
    two blocks only when they are adjacent in **both** strings, so each of the
    ``B - 1`` gaps needs a skipped character in A *or* in B -- not in both.
    Hence ``B - 1 <= (la - M) + (lb - M)``, i.e.

        B <= la + lb - 2M + 1
        shared >= M - B >= 3M - (la + lb) - 1

    and with ``M >= t*(la + lb)/2`` from ``ratio >= t``:

        shared >= (3t/2 - 1) * (la + lb) - 1

    An earlier version of this function assumed every gap cost a skip in both
    strings, which gives ``B <= min(la, lb) - M + 1`` and a threshold far too
    high: it discarded real edges, and a single-linkage split built on it
    leaked 11 validation rows that the near-duplicate audit then found. The
    weaker, correct bound keeps ~614k pairs here instead of ~30k, which is the
    price of being right.

    The common dipeptide multiset is bounded above by ``sum_d min(dA, dB)``,
    which equals ``(nA + nB - ||dA - dB||_1) / 2``, so the whole condition is
    checkable from counts. It is order-independent, which matters because
    :func:`sepiq_b.splits.true_identity` maximises over both argument orders.
    """
    keep = np.zeros(len(rows), dtype=bool)
    n_di = lengths - 1
    for start in range(0, len(rows), PAIR_BLOCK):
        stop = min(start + PAIR_BLOCK, len(rows))
        ri = rows[start:stop]
        ci = cols[start:stop]
        l1 = np.abs(dipeptides[ri] - dipeptides[ci]).sum(1)
        shared = (n_di[ri] + n_di[ci] - l1) / 2.0
        total = (lengths[ri] + lengths[ci]).astype(np.float64)
        keep[start:stop] = shared >= (1.5 * threshold - 1.0) * total - 1.0
    return keep


def single_linkage_components(
    sequences: Sequence[str],
    threshold: float = 0.93,
) -> LinkageResult:
    """Connected components of the graph ``identity(a, b) >= threshold``.

    Exact at the stated threshold under :func:`sepiq_b.splits.true_identity`:
    every same-length pair is scored by matrix product, and every
    differing-length pair either fails a proven necessary condition or is
    scored by ``SequenceMatcher``.

    Returns labels renumbered so component 0 is the largest. Read
    :func:`component_size_report` before using the labels as split groups —
    single linkage chains, and a corpus redundant enough to need this treatment
    is exactly the kind that can collapse into one component.
    """
    texts = np.asarray([str(s) for s in sequences], dtype=object)
    n = len(texts)
    if n == 0:
        return LinkageResult(
            labels=np.zeros(0, dtype=np.int64),
            threshold=threshold,
            n_sequences=0,
            n_components=0,
            n_edges=0,
            n_pairs_total=0,
            n_pairs_equal_length=0,
            n_pairs_unequal_candidates=0,
            n_pairs_unequal_scored=0,
            component_sizes=np.zeros(0, dtype=np.int64),
        )

    lengths = np.array([len(t) for t in texts], dtype=np.int64)
    alphabet = _alphabet(texts)
    index = {c: i for i, c in enumerate(alphabet)}

    union = _UnionFind(n)
    n_edges = 0

    # -- part 1: same length, exact and exhaustive -------------------------
    counts = np.unique(lengths, return_counts=True)[1].astype(np.int64)
    n_pairs_equal = int((counts * (counts - 1) // 2).sum())
    for rows, cols in _equal_length_edges(texts, lengths, index, threshold):
        for i, j in zip(rows.tolist(), cols.tolist()):
            if union.union(i, j):
                n_edges += 1

    # -- part 2: differing length, bounded then scored exactly -------------
    composition = _composition(texts, index)
    dipeptides = _dipeptides(texts, index)
    n_candidates = 0
    n_scored = 0
    for rows, cols in _unequal_length_candidates(lengths, composition, threshold):
        n_candidates += len(rows)
        keep = _dipeptide_ok(rows, cols, lengths, dipeptides, threshold)
        rows, cols = rows[keep], cols[keep]
        n_scored += len(rows)
        for i, j in zip(rows.tolist(), cols.tolist()):
            if union.find(i) == union.find(j):
                continue  # already linked; the exact score cannot change that
            if true_identity(texts[i], texts[j]) >= threshold:
                if union.union(i, j):
                    n_edges += 1

    labels = union.labels()
    sizes = np.bincount(labels)
    order = np.argsort(-sizes, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    labels = remap[labels]
    sizes = sizes[order]

    return LinkageResult(
        labels=labels,
        threshold=threshold,
        n_sequences=n,
        n_components=int(len(sizes)),
        n_edges=n_edges,
        n_pairs_total=n * (n - 1) // 2,
        n_pairs_equal_length=n_pairs_equal,
        n_pairs_unequal_candidates=n_candidates,
        n_pairs_unequal_scored=n_scored,
        component_sizes=sizes.astype(np.int64),
    )


def component_size_report(result: LinkageResult) -> dict[str, Any]:
    """Size distribution, with the one number that decides usability first.

    ``giant_component_fraction`` is that number. A grouped k-fold split cannot
    work if one group holds more than about ``1/k`` of the data, because that
    group alone overflows a fold; and it cannot be *stratified* if the group
    holds much more, because the fold containing it is forced to a class ratio
    set by one component. This function reports, it does not decide.
    """
    sizes = result.component_sizes
    if len(sizes) == 0:
        return {"empty": True}
    total = int(sizes.sum())
    histogram_edges = [1, 2, 3, 5, 10, 25, 100, 1_000, 10_000]
    histogram: dict[str, int] = {}
    for low, high in zip(histogram_edges, histogram_edges[1:] + [None]):
        if high is None:
            mask = sizes >= low
            key = f">={low}"
        else:
            mask = (sizes >= low) & (sizes < high)
            key = f"{low}" if high == low + 1 else f"{low}-{high - 1}"
        histogram[key] = int(mask.sum())
    cumulative = np.cumsum(sizes)
    return {
        "n_components": int(len(sizes)),
        "n_sequences": total,
        "giant_component_size": int(sizes[0]),
        "giant_component_fraction": round(result.giant_component_fraction, 6),
        "top_10_sizes": [int(s) for s in sizes[:10]],
        "top_10_cumulative_fraction": round(float(cumulative[min(9, len(sizes) - 1)]) / total, 6),
        "n_singletons": int((sizes == 1).sum()),
        "singleton_fraction_of_sequences": round(float((sizes == 1).sum()) / total, 6),
        "median_size": float(np.median(sizes)),
        "mean_size": round(float(sizes.mean()), 4),
        "size_histogram_components_per_bucket": histogram,
    }
