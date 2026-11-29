"""Hashed k-mer counts, sparse.

Why hashing rather than a full vocabulary: there are 20^3 = 8,000 distinct
3-mers and 160,000 4-mers. A dense 4-mer matrix over 1.8M sequences is
physically impossible on a laptop, and even the 8,000-column 3-mer matrix is
~58 GB dense. The hashing trick fixes the width at ``n_features`` (4,096 by
default) and keeps the matrix sparse, at the cost of collisions.

Collisions are acceptable here and the reason is worth stating: the downstream
model is a gradient-boosted tree ensemble, which is not harmed by a feature
that means "3-mer A or 3-mer B" the way a linear model with interpretable
coefficients would be. What is lost is the ability to read a single feature
back as a specific motif -- so :func:`describe_bucket` exists to recover the
candidate k-mers for a bucket that turns out to matter, which is how a SHAP
finding gets turned into a biological statement.

Determinism: the hash is blake2b, not Python's builtin ``hash``, which is
salted per process. Using the builtin would make the feature matrix differ
between runs and break G4's determinism check and G9's reproducibility check.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

from .aa_composition import ALPHABET, AA_INDEX, _clean


@lru_cache(maxsize=1 << 20)
def hash_kmer(kmer: str, n_features: int) -> int:
    """Deterministic bucket index for a k-mer.

    Cached: a 120-aa sequence yields ~118 3-mers, and across a large corpus the
    same k-mers recur constantly, so the cache turns a hash-per-occurrence into
    a hash-per-distinct-k-mer.
    """
    digest = hashlib.blake2b(kmer.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n_features


def hashed_kmer_counts(
    sequences: Iterable[str],
    k: int | Sequence[int] = 3,
    n_features: int = 4096,
    normalise: bool = True,
) -> tuple[sparse.csr_matrix, list[str]]:
    """Hashed k-mer count matrix.

    Parameters
    ----------
    k:
        A single width or several. With several, all widths share one hash
        space; the k-mer string itself is hashed, so a 3-mer and a 4-mer can
        collide, which is the same trade-off already accepted within a width.
    n_features:
        Width of the hash space. 4,096 for 8,000 distinct 3-mers means roughly
        a 2:1 load factor.
    normalise:
        Divide each row by its k-mer count, so a long sequence does not simply
        have larger values everywhere. Length is already an explicit feature in
        the physico-chemical block, so leaving it in here too would double-count
        it.
    """
    widths = [k] if isinstance(k, int) else list(k)
    if any(width < 1 for width in widths):
        raise ValueError(f"k must be >= 1, got {widths}")
    if n_features < 1:
        raise ValueError(f"n_features must be >= 1, got {n_features}")

    sequences = list(sequences)
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []

    for raw in sequences:
        cleaned = _clean(str(raw))
        counts: dict[int, float] = {}
        total = 0
        for width in widths:
            if len(cleaned) < width:
                continue
            for i in range(len(cleaned) - width + 1):
                bucket = hash_kmer(cleaned[i : i + width], n_features)
                counts[bucket] = counts.get(bucket, 0.0) + 1.0
                total += 1
        if counts:
            divisor = float(total) if (normalise and total) else 1.0
            for bucket in sorted(counts):
                indices.append(bucket)
                data.append(counts[bucket] / divisor)
        indptr.append(len(indices))

    matrix = sparse.csr_matrix(
        (
            np.asarray(data, dtype=np.float32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(len(sequences), n_features),
    )
    suffix = "_".join(str(w) for w in widths)
    names = [f"kmer{suffix}_h{i}" for i in range(n_features)]
    return matrix, names


def describe_bucket(bucket: int, k: int = 3, n_features: int = 4096) -> list[str]:
    """Every k-mer that hashes into ``bucket``.

    The inverse of the hashing trick's main cost. When SHAP says bucket 1,732
    drives predictions, this turns that back into a short list of candidate
    motifs -- which is the difference between "feature 1732 is important" and
    "a tryptophan-arginine motif is important".

    Enumerates 20^k k-mers, so it is practical for k <= 4 and deliberately
    refuses beyond that rather than appearing to hang.
    """
    if k > 4:
        raise ValueError(
            f"enumerating {len(ALPHABET) ** k:,} k-mers for k={k} is impractical; "
            "describe_bucket supports k <= 4"
        )
    matches: list[str] = []
    stack: list[str] = [""]
    while stack:
        prefix = stack.pop()
        if len(prefix) == k:
            if hash_kmer(prefix, n_features) == bucket:
                matches.append(prefix)
            continue
        for aa in ALPHABET:
            stack.append(prefix + aa)
    return sorted(matches)


def collision_report(k: int = 3, n_features: int = 4096) -> dict[str, float]:
    """How badly the hash space is loaded, for the record.

    Reported by the feature-matrix builder so a reader of a model card knows
    the collision rate rather than having to assume it.
    """
    buckets = np.zeros(n_features, dtype=np.int64)
    stack: list[str] = [""]
    total = 0
    while stack:
        prefix = stack.pop()
        if len(prefix) == k:
            buckets[hash_kmer(prefix, n_features)] += 1
            total += 1
            continue
        for aa in ALPHABET:
            stack.append(prefix + aa)
    occupied = int((buckets > 0).sum())
    return {
        "k": float(k),
        "n_features": float(n_features),
        "n_distinct_kmers": float(total),
        "load_factor": total / n_features,
        "occupied_buckets": float(occupied),
        "empty_buckets": float(n_features - occupied),
        "max_bucket_occupancy": float(buckets.max()),
        "fraction_kmers_colliding": float((buckets[buckets > 1].sum()) / max(total, 1)),
    }


def onehot_encode(
    sequences: Iterable[str], max_length: int = 160
) -> np.ndarray:
    """``(n, max_length, 20)`` one-hot tensor for the optional 1D-CNN.

    Right-padded with zeros, truncated past ``max_length``. Kept here rather
    than in ``models/cnn.py`` so the CNN module stays a pure model and torch
    remains an optional import.
    """
    sequences = list(sequences)
    tensor = np.zeros((len(sequences), max_length, len(ALPHABET)), dtype=np.float32)
    for row, raw in enumerate(sequences):
        cleaned = _clean(str(raw))[:max_length]
        for position, char in enumerate(cleaned):
            tensor[row, position, AA_INDEX[char]] = 1.0
    return tensor
