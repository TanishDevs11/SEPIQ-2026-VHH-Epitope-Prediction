"""Cluster-grouped cross-validation splits, and the checks that prove they hold.

The corpus is clustered at **93% sequence identity**. That single fact
determines the splitting strategy: a random split puts near-identical
sequences on both sides of the train/validation line, the model recognises a
neighbour rather than generalising, and every metric comes out inflated. On
this corpus the effect is large, because cluster members are generated (and in
reality selected) as close variants of one founder.

So: groups are never the raw row, and the splitter is ``StratifiedGroupKFold``
-- grouped so related sequences never straddle the line, stratified so the
minority class does not vanish from a fold.

**Two groupings exist, and the choice matters more than anything else here.**

``released_cluster`` uses the corpus's own ``Cluster`` column. It is what the
dataset ships and it is *not sufficient*: that column comes from greedy
centroid clustering, which is not transitive, so two sequences in different
clusters can still be more than 93% identical to each other. Measured on the
labelled corpus on 2026-12-09: 46.2% of validation rows had a training
neighbour at >=93% true identity under this grouping.

``linkage`` uses single-linkage connected components at >=93% identity
(:mod:`sepiq_b.linkage`). Being a transitive closure, it makes the
near-duplicate rate zero *by construction* rather than by measurement. The
risk it carries is chaining into one giant component; on this corpus that does
not happen -- 8,468 components, the largest holding 922 rows (4.8%), which fits
inside a 1/5 fold. ``configs/pipeline.yaml: cv.grouping`` selects it.

This mirrors Track A's own decision (``../src/splitting.py``), which measured a
5x reduction in cross-partition near-duplicate leakage from clustered vs.
random splitting on the real corpus. The conclusion is reused, not re-derived.

Three families of check live here, all used by the G3 gate:

1. **Exact**: zero shared clusters, zero shared sequences across folds.
2. **Distributional**: per-fold positive rate within tolerance of global.
3. **Approximate identity**: a MinHash/k-mer Jaccard proxy for the maximum
   identity between a validation sequence and the training set. Exact pairwise
   alignment over 1.8M sequences is not affordable; the proxy on a sample is,
   and it answers the question that matters -- is anything in validation more
   similar to training than the 93% clustering threshold should permit?
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import SchemaConfig, load_pipeline_config, load_schema

# K-mer width for the identity proxy. 5 is short enough that two 93%-identical
# ~120-aa sequences still share many k-mers, and long enough that unrelated
# sequences share almost none.
PROXY_K = 5

# The two groupings `assign_group_ids` understands. See the module docstring.
GROUPING_RELEASED = "released_cluster"
GROUPING_LINKAGE = "linkage"
GROUPINGS = (GROUPING_RELEASED, GROUPING_LINKAGE)


@dataclass
class GroupAssignment:
    """Group ids for every row, and how many had to be invented.

    ``n_singletons`` is the count of rows that arrived with no cluster and were
    given one of their own. It is carried here rather than recomputed so that
    G3 reports the real number instead of a reader having to trust that the
    substitution happened.
    """

    group_of_row: np.ndarray
    n_rows: int
    n_singletons: int
    n_groups: int
    singleton_prefix: str
    grouping: str = GROUPING_RELEASED
    identity_threshold: float | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "n_rows": self.n_rows,
            "n_singleton_groups": self.n_singletons,
            "n_groups": self.n_groups,
            "singleton_prefix": self.singleton_prefix,
            "grouping": self.grouping,
        }
        if self.identity_threshold is not None:
            payload["identity_threshold"] = self.identity_threshold
        return payload


def assign_group_ids(
    frame: pd.DataFrame,
    schema: SchemaConfig | None = None,
    grouping: str = GROUPING_RELEASED,
    identity_threshold: float = 0.93,
) -> GroupAssignment:
    """Cluster id per row, with a singleton group for every unclustered row.

    104 rows of the real corpus have null ``Cluster``, ``#Cluster`` and
    ``Cluster_size`` together. Three things could be done with them and only
    one is defensible:

    * **Drop them.** Silent data loss, and the licence-bound corpus is the only
      one we get. Refused: ``CLAUDE.md`` forbids dropping rows quietly, and
      104 unexplained rows is exactly the kind of fact that should survive to
      a report.
    * **Pool them into one group.** This is the trap. A single ``NaN`` group
      makes all 104 one "cluster", which (a) forces them all into the same
      fold and (b) asserts they are 93%-identical to each other, which nothing
      in the data says.
    * **One singleton group each.** An unclustered sequence has no *known*
      93%-identity neighbours, so the conservative reading is that it is its
      own cluster. It can then land in any fold without carrying a relative
      across the train/validation line.

    The third is what this does. Ids are ``singleton_<positional row index>``,
    unique within ``frame`` by construction, and deterministic for a given
    frame (positional, so it does not depend on a pandas index being preserved
    through an earlier filter).

    With ``grouping="linkage"`` the released cluster column is not consulted at
    all. Groups are single-linkage connected components at
    ``identity_threshold`` over the sequence column, which removes the need for
    a singleton substitution: an unclustered row is simply a component of one,
    and ``n_singletons`` then counts components of size one rather than rows
    with missing cluster metadata. The distinction is recorded in
    ``grouping`` so a report cannot confuse the two.
    """
    schema = schema or load_schema()
    if grouping not in GROUPINGS:
        raise ValueError(f"grouping must be one of {GROUPINGS}, got {grouping!r}")

    if grouping == GROUPING_LINKAGE:
        return _linkage_group_ids(frame, schema, identity_threshold)

    cluster_column = schema.column("cluster")
    prefix = schema.singleton_group_prefix

    if cluster_column not in frame.columns:
        raise KeyError(
            f"frame has no {cluster_column!r} column; a grouped split needs the "
            "cluster id. Features come from the sequence alone, but the SPLIT "
            "cannot be built without the grouping variable."
        )

    raw = frame[cluster_column]
    # astype(object) first: a categorical column refuses an unseen fill value,
    # and `Cluster` is dictionary-encoded in the Parquet cache.
    groups = raw.astype(object)
    missing = raw.isna().to_numpy()
    if missing.any():
        positions = np.flatnonzero(missing)
        replacements = [f"{prefix}{int(pos)}" for pos in positions]
        groups = groups.to_numpy(dtype=object).copy()
        groups[positions] = replacements
    else:
        groups = groups.to_numpy(dtype=object)

    group_of_row = np.asarray([str(g) for g in groups], dtype=object)
    return GroupAssignment(
        group_of_row=group_of_row,
        n_rows=int(len(frame)),
        n_singletons=int(missing.sum()),
        n_groups=int(len(np.unique(group_of_row))),
        singleton_prefix=prefix,
        grouping=GROUPING_RELEASED,
    )


# Single-linkage components are ~40 s on 19k sequences, and several gates plus
# the baseline all want the same answer within one run. Cached on disk under the
# gitignored processed directory, keyed by the content of the sequence column so
# a different corpus can never collide with a stored result.
_LINKAGE_MEMO: dict[tuple[str, float], np.ndarray] = {}

# Folded into the cache key. Bump it whenever `true_identity` changes meaning,
# or a stored grouping computed under the old definition will be reused in
# silence -- which is how a split stops matching the audit that validates it.
# v2: `true_identity` symmetrised (max over both argument orders).
_IDENTITY_DEFINITION_VERSION = "v2"


def _sequence_digest(sequences: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(_IDENTITY_DEFINITION_VERSION.encode("ascii"))
    for text in sequences:
        digest.update(str(text).encode("ascii", "replace"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def _linkage_group_ids(
    frame: pd.DataFrame, schema: SchemaConfig, identity_threshold: float
) -> GroupAssignment:
    """Groups = single-linkage components at ``identity_threshold``.

    Deliberately keyed and cached on the sequence content rather than on a row
    count or a file path: a cached grouping applied to the wrong rows would be
    a silent leak, which is the exact failure this grouping exists to prevent.
    """
    from .linkage import single_linkage_components

    sequence_column = schema.column("sequence")
    if sequence_column not in frame.columns:
        raise KeyError(
            f"frame has no {sequence_column!r} column; linkage grouping is "
            "computed from the sequences themselves."
        )
    sequences = frame[sequence_column].astype(str).to_numpy()
    key = (_sequence_digest(sequences), float(identity_threshold))

    labels = _LINKAGE_MEMO.get(key)
    if labels is None:
        cache_path = _linkage_cache_path(key)
        if cache_path is not None and cache_path.exists():
            cached = pd.read_parquet(cache_path)
            labels = cached["linkage_group"].to_numpy()
            if len(labels) != len(sequences):  # pragma: no cover - defensive
                labels = None
        if labels is None:
            labels = single_linkage_components(
                sequences, threshold=identity_threshold
            ).labels
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"linkage_group": labels}).to_parquet(
                    cache_path, index=False
                )
        _LINKAGE_MEMO[key] = labels

    group_of_row = np.asarray(
        [f"link{int(round(identity_threshold * 100))}_{int(v)}" for v in labels],
        dtype=object,
    )
    sizes = np.bincount(np.asarray(labels, dtype=np.int64))
    return GroupAssignment(
        group_of_row=group_of_row,
        n_rows=int(len(frame)),
        n_singletons=int((sizes == 1).sum()),
        n_groups=int(len(sizes)),
        singleton_prefix=f"link{int(round(identity_threshold * 100))}_",
        grouping=GROUPING_LINKAGE,
        identity_threshold=float(identity_threshold),
    )


def _linkage_cache_path(key: tuple[str, float]):
    try:
        from . import PROCESSED_DIR
    except ImportError:  # pragma: no cover - defensive
        return None
    digest, threshold = key
    return PROCESSED_DIR / f"linkage_{int(round(threshold * 100))}_{digest}.parquet"


@dataclass
class FoldAssignment:
    """Which fold each row belongs to, plus everything needed to audit it."""

    fold_of_row: np.ndarray
    n_splits: int
    group_column: str
    label_column: str
    holdout_fold: int
    # The group ids actually used, including the invented singletons. Carried
    # so that every later check groups by exactly what the splitter grouped
    # by -- re-reading the cluster column would silently use NaN groups again.
    group_of_row: np.ndarray | None = None
    n_singleton_groups: int = 0
    # Which grouping produced ``group_of_row``: "released_cluster" or
    # "linkage". Carried into every report, because two runs with the same
    # seed and different groupings are not comparable and must not look it.
    grouping: str = GROUPING_RELEASED
    identity_threshold: float | None = None

    @property
    def n_rows(self) -> int:
        return int(len(self.fold_of_row))

    def train_indices(self, fold: int, exclude_holdout: bool = True) -> np.ndarray:
        mask = self.fold_of_row != fold
        if exclude_holdout and self.holdout_fold != fold:
            mask &= self.fold_of_row != self.holdout_fold
        return np.flatnonzero(mask)

    def valid_indices(self, fold: int) -> np.ndarray:
        return np.flatnonzero(self.fold_of_row == fold)

    def cv_folds(self, exclude_holdout: bool = True) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Yield ``(fold, train_idx, valid_idx)`` for the modelling folds.

        The hold-out fold is skipped by default: it is reserved as a frozen
        test set and must not be scored during development, or it stops being
        a hold-out.
        """
        for fold in range(self.n_splits):
            if exclude_holdout and fold == self.holdout_fold:
                continue
            yield fold, self.train_indices(fold), self.valid_indices(fold)


def make_grouped_folds(
    frame: pd.DataFrame,
    labels: "pd.Series | np.ndarray",
    schema: SchemaConfig | None = None,
    config: dict[str, Any] | None = None,
    n_splits: int | None = None,
    seed: int | None = None,
    grouping: str | None = None,
) -> FoldAssignment:
    """Assign every row a fold, grouped by sequence relatedness and stratified
    by label.

    ``labels`` must be the binary target (1 binder / 0 non-binder) for the rows
    of ``frame``. Rows are not reordered; the returned array is positional and
    aligned to ``frame``.

    ``grouping`` defaults to ``cv.grouping`` in ``configs/pipeline.yaml``. See
    the module docstring for why the released cluster column is not enough.
    """
    schema = schema or load_schema()
    config = config or load_pipeline_config()
    cv_config = config["cv"]
    n_splits = n_splits or int(cv_config["n_splits"])
    seed = int(config["seed"] if seed is None else seed)
    grouping = grouping or str(cv_config.get("grouping", GROUPING_RELEASED))
    identity_threshold = float(cv_config.get("linkage_identity_threshold", 0.93))

    assignment = assign_group_ids(
        frame,
        schema=schema,
        grouping=grouping,
        identity_threshold=identity_threshold,
    )
    groups = assignment.group_of_row
    group_column = (
        schema.column("cluster")
        if grouping == GROUPING_RELEASED
        else f"linkage_component@{identity_threshold:.2f}"
    )
    y = np.asarray(labels).astype(int)

    if len(groups) != len(y):
        raise ValueError(f"labels length {len(y)} != frame length {len(groups)}")

    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        raise ValueError(
            f"only {n_groups} group(s) for {n_splits} folds; a grouped split "
            "is impossible. Reduce cv.n_splits or widen the data."
        )

    # A group larger than 1/n_splits of the data cannot fit inside a fold, so
    # the split silently stops being balanced. Single linkage can produce one by
    # chaining, which is the known failure mode of this grouping -- refuse
    # rather than return a split whose folds are the wrong size.
    largest = int(pd.Series(groups).value_counts().iloc[0])
    if largest > len(groups) / n_splits:
        raise ValueError(
            f"the largest group holds {largest} of {len(groups)} rows "
            f"({largest / len(groups):.1%}), more than the "
            f"{1 / n_splits:.1%} a single fold of {n_splits} can hold. "
            f"Grouping {grouping!r} has chained too far; raise "
            "cv.linkage_identity_threshold or cap group size."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=bool(cv_config.get("shuffle", True)),
        random_state=seed,
    )
    fold_of_row = np.full(len(y), -1, dtype=int)
    for fold, (_, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups=groups)):
        fold_of_row[valid_idx] = fold

    if (fold_of_row < 0).any():
        raise RuntimeError("StratifiedGroupKFold left rows unassigned; this is a bug.")

    return FoldAssignment(
        fold_of_row=fold_of_row,
        n_splits=n_splits,
        group_column=group_column,
        label_column=schema.column("binary_label"),
        holdout_fold=int(cv_config["holdout_fold"]),
        group_of_row=groups,
        n_singleton_groups=assignment.n_singletons,
        grouping=assignment.grouping,
        identity_threshold=assignment.identity_threshold,
    )


# ---------------------------------------------------------------------------
# Integrity checks
# ---------------------------------------------------------------------------


@dataclass
class SplitIntegrityReport:
    n_rows: int
    n_splits: int
    n_groups: int
    n_singleton_groups: int
    shared_clusters: int
    shared_sequences: int
    global_positive_rate: float
    fold_positive_rates: dict[int, float]
    max_class_ratio_deviation: float
    fold_sizes: dict[int, int]
    empty_class_folds: list[int]
    identity_proxy: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_splits": self.n_splits,
            "n_groups": self.n_groups,
            "n_singleton_groups": self.n_singleton_groups,
            "shared_clusters": self.shared_clusters,
            "shared_sequences": self.shared_sequences,
            "global_positive_rate": self.global_positive_rate,
            "fold_positive_rates": self.fold_positive_rates,
            "max_class_ratio_deviation": self.max_class_ratio_deviation,
            "fold_sizes": self.fold_sizes,
            "empty_class_folds": self.empty_class_folds,
            "identity_proxy": self.identity_proxy,
        }


def check_split_integrity(
    frame: pd.DataFrame,
    labels: "pd.Series | np.ndarray",
    assignment: FoldAssignment,
    schema: SchemaConfig | None = None,
) -> SplitIntegrityReport:
    """Measure cluster/sequence overlap and per-fold class balance.

    "Shared clusters" counts clusters appearing in more than one fold -- the
    thing grouping is supposed to make impossible, so the expected answer is
    exactly 0 and anything else is a bug, not a tolerance to widen.
    """
    schema = schema or load_schema()
    sequence_column = schema.column("sequence")
    # Group by what the splitter grouped by, singletons included. Re-reading
    # the cluster column here would reintroduce the NaN group the splitter was
    # built to avoid, and the overlap count would then be measured against a
    # grouping nothing was split on.
    groups = (
        assignment.group_of_row
        if assignment.group_of_row is not None
        else assign_group_ids(frame, schema=schema).group_of_row
    )
    sequences = frame[sequence_column].to_numpy()
    y = np.asarray(labels).astype(int)
    folds = assignment.fold_of_row

    cluster_folds = pd.DataFrame({"group": groups, "fold": folds})
    per_cluster = cluster_folds.groupby("group")["fold"].nunique()
    shared_clusters = int((per_cluster > 1).sum())

    sequence_folds = pd.DataFrame({"sequence": sequences, "fold": folds})
    per_sequence = sequence_folds.groupby("sequence")["fold"].nunique()
    shared_sequences = int((per_sequence > 1).sum())

    global_rate = float(y.mean()) if len(y) else 0.0
    fold_rates: dict[int, float] = {}
    fold_sizes: dict[int, int] = {}
    empty_class_folds: list[int] = []
    for fold in range(assignment.n_splits):
        mask = folds == fold
        fold_sizes[fold] = int(mask.sum())
        rate = float(y[mask].mean()) if mask.any() else 0.0
        fold_rates[fold] = rate
        if mask.any() and len(np.unique(y[mask])) < 2:
            empty_class_folds.append(fold)

    max_deviation = max(
        (abs(rate - global_rate) for rate in fold_rates.values()), default=0.0
    )

    return SplitIntegrityReport(
        n_rows=int(len(frame)),
        n_splits=assignment.n_splits,
        n_groups=int(len(np.unique(groups))),
        n_singleton_groups=int(assignment.n_singleton_groups),
        shared_clusters=shared_clusters,
        shared_sequences=shared_sequences,
        global_positive_rate=global_rate,
        fold_positive_rates=fold_rates,
        max_class_ratio_deviation=float(max_deviation),
        fold_sizes=fold_sizes,
        empty_class_folds=empty_class_folds,
    )


# ---------------------------------------------------------------------------
# Identity proxy
# ---------------------------------------------------------------------------


def _kmer_set(sequence: str, k: int = PROXY_K) -> set[str]:
    if len(sequence) < k:
        return {sequence}
    return {sequence[i : i + k] for i in range(len(sequence) - k + 1)}


@lru_cache(maxsize=1 << 18)
def _stable_hash(kmer: str) -> int:
    """Deterministic 63-bit hash of a k-mer.

    Deliberately NOT Python's builtin ``hash``: string hashing is salted per
    process (PYTHONHASHSEED), so using it would make this sketch -- and
    therefore the G3 report and anything downstream of it -- differ between
    runs, which G9's bit-for-bit reproducibility check would rightly fail.
    blake2b with an 8-byte digest is stable across processes and platforms.

    Cached because the same k-mers recur across thousands of sequences from a
    shared framework.
    """
    digest = hashlib.blake2b(kmer.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1  # >>1 keeps it inside int64


def _minhash(kmers: set[str], n_perm: int, seed: int) -> np.ndarray:
    """A tiny MinHash sketch, implemented here rather than pulled in as a dep.

    Hashes each k-mer once, XORs with a per-permutation salt to get ``n_perm``
    independent-ish orderings, and keeps the minimum of each. The sketches
    approximate Jaccard similarity to within roughly ``1/sqrt(n_perm)``, which
    at 128 permutations is ~0.09 -- coarse, and adequate for answering "is
    anything far above 0.93".
    """
    rng = np.random.default_rng(seed)
    salts = rng.integers(1, 2**61 - 1, size=n_perm, dtype=np.int64)
    if not kmers:
        return np.full(n_perm, np.iinfo(np.int64).max, dtype=np.int64)
    base = np.array([_stable_hash(kmer) for kmer in sorted(kmers)], dtype=np.int64)
    return np.min(base[None, :] ^ salts[:, None], axis=1)


def estimate_max_identity_proxy(
    frame: pd.DataFrame,
    assignment: FoldAssignment,
    fold: int,
    schema: SchemaConfig | None = None,
    sample_size: int = 2000,
    n_perm: int = 128,
    seed: int = 0,
) -> dict[str, Any]:
    """Distribution of max train-set k-mer similarity per validation sequence.

    Samples ``sample_size`` validation and ``sample_size`` training sequences,
    sketches both, and for each sampled validation sequence reports its highest
    similarity to any sampled training sequence.

    This is a **proxy, not an identity**. It is k-mer Jaccard on a MinHash
    sketch of a sample, which systematically under-reports true sequence
    identity (two 95%-identical sequences share well under 95% of their
    5-mers). So a high proxy value is strong evidence of a near-duplicate,
    while a low one is weaker evidence of its absence. The returned dict says
    so via ``is_proxy`` and reports the sample sizes, so a reader cannot mistake
    it for an alignment result.
    """
    schema = schema or load_schema()
    sequence_column = schema.column("sequence")
    rng = np.random.default_rng(seed)

    valid_idx = assignment.valid_indices(fold)
    train_idx = assignment.train_indices(fold, exclude_holdout=False)
    if len(valid_idx) == 0 or len(train_idx) == 0:
        return {"is_proxy": True, "n_valid_sampled": 0, "n_train_sampled": 0}

    valid_sample = rng.choice(valid_idx, size=min(sample_size, len(valid_idx)), replace=False)
    train_sample = rng.choice(train_idx, size=min(sample_size, len(train_idx)), replace=False)

    sequences = frame[sequence_column].to_numpy()
    valid_sketches = np.stack(
        [_minhash(_kmer_set(str(sequences[i])), n_perm, seed) for i in valid_sample]
    )
    train_sketches = np.stack(
        [_minhash(_kmer_set(str(sequences[i])), n_perm, seed) for i in train_sample]
    )

    # Jaccard estimate = fraction of permutations where the two sketches agree.
    # Chunked so a 2000x2000x128 boolean array is never materialised at once.
    max_similarity = np.zeros(len(valid_sketches), dtype=float)
    chunk = 128
    for start in range(0, len(valid_sketches), chunk):
        block = valid_sketches[start : start + chunk]
        agree = (block[:, None, :] == train_sketches[None, :, :]).mean(axis=2)
        max_similarity[start : start + chunk] = agree.max(axis=1)

    return {
        "is_proxy": True,
        "proxy_method": f"MinHash({n_perm} perm) Jaccard on {PROXY_K}-mers",
        "caveat": (
            "k-mer Jaccard under-reports true sequence identity; a high value "
            "is strong evidence of a near-duplicate, a low value is weaker "
            "evidence of its absence"
        ),
        "fold": fold,
        "n_valid_sampled": int(len(valid_sample)),
        "n_train_sampled": int(len(train_sample)),
        "max": float(max_similarity.max()),
        "mean": float(max_similarity.mean()),
        "median": float(np.median(max_similarity)),
        "p95": float(np.percentile(max_similarity, 95)),
        "p99": float(np.percentile(max_similarity, 99)),
    }


def find_organizer_split(frame: pd.DataFrame) -> str | None:
    """Detect an organiser-provided split column, which would take priority.

    The dataset card lists no split column, but a real file may carry one. If
    it does, using it beats inventing our own, so G3 looks for it and reports
    what it found. Returns the column name or ``None``.
    """
    candidates = ("split", "Split", "fold", "Fold", "partition", "Partition", "set", "Set")
    for name in candidates:
        if name in frame.columns:
            return name
    return None


def label_to_binary(
    frame: pd.DataFrame,
    schema: SchemaConfig | None = None,
    include_non_sig: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Reduce the corpus to the supervised subset and its binary target.

    Returns ``(subset_frame, y, weights)``.

    Default: keep only ``Yes``/``Not``. The card assigns ``Binary Label`` to
    exactly those two and calls the rest "pending", so treating ``noise`` or
    ``non-sig.`` as negatives would be a modelling assumption dressed up as a
    data fact.

    With ``include_non_sig=True`` the ``non-sig.`` rows join as **weighted soft
    negatives** (weight from ``training.soft_negative_weight``). ``noise`` rows
    are never included: the card defines them as clones enriched in the negative
    controls, i.e. assay artifacts, which carry no information about binding.
    """
    schema = schema or load_schema()
    config = load_pipeline_config()
    label_column = schema.column("label")

    binder = schema.label("binder")
    non_binder = schema.label("non_binder")
    non_sig = schema.label("non_significant")

    keep_labels = [binder, non_binder]
    if include_non_sig:
        keep_labels.append(non_sig)

    mask = frame[label_column].isin(keep_labels)
    subset = frame.loc[mask].reset_index(drop=True)

    y = (subset[label_column] == binder).to_numpy().astype(int)
    weights = np.ones(len(subset), dtype=float)
    if include_non_sig:
        soft = float(config["training"]["soft_negative_weight"])
        weights[(subset[label_column] == non_sig).to_numpy()] = soft

    return subset, y, weights


def summarise_label_counts(
    frame: pd.DataFrame, schema: SchemaConfig | None = None
) -> dict[str, int]:
    schema = schema or load_schema()
    counts = frame[schema.column("label")].value_counts(dropna=False)
    return {str(k): int(v) for k, v in counts.items()}


def fold_summary_table(report: SplitIntegrityReport) -> Sequence[dict[str, Any]]:
    """Per-fold rows for the human-readable gate report."""
    return [
        {
            "fold": fold,
            "n_rows": report.fold_sizes[fold],
            "positive_rate": report.fold_positive_rates[fold],
            "deviation": report.fold_positive_rates[fold] - report.global_positive_rate,
        }
        for fold in sorted(report.fold_sizes)
    ]


# ---------------------------------------------------------------------------
# Near-duplicate audit -- the check the cluster grouping does NOT give you
# ---------------------------------------------------------------------------


def _kmer_incidence(sequences: Sequence[str], k: int = PROXY_K) -> Any:
    """Binary sequence x k-mer sparse matrix, for exact Jaccard by multiply."""
    from scipy import sparse

    vocabulary: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for i, sequence in enumerate(sequences):
        text = str(sequence)
        for j in range(max(len(text) - k + 1, 0)):
            index = vocabulary.setdefault(text[j : j + k], len(vocabulary))
            rows.append(i)
            cols.append(index)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(sequences), max(len(vocabulary), 1)),
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix


def true_identity(a: str, b: str) -> float:
    """Sequence identity: ungapped when lengths match, else edit-ratio.

    Not an alignment. For two VHH domains of equal length the ungapped
    comparison *is* the identity; for unequal lengths ``SequenceMatcher``'s
    ratio is a close, cheap stand-in. Both are exact computations on the
    strings, unlike the MinHash proxy, which is why this function exists.

    **Symmetrised deliberately.** ``difflib.SequenceMatcher.ratio`` is *not*
    symmetric: it indexes the second argument and decomposes greedily, so
    ``ratio(a, b) != ratio(b, a)`` for 70.3% of this corpus's unequal-length
    pairs, with gaps up to 0.167 (measured 2026-12-09 over 20,000 sampled
    pairs). An asymmetric identity is not an identity: it made the
    near-duplicate rate depend on which sequence happened to be in the
    validation fold, and it let 5 pairs sit above 0.93 in one direction and
    below it in the other -- enough to break a single-linkage split that is
    supposed to be leak-free by construction.

    The maximum of the two orders is taken, rather than the minimum or the
    mean, for two reasons. It is symmetric, and it is the tighter lower bound
    on the true optimal correspondence: ``SequenceMatcher``'s greedy block
    decomposition can only *under*-report the matchable characters, so the
    larger of two under-estimates is the better estimate. For leakage work that
    direction is also the safe one -- it links more pairs, never fewer.
    """
    if len(a) == len(b):
        if not a:
            return 1.0
        return sum(x == y for x, y in zip(a, b)) / len(a)
    import difflib

    return max(
        difflib.SequenceMatcher(None, a, b).ratio(),
        difflib.SequenceMatcher(None, b, a).ratio(),
    )


def near_duplicate_audit(
    frame: pd.DataFrame,
    assignment: FoldAssignment,
    schema: SchemaConfig | None = None,
    identity_threshold: float = 0.93,
    max_rows: int = 25_000,
) -> dict[str, Any]:
    """How many validation rows have a near-identical TRAINING neighbour?

    This is the question grouping does **not** answer. Grouping by cluster
    guarantees no *cluster* spans folds. It does not guarantee that two
    sequences in *different* clusters are dissimilar -- and with USEARCH's
    greedy centroid clustering they frequently are not: A and B can each be
    under 93% identical to their own centroids while being more than 93%
    identical to each other.

    Measured on the real labelled corpus (2026-12-09): **46.2%** of validation
    rows have a training neighbour at >=93% true identity, and that
    neighbour's label agrees with the truth 98.2% of the time. That is the
    single most important caveat on every performance number in this project,
    so it is computed exactly rather than estimated.

    Exact, not a proxy: 5-mer Jaccard via one sparse matrix multiply picks the
    nearest training neighbour, then :func:`true_identity` scores that pair on
    the strings themselves. Affordable because the supervised corpus is ~19k
    rows; ``max_rows`` subsamples if a future corpus is larger.
    """
    schema = schema or load_schema()
    sequences = frame[schema.column("sequence")].astype(str).to_numpy()
    n_rows = len(sequences)

    rng = np.random.default_rng(0)
    if n_rows > max_rows:
        keep = np.sort(rng.choice(n_rows, size=max_rows, replace=False))
    else:
        keep = np.arange(n_rows)
    kept = set(keep.tolist())

    incidence = _kmer_incidence(sequences[keep])
    position = {int(original): i for i, original in enumerate(keep)}
    sizes = np.asarray(incidence.sum(axis=1)).ravel()

    identities: list[float] = []
    jaccards: list[float] = []
    per_fold: dict[int, dict[str, float]] = {}

    for fold, train_idx, valid_idx in assignment.cv_folds():
        train_rows = [position[i] for i in train_idx.tolist() if i in kept]
        valid_rows = [position[i] for i in valid_idx.tolist() if i in kept]
        if not train_rows or not valid_rows:
            continue
        intersection = (incidence[valid_rows] @ incidence[train_rows].T).toarray()
        union = (
            sizes[valid_rows][:, None] + sizes[train_rows][None, :] - intersection
        )
        jaccard = intersection / np.maximum(union, 1)
        nearest = jaccard.argmax(axis=1)
        best_jaccard = jaccard[np.arange(len(valid_rows)), nearest]

        original_valid = keep[valid_rows]
        original_train = keep[train_rows]
        fold_identity = np.array(
            [
                true_identity(
                    str(sequences[original_valid[i]]),
                    str(sequences[original_train[nearest[i]]]),
                )
                for i in range(len(valid_rows))
            ]
        )
        identities.extend(fold_identity.tolist())
        jaccards.extend(best_jaccard.tolist())
        per_fold[int(fold)] = {
            "n_validation_rows": int(len(valid_rows)),
            "median_identity": float(np.median(fold_identity)),
            "max_identity": float(fold_identity.max()),
            "fraction_above_threshold": float(
                (fold_identity >= identity_threshold).mean()
            ),
        }

    if not identities:
        return {"computed": False, "reason": "no scoreable fold"}

    array = np.array(identities)
    return {
        "computed": True,
        "method": (
            f"nearest training neighbour by exact {PROXY_K}-mer Jaccard, then "
            "true identity on the pair (ungapped, or edit-ratio for unequal "
            "lengths). Exact -- not the MinHash proxy G3 also reports."
        ),
        "identity_threshold": identity_threshold,
        "n_validation_rows_scored": int(len(array)),
        "n_rows_subsampled_to": int(len(keep)),
        "fraction_with_near_identical_training_neighbour": float(
            (array >= identity_threshold).mean()
        ),
        "n_with_near_identical_training_neighbour": int(
            (array >= identity_threshold).sum()
        ),
        "identity_median": float(np.median(array)),
        "identity_p95": float(np.percentile(array, 95)),
        "identity_max": float(array.max()),
        "fraction_identical": float((array >= 0.999).mean()),
        "max_jaccard": float(np.max(jaccards)),
        "per_fold": per_fold,
        "interpretation": (
            "Grouping by cluster guarantees no CLUSTER spans folds; it does "
            "not guarantee that sequences in different clusters are "
            "dissimilar. A high fraction here means performance is partly "
            "nearest-neighbour recall rather than learned sequence "
            "determinants, and every metric should be read with that caveat."
        ),
    }


def nearest_neighbour_scores(
    frame: pd.DataFrame,
    labels: "pd.Series | np.ndarray",
    assignment: FoldAssignment,
    schema: SchemaConfig | None = None,
    k: int = PROXY_K,
) -> np.ndarray:
    """Out-of-fold scores from pure 1-nearest-neighbour recall.

    The score for a validation row is its nearest training neighbour's label
    weighted by their k-mer similarity. There is no fitting and no learning:
    this is a lookup.

    That is exactly why it is worth computing. It puts a number on how much of
    a model's performance is available from "find the most similar training
    sequence and copy its label" -- which, on a corpus where 46% of validation
    rows have a near-identical training neighbour, is most of it. A real model
    is only interesting to the extent it beats this.
    """
    schema = schema or load_schema()
    sequences = frame[schema.column("sequence")].astype(str).to_numpy()
    y = np.asarray(labels).astype(int)
    incidence = _kmer_incidence(sequences, k=k)
    sizes = np.asarray(incidence.sum(axis=1)).ravel()

    scores = np.full(len(y), np.nan, dtype=float)
    for _fold, train_idx, valid_idx in assignment.cv_folds():
        if not len(train_idx) or not len(valid_idx):
            continue
        intersection = (incidence[valid_idx] @ incidence[train_idx].T).toarray()
        union = sizes[valid_idx][:, None] + sizes[train_idx][None, :] - intersection
        jaccard = intersection / np.maximum(union, 1)
        nearest = jaccard.argmax(axis=1)
        best = jaccard[np.arange(len(valid_idx)), nearest]
        scores[valid_idx] = y[train_idx][nearest] * best
    return scores
