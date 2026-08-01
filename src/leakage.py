"""Phase 1.5, Task 3: quantify the leakage a random split would have caused.

Samples cross-partition (train, test) pairs under two split schemes - a
naive random split of individual clones, and a cluster-grouped split at
each identity threshold - and computes the real pairwise sequence identity
(full global alignment, not the k-mer-prefiltered mmseqs estimate) for each
sampled pair. This is the direct, literal justification for the grouped
design: it shows the identity inflation a random split would have produced.

Read-only against data/raw/. Aggregate-only output (identity distribution
stats) - no sequence pairs or identifiers are written to reports/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices

from src.clustering import (
    CLUSTERS_DIR,
    HIS_TAG_LENGTH,
    ID_COLUMN,
    RAW_DATA_PATH,
    SEQUENCE_COLUMN,
    THRESHOLDS,
    load_cluster_tsv,
    strip_vector_tail,
)

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports" / "clustering"
N_PAIRS = 8000
RANDOM_SEED = 42


def load_labeled_sequences() -> pd.DataFrame:
    """Load labeled clones' tail-stripped sequences, indexed by clone ID."""
    df = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN, "binary_label"])
    df = df[df["binary_label"].notna()].copy()
    df[SEQUENCE_COLUMN] = df[SEQUENCE_COLUMN].apply(
        lambda s: strip_vector_tail(s, HIS_TAG_LENGTH)
    )
    return df.set_index(ID_COLUMN)[SEQUENCE_COLUMN]


def build_aligner() -> PairwiseAligner:
    """Global aligner with BLOSUM62, used only to score sampled pairs (not to cluster)."""
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.mode = "global"
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    return aligner


def percent_identity(aligner: PairwiseAligner, seq_a: str, seq_b: str) -> float:
    """Percent identity of the best global alignment between two sequences."""
    alignment = aligner.align(seq_a, seq_b)[0]
    a_aligned, b_aligned = alignment[0], alignment[1]
    matches = sum(1 for x, y in zip(a_aligned, b_aligned) if x == y and x != "-")
    length = max(len(seq_a), len(seq_b))
    return matches / length


def sample_cross_pairs(
    rng: np.random.Generator,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    n_pairs: int,
) -> list[tuple[str, str]]:
    """Sample n_pairs (train_id, test_id) pairs with replacement."""
    train_sample = rng.choice(train_ids, size=n_pairs, replace=True)
    test_sample = rng.choice(test_ids, size=n_pairs, replace=True)
    return list(zip(train_sample, test_sample))


def identity_stats(values: np.ndarray) -> dict[str, float]:
    """Summarize a distribution of pairwise identities."""
    return {
        "n_pairs": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "pct_above_50": float((values >= 0.50).mean() * 100),
        "pct_above_70": float((values >= 0.70).mean() * 100),
        "pct_above_90": float((values >= 0.90).mean() * 100),
        "pct_above_95": float((values >= 0.95).mean() * 100),
        "n_above_90": int((values >= 0.90).sum()),
        "n_above_95": int((values >= 0.95).sum()),
    }


def random_split_pairs(
    rng: np.random.Generator, clone_ids: np.ndarray, test_frac: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """A naive random (non-grouped) split of individual clone IDs."""
    shuffled = rng.permutation(clone_ids)
    n_test = int(len(shuffled) * test_frac)
    return shuffled[n_test:], shuffled[:n_test]


def cluster_grouped_split_pairs(
    rng: np.random.Generator,
    clusters: pd.DataFrame,
    test_frac: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """A cluster-grouped split: whole clusters assigned to train or test."""
    cluster_ids = clusters["representative_id"].unique()
    shuffled = rng.permutation(cluster_ids)
    n_test = int(len(shuffled) * test_frac)
    test_clusters = set(shuffled[:n_test])
    is_test = clusters["representative_id"].isin(test_clusters)
    train_members = clusters.loc[~is_test, "member_id"].to_numpy()
    test_members = clusters.loc[is_test, "member_id"].to_numpy()
    return train_members, test_members


def main() -> None:
    """Run Task 3: random-split vs cluster-grouped-split identity comparison."""
    sequences = load_labeled_sequences()
    aligner = build_aligner()
    rng = np.random.default_rng(RANDOM_SEED)
    report: dict[str, dict] = {}

    clone_ids = sequences.index.to_numpy()
    train_ids, test_ids = random_split_pairs(rng, clone_ids)
    pairs = sample_cross_pairs(rng, train_ids, test_ids, N_PAIRS)
    identities = np.array(
        [percent_identity(aligner, sequences[a], sequences[b]) for a, b in pairs]
    )
    report["random_split"] = identity_stats(identities)
    print("=== random split (no grouping) ===")
    print(json.dumps(report["random_split"], indent=2))

    for threshold in THRESHOLDS:
        tag = int(threshold * 100)
        clusters = load_cluster_tsv(CLUSTERS_DIR / f"labeled_clusters_id{tag}.tsv")
        train_m, test_m = cluster_grouped_split_pairs(rng, clusters)
        pairs = sample_cross_pairs(rng, train_m, test_m, N_PAIRS)
        identities = np.array(
            [percent_identity(aligner, sequences[a], sequences[b]) for a, b in pairs]
        )
        key = f"cluster_grouped_id{tag}"
        report[key] = identity_stats(identities)
        print(f"=== cluster-grouped split (threshold={threshold}) ===")
        print(json.dumps(report[key], indent=2))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "leakage.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
