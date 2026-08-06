"""Clusters the VHH sequence pool to support representative sampling and CV splits.

Phase 1.5: MMseqs2 clustering, redundancy diagnosis, and cluster-aware split design.

Preprocessing decision (Task 0)
--------------------------------
Every one of the 1,843,875 sequences carries an invariant, vector-derived
6xHis purification tag as its literal last 6 residues (verified directly:
the terminal 6-mer is ``HHHHHH`` in 100.00% of rows, and the terminal 12-mer
``QVTVSSHHHHHH`` is also 100.00% conserved, confirming the tag is fused
directly onto the natural VHH framework-4 C-terminus with no intervening
vector linker). This tag is expression-construct cargo, not repertoire
signal: leaving it in place would inflate every pairwise identity score by a
fixed amount, independent of how related two VHHs actually are, which biases
clustering toward *under*-splitting (falsely inflates apparent identity,
pulling unrelated clones into the same cluster).

The N-terminus (``MAQVQL...``) is NOT stripped: it is 100% conserved only at
the first 6 residues and decays to 98.24%/95.95% conservation by position
8/10, which is the ordinary shape of natural immunoglobulin framework-1
conservation (VHH domains overwhelmingly start ``(E/Q)VQLVESGGG...``), not a
fixed-length added tag. There is no evidence of a signal peptide or
N-terminal affinity tag in this data (the README does not mention one, and
the decay pattern is inconsistent with a spliced-in constant element).

Decision: strip exactly the last 6 residues (the 6xHis tag) from every
sequence before clustering. Nothing else is trimmed. The cleaned sequences
are written to ``data/interim/`` (gitignored, never ``data/raw/``).
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = REPO_ROOT / "data" / "raw" / "AVIDa-hHER2.csv"
INTERIM_DIR = REPO_ROOT / "data" / "interim"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
CLUSTERS_DIR = PROCESSED_DIR / "clusters"
MMSEQS_BIN = REPO_ROOT / "tools" / "mmseqs" / "bin" / "mmseqs.exe"

HIS_TAG_LENGTH = 6
ID_COLUMN = "#ONU ID"
SEQUENCE_COLUMN = "sequence"

# Labeled-subset-only, not full corpus (Task 1 feasibility note)
# --------------------------------------------------------------
# The full corpus (1,843,875 sequences) was benchmarked and found
# intractable on this machine (16 GB RAM, ~2-4 GB free in practice): a
# 50,000-sequence subset alone drove a single `mmseqs prefilter` process to
# ~11.8 GB RSS and did not finish within 3 minutes. This is a genuine
# property of the data, not a tooling bug: every VHH in this corpus shares
# the same alpaca-derived, framework-dominated scaffold (single animal,
# single library), so k-mer-level self-similarity is close to universal
# across the whole 1.84M-sequence pool. Standard MMseqs2 handles that via
# its cascaded `cluster`/`linclust` workflows, which reduce redundancy in
# fast early passes before the expensive alignment step - but those
# workflows spawn an embedded shell script at runtime, and this Windows
# build's self-path-detection for that spawned script is broken (it hard
# codes `/usr/bin/mmseqs`, a path this session has no permission to write
# to; see KNOWN_ISSUES below, also recorded verbatim in
# data/processed/clusters/provenance.json). Atomic modules (createdb/prefilter/align/clust/
# createtsv) work correctly standalone and are what this module drives
# directly - but without the cascaded workflow's redundancy pre-reduction,
# a single-pass all-vs-all run over 1.84M near-identical sequences is not
# affordable in this session's time/memory budget.
#
# Per the task's own fallback clause, clustering is therefore run on the
# labeled subset only (19,367 clones: 7,316 binder + 12,051 non-binder) -
# this *is* the minimum bar ("at minimum ALL labeled clones must be
# clustered"), and it is exactly the set the frozen split needs to group.
# At this scale (19,367 sequences) the full prefilter+align+clust pipeline
# completed in ~4 minutes per identity threshold with <1 GB RSS. The
# tradeoff this choice accepts: cluster membership here is defined purely
# by identity among labeled clones, not by identity against the full 1.84M
# unlabeled pool, so a labeled clone whose only close relative is unlabeled
# will appear as its own singleton cluster. That is the correct behavior
# for a supervised train/test grouping (unlabeled neighbors cannot leak
# supervised signal across a fold boundary), so it does not compromise the
# split's validity - it just means this session's clustering artifacts
# cannot be reused as a general-purpose whole-corpus redundancy map without
# re-running against the full pool later, on different hardware.
KNOWN_ISSUES = [
    "This mmseqs 18-8cc5c Windows build's `cluster`/`easy-cluster`/`linclust` "
    "workflow commands internally generate and self-execute a shell script "
    "(e.g. cascaded_clustering.sh) to chain their sub-steps. The spawned "
    "script's $MMSEQS self-reference hard-codes '/usr/bin/mmseqs' instead of "
    "resolving the actual running binary's path, and this session has no "
    "write permission to create that file under the real Git-for-Windows "
    "install. Confirmed via direct reproduction: the script fails with "
    "\"/usr/bin/mmseqs: No such file or directory\" regardless of PATH or a "
    "co-located sh.exe. Workaround adopted: drive the atomic mmseqs modules "
    "(createdb, prefilter, align, clust, createtsv) directly via subprocess "
    "in run_clustering_pipeline() below, which do not shell out and were "
    "confirmed to work correctly standalone.",
    "Full 1.84M-sequence corpus clustering is intractable on this machine: "
    "a 50,000-sequence subset alone drove `mmseqs prefilter` to ~11.8 GB "
    "RSS without finishing in 3 minutes, on a 16 GB machine with only "
    "2-4 GB typically free. This is a data property (near-universal "
    "framework-level k-mer similarity across a single-animal, "
    "single-scaffold VHH library), not a tooling bug. Clustering scope was "
    "narrowed to the labeled subset (19,367 clones) accordingly - see the "
    "module docstring above for the full reasoning and its consequences.",
]

LABELED_FASTA_PATH = INTERIM_DIR / "labeled_sequences_stripped.fasta"
THRESHOLDS = (0.9, 0.7, 0.5)
DEFAULT_MAX_SEQS = 1000
DEFAULT_SENSITIVITY = 4.0
DEFAULT_COVERAGE = 0.8
DEFAULT_COV_MODE = 0
DEFAULT_CLUSTER_MODE = 0
DEFAULT_EVALUE = 0.001
DEFAULT_THREADS = 4


def load_id_sequence(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load only the clone-ID and sequence columns from the raw dataset."""
    return pd.read_csv(path, usecols=[ID_COLUMN, SEQUENCE_COLUMN])


def strip_vector_tail(sequence: str, tail_length: int = HIS_TAG_LENGTH) -> str:
    """Remove the universal vector-derived C-terminal tag from one sequence."""
    return sequence[:-tail_length] if tail_length else sequence


def write_fasta(
    df: pd.DataFrame,
    out_path: Path,
    id_column: str = ID_COLUMN,
    sequence_column: str = SEQUENCE_COLUMN,
) -> Path:
    """Write a dataframe of (id, sequence) pairs as a FASTA file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="\n") as handle:
        for clone_id, sequence in zip(df[id_column], df[sequence_column]):
            handle.write(f">{clone_id}\n{sequence}\n")
    return out_path


def prep_clustering_fasta(
    out_path: Path = INTERIM_DIR / "sequences_stripped.fasta",
    tail_length: int = HIS_TAG_LENGTH,
) -> Path:
    """Load the full corpus, strip the vector tail, and write a clustering FASTA."""
    df = load_id_sequence()
    df = df.copy()
    df[SEQUENCE_COLUMN] = df[SEQUENCE_COLUMN].apply(
        lambda s: strip_vector_tail(s, tail_length)
    )
    return write_fasta(df, out_path)


def prep_labeled_fasta(
    out_path: Path = LABELED_FASTA_PATH,
    tail_length: int = HIS_TAG_LENGTH,
) -> Path:
    """Load only labeled clones (binary_label not null), strip the tail, write FASTA."""
    labeled = load_labeled_sequences_stripped(tail_length)
    return write_fasta(labeled, out_path)


def load_labeled_sequences_stripped(
    tail_length: int = HIS_TAG_LENGTH,
) -> pd.DataFrame:
    """Load labeled clones (binary_label not null) with the vector tail
    stripped, as an in-memory (id, sequence) frame rather than a FASTA file.

    This is the shared sequence source for any Phase 3+ per-clone module
    (features, VHH numbering, ...) that needs actual sequences: labels.parquet
    itself carries no `sequence` column by design (Phase 2 scope), so those
    modules join back to data/raw/ on ID_COLUMN via this function rather than
    each re-deriving their own labeled/stripped subset - keeps exactly one
    strip_vector_tail() call site for this row scope, matching prep_labeled_fasta().
    """
    df = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN, "binary_label"])
    labeled = df[df["binary_label"].notna()].copy()
    labeled[SEQUENCE_COLUMN] = labeled[SEQUENCE_COLUMN].apply(
        lambda s: strip_vector_tail(s, tail_length)
    )
    return labeled[[ID_COLUMN, SEQUENCE_COLUMN]].reset_index(drop=True)


def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """Run a subprocess command, raising with captured output on failure."""
    result = subprocess.run(
        cmd, capture_output=True, text=True, check=False, **kwargs
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    hasher = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def mmseqs_version(mmseqs_bin: Path = MMSEQS_BIN) -> str:
    """Return the mmseqs binary's version string."""
    result = run([str(mmseqs_bin), "version"])
    return result.stdout.strip()


def run_clustering_pipeline(
    fasta_path: Path,
    work_dir: Path,
    thresholds: tuple[float, ...] = THRESHOLDS,
    mmseqs_bin: Path = MMSEQS_BIN,
    threads: int = DEFAULT_THREADS,
    max_seqs: int = DEFAULT_MAX_SEQS,
    sensitivity: float = DEFAULT_SENSITIVITY,
    coverage: float = DEFAULT_COVERAGE,
    cov_mode: int = DEFAULT_COV_MODE,
    cluster_mode: int = DEFAULT_CLUSTER_MODE,
    evalue: float = DEFAULT_EVALUE,
) -> dict[float, Path]:
    """Run createdb + prefilter once, then align/clust/createtsv per threshold.

    Prefilter (the k-mer candidate-generation step) does not depend on the
    identity threshold, so it is computed once and reused for every
    threshold in ``thresholds`` - only the cheaper align/clust/createtsv
    steps are repeated. Returns a dict mapping threshold -> cluster TSV path
    (columns: representative_id, member_id, one row per member).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = str(mmseqs_bin)

    db = work_dir / "input"
    if not (work_dir / "input.dbtype").exists():
        run([mmseqs_bin, "createdb", str(fasta_path), str(db), "-v", "1"])

    pref = work_dir / "pref"
    if not (work_dir / "pref.dbtype").exists():
        run(
            [
                mmseqs_bin, "prefilter", str(db), str(db), str(pref),
                "-s", str(sensitivity),
                "--max-seqs", str(max_seqs),
                "--threads", str(threads),
                "-v", "2",
            ]
        )

    tsv_paths: dict[float, Path] = {}
    for threshold in thresholds:
        tag = f"{int(threshold * 100)}"
        aln = work_dir / f"aln_{tag}"
        clu = work_dir / f"clu_{tag}"
        tsv = work_dir / f"clu_{tag}.tsv"

        if not (work_dir / f"aln_{tag}.dbtype").exists():
            run(
                [
                    mmseqs_bin, "align", str(db), str(db), str(pref), str(aln),
                    "--min-seq-id", str(threshold),
                    "-c", str(coverage),
                    "--cov-mode", str(cov_mode),
                    "-e", str(evalue),
                    "--threads", str(threads),
                    "-v", "2",
                ]
            )
        if not (work_dir / f"clu_{tag}.dbtype").exists():
            run(
                [
                    mmseqs_bin, "clust", str(db), str(aln), str(clu),
                    "--cluster-mode", str(cluster_mode),
                    "--threads", str(threads),
                    "-v", "2",
                ]
            )
        if not tsv.exists():
            run(
                [
                    mmseqs_bin, "createtsv", str(db), str(db), str(clu), str(tsv),
                    "-v", "1",
                ]
            )
        tsv_paths[threshold] = tsv

    return tsv_paths


def load_cluster_tsv(tsv_path: Path) -> pd.DataFrame:
    """Load an mmseqs createtsv cluster file as (representative_id, member_id)."""
    return pd.read_csv(
        tsv_path, sep="\t", header=None, names=["representative_id", "member_id"]
    )


def write_provenance(
    out_path: Path,
    fasta_path: Path,
    thresholds: tuple[float, ...],
    params: dict[str, Any],
    mmseqs_bin: Path = MMSEQS_BIN,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a provenance JSON documenting exactly how clusters were produced."""
    record = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mmseqs_version": mmseqs_version(mmseqs_bin),
        "mmseqs_release_tag": "18-8cc5c",
        "input_fasta": str(fasta_path.relative_to(REPO_ROOT)),
        "input_fasta_sha256": file_sha256(fasta_path),
        "input_sequence_count": sum(
            1 for line in fasta_path.open() if line.startswith(">")
        ),
        "thresholds": list(thresholds),
        "params": params,
    }
    if extra:
        record.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2))
    return out_path


def cross_check_against_dataset_cluster_column(
    mmseqs_tsv_path: Path, threshold_label: str = "90"
) -> dict[str, Any]:
    """Compare MMseqs2 clusters to the dataset's own `Cluster` column (93% USEARCH).

    Restricted to labeled clones (the only ones this session clustered).
    Reports the adjusted Rand index (chance-corrected co-assignment
    agreement between the two partitions) plus a simple, human-readable
    pairwise co-assignment rate.
    """
    from sklearn.metrics import adjusted_rand_score

    dataset_clusters = pd.read_csv(
        RAW_DATA_PATH, usecols=[ID_COLUMN, "binary_label", "Cluster"]
    )
    dataset_clusters = dataset_clusters[dataset_clusters["binary_label"].notna()]

    mmseqs_clusters = load_cluster_tsv(mmseqs_tsv_path)

    merged = dataset_clusters.merge(
        mmseqs_clusters, left_on=ID_COLUMN, right_on="member_id", how="inner"
    )
    ari = adjusted_rand_score(merged["Cluster"], merged["representative_id"])

    # Simple co-assignment rate on a random sample of pairs (pairwise
    # comparison over all ~19k^2 pairs is unnecessary; a sample estimates
    # the same quantity ARI already chance-corrects).
    rng = pd.Series(merged.index).sample(
        n=min(5000, len(merged)), random_state=42
    ).to_numpy()
    sample = merged.iloc[rng].reset_index(drop=True)
    rng2 = pd.Series(merged.index).sample(
        n=min(5000, len(merged)), random_state=43
    ).to_numpy()
    sample2 = merged.iloc[rng2].reset_index(drop=True)
    same_dataset = (sample["Cluster"].to_numpy() == sample2["Cluster"].to_numpy())
    same_mmseqs = (
        sample["representative_id"].to_numpy() == sample2["representative_id"].to_numpy()
    )
    co_assignment_rate = float((same_dataset == same_mmseqs).mean())

    return {
        "threshold": threshold_label,
        "n_labeled_clones_compared": int(len(merged)),
        "adjusted_rand_index": float(ari),
        "sampled_pair_agreement_rate": co_assignment_rate,
        "n_dataset_clusters_among_labeled": int(merged["Cluster"].nunique()),
        "n_mmseqs_clusters_among_labeled": int(merged["representative_id"].nunique()),
    }


def main() -> None:
    """Run Task 0 (FASTA prep) and Task 1 (clustering) on the labeled subset."""
    prep_clustering_fasta()
    labeled_fasta = prep_labeled_fasta()
    print(f"Wrote labeled-subset FASTA to {labeled_fasta}")

    work_dir = CLUSTERS_DIR / "_mmseqs_work"
    params = dict(
        max_seqs=DEFAULT_MAX_SEQS,
        sensitivity=DEFAULT_SENSITIVITY,
        coverage=DEFAULT_COVERAGE,
        cov_mode=DEFAULT_COV_MODE,
        cluster_mode=DEFAULT_CLUSTER_MODE,
        evalue=DEFAULT_EVALUE,
        threads=DEFAULT_THREADS,
    )
    start = time.time()
    tsv_paths = run_clustering_pipeline(labeled_fasta, work_dir, THRESHOLDS, **params)
    elapsed = time.time() - start

    for threshold, tsv_path in tsv_paths.items():
        dest = CLUSTERS_DIR / f"labeled_clusters_id{int(threshold * 100)}.tsv"
        dest.write_bytes(tsv_path.read_bytes())
        print(f"threshold={threshold}: wrote {dest}")

    agreement = cross_check_against_dataset_cluster_column(
        CLUSTERS_DIR / "labeled_clusters_id90.tsv", "90"
    )
    print("=== Agreement vs dataset Cluster column (93% USEARCH) ===")
    print(json.dumps(agreement, indent=2))
    (CLUSTERS_DIR / "dataset_cluster_agreement.json").write_text(
        json.dumps(agreement, indent=2)
    )

    write_provenance(
        CLUSTERS_DIR / "provenance.json",
        labeled_fasta,
        THRESHOLDS,
        params,
        extra={
            "elapsed_seconds": elapsed,
            "scope": "labeled_subset_only",
            "dataset_cluster_agreement": agreement,
            "known_issues": KNOWN_ISSUES,
        },
    )
    print(f"Clustering complete in {elapsed:.1f}s. Provenance written.")


if __name__ == "__main__":
    main()
