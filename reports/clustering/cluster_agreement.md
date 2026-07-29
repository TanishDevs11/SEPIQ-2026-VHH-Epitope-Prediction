# Cross-check: MMseqs2 90% clusters vs. the dataset's own `Cluster` column

**Phase 1.5, Task 1.** Source: `src/clustering.py::cross_check_against_dataset_cluster_column()`.
The dataset ships its own clustering (`Cluster`/`#Cluster`/`Cluster_size`
columns, USEARCH at 93% identity, per `docs/data_inventory.md`). Restricted
to the 19,367 labeled clones — the only ones this session clustered — this
compares that clustering against this session's independent MMseqs2
90%-identity clustering. Full numeric output:
`reports/clustering/dataset_cluster_agreement.json` (mirrored from
`data/processed/clusters/dataset_cluster_agreement.json`).

## Result

| Metric | Value |
|---|---|
| Labeled clones compared | 19,367 |
| Adjusted Rand index (ARI) | **0.324** |
| Sampled pairwise co-assignment rate | 99.84% |
| Dataset's own clusters among labeled clones | 12,521 |
| MMseqs2 90% clusters among labeled clones | 8,186 |

**ARI 0.324 is moderate, not spurious, agreement.** The two clusterings use
a different algorithm (MMseqs2 here vs. USEARCH in the shipped data) and a
different identity threshold (90% here vs. 93% shipped) — some
disagreement is expected, and the two do not disagree wildly: both land in
the same "thousands of mostly-small clusters" regime (8,186 vs. 12,521
among the same 19,367 clones), which is qualitatively the opposite of the
mega-cluster collapse seen at 50%/70% in this session's own clustering
(`reports/clustering/redundancy.md`). The 99.84% raw pairwise agreement
number is not the meaningful one on its own — with thousands of small
clusters under both partitions, the overwhelming majority of any two
random clones are "not in the same cluster" under both methods, so raw
agreement is dominated by true-negative agreement; ARI corrects for that
chance level and is the number that should be quoted.

**Read:** this is a sanity check, not a validation requirement — the
session's split design uses this session's own MMseqs2 clustering (with
the vector-tail stripped, which the shipped `Cluster` column's construction
does not document doing), not the shipped `Cluster` column, as the grouping
key for `splits.parquet`. Moderate agreement here is reassuring evidence
that this session's clustering is finding a similar underlying structure
to an independent, differently-parameterized method, not a discrepancy that
needs resolving before proceeding.
