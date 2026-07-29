# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-07-29 — Phase 1.5 Task 0+1: vector-tail stripping and MMseqs2 clustering

**What happened.** First half of the clustering/split-design session
(`src/clustering.py`): sequence preprocessing for clustering, then MMseqs2
clustering of the labeled clones at 90/70/50% identity. Tasks 2-5
(redundancy diagnostics, leakage quantification, split design, and the
freeze-gated `splits.parquet`) are deferred to the remainder of this
session and not covered here.

**Task 0 — vector-tail stripping.** Direct inspection of the raw corpus
confirmed the terminal 6-mer `HHHHHH` is 100.00% conserved across all
1,843,875 sequences, and the terminal 12-mer `QVTVSSHHHHHH` is also 100.00%
conserved — the 6xHis purification tag is fused directly onto the natural
VHH framework-4 C-terminus with no intervening vector linker. Decision:
strip exactly the last 6 residues before clustering, and nothing else — the
N-terminus (`MAQVQL...`) decays from 100% conservation at 6 residues to
98.24%/95.95% by position 8/10, the ordinary shape of natural
immunoglobulin framework-1 conservation, not an added tag. Cleaned FASTA
written to `data/interim/` (gitignored), never `data/raw/`.

**Task 1 — tooling friction: the Windows mmseqs build's workflow commands
are broken.** `mmseqs cluster`/`easy-cluster`/`linclust` all internally
generate and self-execute a shell script to chain their sub-steps. On this
machine that self-execution fails: the spawned script's `$MMSEQS`
self-reference hard-codes `/usr/bin/mmseqs` instead of resolving the actual
running binary's path, and this session has no write permission to create
that file under the real Git-for-Windows install (confirmed by direct
reproduction, independent of PATH or a co-located `sh.exe`). Workaround:
drive the atomic modules (`createdb`/`prefilter`/`align`/`clust`/
`createtsv`) directly via subprocess, which do not shell out and work
correctly standalone. Full diagnosis recorded in `KNOWN_ISSUES` in
`src/clustering.py` and in `data/processed/clusters/provenance.json`.

**Task 1 — full-corpus clustering is intractable on this hardware.**
Benchmarked before committing to a strategy: a 50,000-sequence subset alone
drove a single `mmseqs prefilter` process to ~11.8 GB RSS without finishing
within 3 minutes, on a 16 GB machine with only 2-4 GB typically free. This
is a genuine property of the data, not a tooling bug — every VHH in this
corpus shares the same alpaca-derived, framework-dominated scaffold (one
animal, one library), so k-mer-level self-similarity is close to universal
across the full 1.84M-sequence pool, and without the cascaded workflow's
redundancy-reduction pre-pass (unavailable per the issue above), a
single-pass all-vs-all run is not affordable in this session's time/memory
budget. Clustering scope was narrowed to the labeled subset only (19,367
clones: 7,316 binder + 12,051 non-binder), which is also, independently,
the minimum the task required ("the labeled clones are what splits must
separate"). At that scale the full prefilter+align+clust pipeline completed
in ~11.3 minutes total across all three thresholds, with <1 GB RSS.

**Headline finding: 50% and 70% identity are not viable grouping
thresholds for this dataset.** Clustering the 19,367 labeled clones
produced 8,186 clusters at 90% identity, but only 291 at 70% and just **24**
at 50%. The collapse is not a mild coarsening — it is dominated by two
mega-clusters at both loose thresholds: at 50%, the top two clusters alone
hold 6,803 + 5,070 = 11,873 clones (61.3% of all labeled data); at 70%, the
top two hold 6,774 + 5,291 = 12,065 clones (62.3%). Any grouped-CV fold
containing one of these mega-clusters would absorb roughly a third of the
entire labeled set by itself, making a balanced split structurally
impossible at 50% or 70%. Only 90% identity gives a usable structure: 8,186
clusters, 6,323 of them singletons (77%), largest cluster 492 clones (2.5%
of the labeled set). This directly overturns the working assumption going
into this session that 50% identity ("the honest generalization estimate to
novel VHHs") could serve as the primary grouping threshold — empirically it
cannot, on this corpus, at this clone count. The threshold decision for the
frozen split (Task 4) will need to reckon with this tradeoff explicitly:
50% is the more honest generalization estimate in principle, but 90% is the
only threshold at which the labeled set is actually splittable.

**Cross-check against the dataset's own `Cluster` column.** The dataset
ships its own clustering (USEARCH, 93% identity). Restricted to the 19,367
labeled clones, MMseqs2's 90% clusters agree with it at ARI = 0.324 (a
sampled pairwise co-assignment rate of 99.84%, which is inflated by
true-negative agreement given both partitions have thousands of small
clusters — ARI is the meaningful number here). Moderate, not spurious,
agreement — consistent with the two methods using a different algorithm
(MMseqs2 vs. USEARCH) and a different identity threshold (90% vs. 93%), not
evidence that either clustering is wrong. The dataset's own clustering
resolves the labeled subset into 12,521 clusters versus MMseqs2's 8,186 at
90% — both in the same "many small clusters" regime that 50%/70% clearly
are not.

**Next:** Task 2 (redundancy diagnostics — effective cluster counts per
label and per competitor, the real sample size after grouping), Task 3
(leakage quantification — random-split vs. cluster-grouped cross-partition
identity), Task 4 (cluster-aware `StratifiedGroupKFold` split design,
informed directly by this session's 50%/70% collapse finding), and Task 5
(the verification gate that must pass before `splits.parquet` is frozen).
