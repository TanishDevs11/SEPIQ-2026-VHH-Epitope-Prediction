# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-07-29 — Phase 1.5: vector-tail stripping through the frozen split (Tasks 0-5, complete)

**What happened.** The full clustering/split-design session, all six
tasks: sequence preprocessing (`src/clustering.py`), MMseqs2 clustering of
the labeled clones at 90/70/50% identity, redundancy diagnostics
(`src/redundancy.py`), leakage quantification (`src/leakage.py`),
cluster-aware split design (`src/splitting.py::design()`), and the
verification-gated freeze (`src/splitting.py::freeze()`). This is the most
consequential irreversible decision in the project to date —
`data/processed/splits.parquet`, once frozen, is used by every experiment
for the rest of the project — and it is now frozen. Full reports:
`reports/clustering/` (indexed in `reports/clustering/README.md`).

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

**Task 2 — redundancy diagnostics: the effective sample size after
grouping.** A grouped CV split cannot separate two clones sharing a
cluster, so the clone count is not the real sample size — the number of
independent clusters carrying at least one such clone is. At 70%/50%
identity this collapses to 17-30 independent clusters for *every* category
(binder, non-binder, each of the three competitors) — not viable for
grouped CV at all, confirming Task 1's structural finding quantitatively.
At 90%, binders shrink by an order of magnitude (7,316 clones → 721
clusters, 9.9%) while non-binders barely shrink (12,051 → 7,569, 62.8%) —
consistent with binders being the clonally-amplified, panning-selected
population and non-binders being closer to unselected background
diversity. Each competitor's usable-positive population lands around
450-490 independent clusters even at 90% (~16% of its raw clone count,
all three competitors closely matched) — this is the effective n Phase 2
per-competitor CV work should be reasoned about against, not the
2,768-3,024 raw clone counts. Full tables: `reports/clustering/redundancy.md`.

**Task 3 — leakage quantification: a random split's bulk identity looks
almost the same as a grouped split's, and that itself is informative.**
Sampled 8,000 cross-partition (train, test) pairs under a naive random
split and under each threshold's cluster-grouped split, scored by real
global alignment identity (Biopython, BLOSUM62 — not the mmseqs k-mer
estimate). Mean/median identity is ~70% for *every* split scheme, because
framework conservation alone gives any two unrelated VHHs ~70% identity —
the same phenomenon behind Task 1/2's 50%/70% mega-cluster collapse, seen
here from a different angle. The real leakage signal is in the
near-duplicate tail, and there grouping clearly matters: random split put
25/8,000 pairs (0.31%) at ≥90% identity (worst case 97.7% — a near-exact
clonal duplicate split across train/test), versus 5/8,000 (0.063%, worst
case 95.2%) for the chosen 90%-grouped split — a 5x reduction. A genuine
tension worth flagging: coarser thresholds (50%/70%) are, if anything,
*safer* against this specific tail risk (0.038% and 0% respectively),
because a coarse cluster boundary can never separate two truly
near-identical clones — but per Task 2 they are useless for balanced
grouping. 90% is where both requirements (enough balanced groups, and low
— not zero — leakage) are simultaneously satisfiable; the small residual
leakage at 90% is disclosed rather than hidden. Full detail:
`reports/clustering/leakage.md`.

**Task 4 — split design: 90% identity confirmed as the primary threshold,
and it works cleanly.** `StratifiedGroupKFold(n_splits=5)`, groups =
90%-identity cluster ID, stratified by binder label; fold 0 reserved as a
frozen held-out test set never used for tuning, folds 1-4 as the CV pool.
Binder/non-binder balance across folds is close to perfect (1,463-1,464
binders, 2,409-2,411 non-binders in every fold) and the read-depth confound
flagged as a risk in this session's brief did not materialize — median
depth is 28-30 reads in every fold. **Per-competitor positive counts are
not evenly distributed across folds** (Trastuzumab 416-719, Pertuzumab
365-765, RabMAb 484-712 — up to a 2.1x spread), because stratification
targeted the binder label only, not competitor status; no fold has zero for
any competitor, so this does not fail the gate, but it means per-competitor
CV metrics in Phase 2 should be reported alongside per-fold n, not treated
as coming from equal-sized folds. A leave-one-bin-out check (crossing fold
with a 5-bin sequence-length split) confirmed folds don't structurally
preclude it later — 4 of 5 length bins appear in every fold; the shortest
bin has only 4 labeled clones total corpus-wide and missed one fold by
chance, an expected small-N artifact, not a structural exclusion. The
design step reports `gate_would_pass: true` as a preview only;
`splits.parquet` is intentionally not written by this step. Full detail:
`reports/clustering/split_design.md`.

**Task 5 — verification gate passed; the split is frozen.**
`freeze()` deterministically re-ran `design()` (same fixed seed, same
cached MMseqs2 clustering) and independently re-checked the gate — zero
group leakage, every fold non-empty for both classes — before writing
anything. Passed. Independently re-verified again by reading the frozen
`splits.parquet` back from disk fresh, not trusting the in-memory state
from the run that wrote it: 19,367 rows, all unique clone IDs, zero
clusters spanning more than one fold, every fold non-empty for both
classes, and every number identical to Task 4's preview — no drift between
preview and freeze. `data/raw/` was not modified at any point in this
session; `splits.parquet` is gitignored (not committed to git), consistent
with the project's stated intent to track it via DVC later. Full detail:
`reports/clustering/verification.md`.

**Session summary.** The frozen split groups the 19,367 labeled clones by
90%-identity MMseqs2 cluster into 5 `StratifiedGroupKFold` folds (fold 0 =
held-out test, folds 1-4 = CV pool). The primary threshold decision (90%,
not the 50% floated at session start) is the load-bearing finding of this
session and is backed by three independent lines of evidence gathered in
Tasks 1-3: cluster-size collapse at looser thresholds, effective-sample-
size collapse at looser thresholds, and a measured leakage/safety tradeoff
that cuts the other way but is dominated by the first two. Two disclosed,
non-blocking limitations carry forward into Phase 2: per-competitor CV
folds are not evenly sized (up to 2.1x spread — report per-fold n
alongside any per-competitor metric), and per-competitor effective sample
size is ~450-490 independent clusters, not the 2,768-3,024 raw clone
counts (`reports/clustering/redundancy.md`). Full 1.84M-corpus clustering
remains out of scope for this hardware and was not attempted beyond the
labeled subset.

**Next:** Phase 2 (supervision/label construction) can now build on a
frozen, verified, cluster-aware split. Anything that needs whole-corpus
(not just labeled-subset) cluster membership — e.g. semi-supervised
pretraining splits, or comparing a blind target against labeled clusters —
will need a separate full-corpus clustering run on different hardware.
