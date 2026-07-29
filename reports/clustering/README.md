# Phase 1.5: MMseqs2 clustering, redundancy/leakage diagnosis, frozen splits

**2026-07-29.** Sequence preparation, MMseqs2 clustering of the labeled
clones, redundancy and leakage diagnostics, cluster-aware split design, and
the verification-gated freeze of `data/processed/splits.parquet`. Source
code: `src/clustering.py`, `src/redundancy.py`, `src/leakage.py`,
`src/splitting.py`. Full narrative: `docs/research_log_29_07_26.md`.
`data/raw/` read-only throughout; no sequences or per-clone identifiers are
committed in this directory — the one artifact that does carry per-clone
identifiers, `splits.parquet` itself, is gitignored (see `verification.md`
§3), consistent with every prior Phase 1 report in this project.

## Reports

| Report | Covers |
|---|---|
| [`cluster_agreement.md`](cluster_agreement.md) | Cross-check of this session's MMseqs2 90% clusters against the dataset's own shipped `Cluster` column (USEARCH, 93%) — ARI 0.324, moderate agreement |
| [`redundancy.md`](redundancy.md) | Cluster-size distributions at 90/70/50% identity, and the number that matters most: independent clusters (effective sample size) carrying a labeled binder / non-binder / per-competitor positive |
| [`leakage.md`](leakage.md) | Real pairwise-identity comparison between random-split and cluster-grouped cross-partition pairs — why the bulk distribution looks similar but the near-duplicate tail doesn't |
| [`split_design.md`](split_design.md) | The 90%-identity `StratifiedGroupKFold` design: threshold choice, fold count, held-out test reservation, per-fold balance, the read-depth confound check, and the disclosed per-competitor imbalance |
| [`verification.md`](verification.md) | The Task 5 gate (zero group leakage, every fold non-empty for both classes), independently re-verified against the frozen file, and the freeze itself |

## What this means for the pipeline

**The single most consequential finding this session is that 50% identity
— floated at session start as "the more honest generalization estimate to
novel VHHs" — is not usable as the primary clustering threshold for this
corpus, and 90% is used instead.** Every VHH here shares the same
alpaca-derived, framework-dominated scaffold (one animal, one library), so
sequence identity below ~90% mostly measures "is this a VHH domain" rather
than true clonal relatedness: at 70%/50% identity the 19,367 labeled clones
collapse into 291/24 clusters, two of which absorb 61-62% of all labeled
data (`redundancy.md`), and even a naive *random* split already averages
~70% cross-partition identity because of framework conservation alone
(`leakage.md`). 90% identity is where the labeled set is simultaneously
splittable into balanced groups (8,186 clusters, 77% singletons) and
meaningfully protected against near-duplicate leakage (a 5x reduction in
≥90%-identity cross-partition pairs versus random, with the small residual
risk disclosed rather than hidden).

The frozen split (`data/processed/splits.parquet`, verification-gated per
`verification.md`) is a 5-fold `StratifiedGroupKFold` on that 90%
clustering: fold 0 reserved as a never-tuned-against held-out test set,
folds 1-4 as the CV pool. Binder/non-binder balance across folds is
near-perfect and there is no read-depth confound, but per-competitor
positive counts are **not** evenly distributed across folds (up to a 2.1x
spread) — this is disclosed, not a gate failure, and downstream
per-competitor CV reporting in Phase 2 should carry per-fold n alongside
any metric rather than treat folds as equal-sized for that purpose.
Separately, `redundancy.md`'s effective-sample-size numbers are themselves
a Phase 2 input regardless of split mechanics: per-competitor CV variance
should be reasoned about against ~450-490 independent clusters, not the
2,768-3,024 raw clone counts.

## Deferred beyond this session

Full 1.84M-sequence corpus clustering was benchmarked and found
intractable on this hardware (`docs/research_log_29_07_26.md`, Task 1) —
this session's clustering and the frozen split cover the 19,367 labeled
clones only, which is both the documented minimum requirement and the
scope the split actually needs. A general-purpose whole-corpus redundancy
map (e.g. for future semi-supervised pretraining splits, or checking a
blind target's similarity to labeled clusters) would need a separate
clustering run against the full corpus on different hardware, using the
same tail-stripping and parameter conventions recorded in
`src/clustering.py` for consistency.
