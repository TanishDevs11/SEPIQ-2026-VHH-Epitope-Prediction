# Redundancy diagnostics: cluster-size distributions and effective sample size

**Phase 1.5, Task 2.** Source: `src/redundancy.py`, run against the three
MMseqs2 cluster assignments produced in Task 1
(`data/processed/clusters/labeled_clusters_id{90,70,50}.tsv`) joined to
`data/raw/AVIDa-hHER2.csv` (read-only, `binary_label` + the 10 competition
columns only). Full numeric output: `reports/clustering/redundancy.json`.
Scope: the 19,367 labeled clones only (see `docs/clustering.py`'s
`KNOWN_ISSUES` / `docs/research_log_29_07_26.md` for why the full 1.84M
corpus was not clustered this session).

## 1. Cluster-size distributions

| Threshold | Clusters | Singletons | Singleton % | Largest cluster | Mean size | Median size |
|---|---|---|---|---|---|---|
| 90% | 8,186 | 6,323 | 77.2% | 492 (2.5% of clones) | 2.37 | 1.0 |
| 70% | 291 | 164 | 56.4% | 6,774 (35.0% of clones) | 66.6 | 1.0 |
| 50% | 24 | 1 | 4.2% | 6,803 (35.1% of clones) | 807.0 | 85.5 |

At 90%, the distribution is what a healthy redundancy-reduction clustering
should look like: mostly singletons and small clusters, with a long thin
tail. At 70% and 50% it is not a gradual coarsening of that same shape — a
handful of clusters absorb the majority of the corpus (top two clusters:
61.3% of all labeled clones at 50%, 62.3% at 70%; full size histograms in
the JSON). This is the direct, quantitative version of the qualitative
finding already logged in Task 1: 50%/70% identity is not a meaningful
grouping signal for this single-animal, framework-dominated VHH library —
it mostly just measures "is this a VHH domain," which nearly everything in
the corpus is.

## 2. The number that matters most: effective sample size after grouping

A grouped CV split cannot separate two clones that share a cluster. The
clone count is therefore not the sample size that determines CV variance —
the **number of independent clusters carrying at least one such clone** is.

| Threshold | Binder clones → clusters | Non-binder clones → clusters | Trastuzumab | Pertuzumab | RabMAb |
|---|---|---|---|---|---|
| 90% | 7,316 → **721** (9.9%) | 12,051 → **7,569** (62.8%) | 2,874 → **481** (16.7%) | 2,768 → **457** (16.5%) | 3,024 → **488** (16.1%) |
| 70% | 7,316 → **30** (0.41%) | 12,051 → **287** (2.4%) | 2,874 → **28** (0.97%) | 2,768 → **27** (0.98%) | 3,024 → **26** (0.86%) |
| 50% | 7,316 → **20** (0.27%) | 12,051 → **24** (0.20%) | 2,874 → **17** (0.59%) | 2,768 → **17** (0.61%) | 3,024 → **17** (0.56%) |

(Percentages are the shrinkage ratio: clusters ÷ clones.)

**At 70% and 50% identity, grouped CV is not viable for any of the three
competitors, or even for the binder/non-binder split itself.** 17-30
independent clusters is not enough to build 5 reasonably balanced,
reasonably sized folds — and given the size distribution above, most of
those 17-30 clusters at 50% are themselves enormous and wildly unequal in
size (max 6,803, but a a handful near 1), so even a 2-way split would be
dominated by which side of the split the one or two mega-clusters land on.
This is a structural, not a cosmetic, problem: **it is the direct reason
this session's split design (Task 4) uses 90% identity as the primary
grouping threshold instead of 50%**, despite 50% being the more honest
generalization estimate to genuinely novel VHHs in principle.

**Even at 90% identity, the shrinkage is not negligible.** Binder clones
shrink by an order of magnitude (7,316 → 721 clusters, 9.9%) — non-binders
shrink far less (12,051 → 7,569, 62.8%), consistent with binders being the
selected, clonally-expanded population (panning enriches related binder
lineages; non-binders are closer to the unselected background diversity).
Each competitor's usable-positive population shrinks to roughly one-sixth
of its raw clone count (16.1-16.7%, all three competitors closely matched).
**This means grouped CV variance for any per-competitor binary head will be
governed by an effective n of roughly 450-490, not 2,768-3,024** — high
enough to be workable, but this is a real constraint on Phase 2 model
selection and confidence intervals, not just the binder/non-binder head.
State plainly, as instructed: this is the effective sample size the rest of
the project should reason about, and it should be recorded wherever
per-competitor CV results are reported later, so a future reader does not
mistake fold-to-fold variance driven by ~450 independent clusters for
something else.

## 3. Why non-binders shrink less than binders

Non-binders retain 62.8% of their clone count as independent clusters at
90% identity, versus 9.9% for binders. This is consistent with the assay's
biology, not an artifact: binders are the population selected for and
clonally amplified across panning rounds (the same successful lineage
recurring many times, each recurrence a separate row/clone but the same
near-identical sequence), while non-binders are closer to the library's
unselected background diversity, which is not under the same amplification
pressure. This asymmetry is worth carrying into Phase 2: a binder-focused
sampling or loss-weighting scheme should account for the fact that the
binder population's *effective* diversity is much smaller relative to its
row count than the non-binder population's.
