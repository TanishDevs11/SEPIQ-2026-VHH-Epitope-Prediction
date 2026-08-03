# Probing the 90%-CV optimism

**Question.** The frozen split groups clones by 90%-identity cluster so no
cluster crosses the train/test boundary (`reports/clustering/`), but blind
leaderboard VHHs will likely be far more diverse than 90% identity to
anything in this corpus. How much of the ~0.9 PR-AUC headline (Trastuzumab
0.918, Pertuzumab 0.885 whole-sequence; higher still with CDR features,
Task 3) is real generalization versus near-duplicate inflation, and how much
should we expect to survive to genuinely novel VHHs?

## Probe 1: coarse cluster-threshold distance (inconclusive by construction)

Every frozen-test clone was checked against `data/processed/clusters/
labeled_clusters_id{90,70,50}.tsv` (Phase 1.5's mmseqs runs) for the loosest
threshold at which it still shares a cluster with some `cv_pool` clone.

| Bucket | n (of 3,874 test clones) |
|---|---|
| Shares a 90%-identity cluster with a training clone | 0 (by construction - the split guarantees this) |
| Shares a 70%-identity cluster with a training clone | 3,816 (98.5%) |
| Shares only a 50%-identity cluster with a training clone | 58 (1.5%) |
| No shared cluster even at 50% identity | 0 |

**This bucketing is a dead end for a per-competitor pessimistic estimate:**
of the 58 clones that fail the 70% threshold, **zero** carry a usable label
for any of the three competitors (checked directly). The absence itself is
a finding, not a null result: it's the direct, quantitative consequence of
Phase 1's headline result that this is a single-alpaca, framework-dominated
corpus where "clustering below ~90% identity mostly measures 'is this a VHH
domain' rather than true clonal relatedness." There is essentially no
sub-70%-identity diversity anywhere in this labeled corpus, held-out or not
- the frozen test set cannot, on its own, probe genuinely novel-VHH
generalization, because nothing in the corpus is that novel relative to
everything else in the corpus.

## Probe 2: continuous nearest-neighbor 3-mer similarity (the real signal)

Since the coarse buckets have no resolution where it matters, this computes
a continuous per-clone distance instead: for every frozen-test clone, the
maximum 3-mer (amino acid) Jaccard similarity to any `cv_pool` clone -
"how close is this test clone's single nearest training relative." This is
**not** the same scale as MMseqs' aligned percent identity (3-mer Jaccard is
a stricter, lower-valued metric for a given true identity - a handful of
substitutions removes many shared 3-mers even between two 95%-identical
sequences), so read it as a within-metric relative ranking, not a percent-
identity number. Range across the 3,874 test clones: 0.259-0.975, median
0.550.

For each competitor, the best config from Task 3 (`random_forest`,
`whole_sequence_plus_cdr`, trained on `cv_pool`) was scored on `frozen_test`
and split by nearest-neighbor similarity:

| Competitor | Overall frozen-test PR-AUC | Low-similarity half PR-AUC (n) | High-similarity half PR-AUC (n) | Spearman(similarity, correct) | Pessimistic estimate (bottom ~20%, n) |
|---|---|---|---|---|---|
| Trastuzumab | 0.946 | 0.945 (n=47) | 0.960 (n=46) | +0.206 | 0.890 (n=18) |
| Pertuzumab | 0.935 | 0.856 (n=51) | 1.000 (n=48) | +0.243 | 0.924 (n=19) |
| RabMAb | 0.514 | 0.428 (n=41) | 0.585 (n=41) | +0.186 | 0.411 (n=16) |

**Every competitor shows the expected direction:** positive Spearman
correlation between nearest-neighbor similarity and correct classification
(0.19-0.24), and the low-similarity half underperforms the high-similarity
half in all three cases. This is the real, if noisy at n~50/half and n~20 in
the pessimistic tail, signal the coarse probe couldn't surface: performance
does measurably degrade as distance from the training pool grows, even
within the narrow similarity range this corpus actually spans (nothing
tested here is anywhere close to what "genuinely novel" would mean on a
blind leaderboard).

Caveats on precision, not direction: these are small subsets (bucket halves
~45-51, pessimistic tails 16-19), so exact PR-AUC values swing with sampling
noise - e.g. Pertuzumab's pessimistic-tail estimate (0.924, n=19) is higher
than its low-similarity-half estimate (0.856, n=51) despite being a more
extreme subset of it, which is noise, not a real reversal. The consistent
part across all three competitors - positive rank correlation, low half
underperforming high half - is the reliable part.

## Honest read: how much of ~0.9 survives to genuinely novel VHHs?

**Some of it, but treat the current headline numbers as an upper bound, not
a leaderboard forecast, especially for Pertuzumab and RabMAb.**

- **Trastuzumab** shows the smallest degradation (0.960 -> 0.945, ~1.5pp)
  across the similarity range this corpus covers - the most robust of the
  three, though still not tested against anything close to a blind
  target's likely divergence.
- **Pertuzumab** shows the largest within-corpus drop (1.000 -> 0.856, ~14pp)
  - a real warning sign that its strong headline number leans partly on
  near-duplicate structure, even before accounting for the corpus's overall
  lack of sub-70%-identity diversity (Probe 1).
- **RabMAb** degrades further from an already-weak baseline (0.585 -> 0.428,
  ~16pp) - consistent with `rabmab_verdict.md`'s finding that RabMAb
  competition is a genuinely harder, more diffuse signal: it is not just
  weaker on average, it is also less robust to novelty than the other two.

Because this corpus cannot produce a held-out subset below ~70% identity
with any usable labels (Probe 1), there is no way to give a rigorous
numeric floor for blind-leaderboard performance from this data alone - the
honest statement is directional, not a corrected point estimate: expect
some real drop from the ~0.9 CV numbers on genuinely novel VHHs, plausibly
larger for Pertuzumab and RabMAb than for Trastuzumab, and do not treat the
Task 3 CV means as a leaderboard forecast.
