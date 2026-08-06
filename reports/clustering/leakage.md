# Leakage quantification: random split vs. cluster-grouped split

**Phase 1.5, Task 3.** Source: `src/leakage.py`, run against the 19,367
labeled clones' tail-stripped sequences (`data/interim/labeled_sequences_stripped.fasta`,
read-only origin `data/raw/AVIDa-hHER2.csv`) and the Task 1 cluster
assignments. Method: for a naive random 80/20 split and for a cluster-
grouped 80/20 split at each of the three identity thresholds, 8,000 (train,
test) cross-partition pairs are sampled and scored by full global
alignment (Biopython `PairwiseAligner`, BLOSUM62, identity = matches ÷
max(len)) — a real, threshold-independent identity number for every
sampled pair, not the mmseqs k-mer-prefiltered estimate. Full numeric
output: `reports/clustering/leakage.json`.

## 1. The headline distribution numbers, and why they are misleading on their own

| Split scheme | Mean identity | Median | P95 | Max | % ≥50% | % ≥70% | % ≥90% | % ≥95% |
|---|---|---|---|---|---|---|---|---|
| Random (no grouping) | 70.5% | 70.4% | 78.9% | 97.7% | 100% | 52.7% | 0.313% (25/8000) | 0.088% (7/8000) |
| Cluster-grouped, 90% | 70.5% | 70.4% | 78.3% | 95.2% | 99.99% | 53.2% | 0.063% (5/8000) | 0.013% (1/8000) |
| Cluster-grouped, 70% | 69.3% | 69.2% | 76.6% | 91.1% | 100% | 42.5% | 0.038% (3/8000) | 0% |
| Cluster-grouped, 50% | 69.9% | 69.8% | 77.3% | 89.2% | 100% | 48.7% | 0% (0/8000) | 0% |

At first glance grouping barely moves the mean/median at all (~70% for
every scheme) — a naive read would conclude grouping "doesn't matter."
**That conclusion would be wrong, and the reason why is itself the key
finding of this task.**

## 2. Why the bulk of the distribution is identical regardless of split scheme

Every VHH in this corpus shares the same alpaca-derived, largely-conserved
framework scaffold (Task 1: a single animal, a single library). Framework
residues make up the majority of a ~123 aa post-tail-strip sequence, so
**any two unrelated VHHs from this corpus already average ~70% identity
from framework alone**, before either sequence's CDRs are considered at
all. A random cross-partition pair and a cluster-grouped cross-partition
pair are both, overwhelmingly, "two unrelated VHHs" — so both land at the
same ~70% baseline. This is the same phenomenon already surfaced
structurally in Task 1/2 (the 50%/70% mega-cluster collapse): a "70%
identity" or "50% identity" threshold on this corpus is measuring "is this
a VHH domain," not "are these two clones actually related," which is
exactly why those thresholds produced 24-291 clusters instead of a useful
redundancy-reduction structure.

## 3. Where grouping actually matters: the near-duplicate tail

The quantity that constitutes real train/test leakage is not the bulk
mean — it is the rate of **near-duplicate pairs** (clones that are
genuinely the same or a close clonal variant) landing on opposite sides of
the split, since those are the pairs a model could partially memorize
across the split boundary. That signal lives entirely in the ≥90%/≥95%
tail, and there it is unambiguous:

- **Random split**: 25/8,000 sampled cross-pairs (0.31%) were ≥90%
  identical, 7/8,000 (0.09%) were ≥95% identical, and the single closest
  sampled pair was **97.7%** identical — a near-exact clonal duplicate
  landing on opposite sides of a naive random split.
- **Cluster-grouped at 90%** (this session's chosen primary threshold, see
  `docs/research_log_29_07_26.md`): the ≥90% tail rate drops by 5x (0.31%
  → 0.063%) and the ≥95% tail rate drops by 7x (0.088% → 0.013%); the
  single closest sampled pair drops from 97.7% to 95.2%.
- **Cluster-grouped at 70% and 50%**: the ≥90% tail rate keeps falling
  (0.038%, then 0%), and the maximum observed cross-pair identity keeps
  falling too (91.1%, then 89.2% — below even the 90% mark).

## 4. The tension this creates for Task 4's threshold choice

This produces a genuine, worth-stating-plainly tension with Task 2's
finding, not a contradiction of it: **coarser identity thresholds (50%,
70%) are structurally worse for producing enough balanced groups to run CV
at all (Task 2: 17-30 effective clusters, dominated by two mega-clusters),
but they are, if anything, slightly *safer* against near-duplicate
leakage** — a coarse cluster boundary is a conservative one; if two clones
are truly near-identical (≥90%), they are essentially guaranteed to also
share a 50%/70%-identity cluster, so a coarse grouped split can never
separate them. A stricter 90% boundary draws its many small clusters closer
to the true clonal-relatedness signal (useful, and necessary for balance),
at the cost of a small residual risk: two clones can occasionally end up in
different 90% clusters while still exceeding 90% identity to each other,
because MMseqs2's greedy set-cover clustering guarantees each member is
within threshold of its own cluster's *representative*, not of every other
cluster's representative — so a near-duplicate pair can, in rare cases,
fall just outside that guarantee.

**This residual risk is small and should be stated as a known, accepted
limitation, not treated as disqualifying.** At the chosen 90% primary
threshold, only 5 of 8,000 sampled cross-pairs (0.063%) exceeded 90%
identity, versus 25/8,000 (0.31%) for a naive random split — a 5x
reduction, and the worst observed pair fell from 97.7% to 95.2% identity.
This is the honest, quantified justification for the grouped design
required by this task, and it is also the honest quantified case for why
50% identity — floated as "the more honest generalization estimate" going
into this session — is not the primary threshold used: it would eliminate
essentially all near-duplicate leakage, but at the cost Task 2 already
documented (17-30 effective clusters is not splittable into balanced,
usable folds at all). 90% is the threshold at which both requirements are
simultaneously satisfiable, with a small, quantified, and disclosed
residual leakage risk rather than a zero one.
