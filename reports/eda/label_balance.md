# Label balance

**Phase 1 EDA, Task 5.** Source:
`src/eda/phase1_distributions.py::task5_label_balance`, run against
`data/raw/AVIDa-hHER2.csv` (read-only, `label`/`binary_label`/the 10
competition columns only). Full numeric output:
`reports/eda/task5_label_balance.json`. Figure:
`reports/eda/figures/label_balance_funnel_and_competitors.png`.

**Explicitly deferred, per scope:** within-cluster label balance/purity.
That requires cluster membership (`Cluster`/`Cluster_size` columns), which
this session does not compute or read — MMseqs2/clustering is a separate,
later session. Everything below is corpus-wide, not cluster-conditioned.

## 1. The funnel

| Stage | n | % of total corpus |
|---|---|---|
| Total corpus | 1,843,875 | 100% |
| Carries a `label` value | 1,843,875 | 100% |
| Labeled (`Yes` or `Not`, i.e. `binary_label` non-null) | 19,367 | 1.050% |
| — Binders (`Yes`) | 7,316 | 0.397% |
| — Non-binders (`Not`) | 12,051 | 0.654% |
| — `noise` (excluded from `binary_label`) | 746 | 0.040% |
| — `non-sig.` (excluded from `binary_label`) | 1,823,762 | 98.910% |
| Binders with any usable competition data | 3,746 | 0.203% |

Every count reconciles exactly with `docs/g3_verdict.md` and
`docs/data_inventory.md` (total 1,843,875; labeled 19,367; binders 7,316;
non-binders 12,051; competition-usable binders 3,746) — recomputed here
independently from the raw CSV, not copied.

## 2. Binary class balance (binder vs. non-binder, the Tier 2 target)

| | n | % of labeled |
|---|---|---|
| Binder (`Yes`) | 7,316 | 37.78% |
| Non-binder (`Not`) | 12,051 | 62.22% |

**Class ratio: 1 binder : 1.647 non-binders** (equivalently, 0.607 binders
per non-binder). This is a real but mild imbalance — not the severe
1:10-or-worse imbalance that would force aggressive resampling or a
specialized loss; standard class-weighting is likely sufficient for a Tier 2
binder/non-binder head.

## 3. Per-competitor usable-label counts among binders (sizes the Tier 1 target)

Restricted to the 7,316 labeled binders (Tier 1's population, per
`README.md`'s tier table):

| Competitor | Binders with usable data | % of all binders |
|---|---|---|
| Trastuzumab | 2,874 | 39.28% |
| Pertuzumab | 2,768 | 37.83% |
| RabMAb | 3,024 | 41.33% |
| **Any of the three** | **3,746** | **51.20%** |

Reconciles exactly with `docs/g3_verdict.md`'s per-competitor breakdown. All
three competitors have comparable coverage (37.8–41.3%) — no competitor is
so data-starved relative to the others that a per-antibody binary head looks
obviously infeasible, consistent with the existing G3 verdict recommendation
of **three parallel binary heads** rather than one.

**Full overlap structure** (mutually exclusive combinations, sums to 3,746 —
recomputed independently, matches `docs/g3_verdict.md` row for row):

| Has data for | n binders |
|---|---|
| None of the three | 3,570 |
| Trastuzumab + Pertuzumab + RabMAb (all three) | 2,000 |
| Trastuzumab + Pertuzumab only | 400 |
| Trastuzumab + RabMAb only | 274 |
| Pertuzumab + RabMAb only | 246 |
| Trastuzumab only | 200 |
| Pertuzumab only | 122 |
| RabMAb only | 504 |

2,000 binders (27.3% of all binders, 53.4% of competition-usable binders)
have data for all three competitors simultaneously — the population
available for any future cross-competitor route-disagreement or
uncertainty-calibration work (`README.md` Phase 8B).

## 4. Corpus-wide competition coverage, for context

Not restricted to binders — how much of the *whole* corpus carries any
competition-assay signal, regardless of binder status:

| | n | % of total corpus |
|---|---|---|
| Any competition data, whole corpus | 371,978 | 20.17% |
| Any competition data, restricted to labeled clones (`Yes`/`Not`) | 5,751 | — |
| Any competition data, restricted to binders only | 3,746 | — |

As `docs/g3_verdict.md` explains, 371,978 and 5,751 are not the Tier 1
number — a competition measurement on an unlabeled or non-binder row has no
confirmed binder to spatially localize. 3,746 (binders with data) remains
the correct Tier 1 headline figure; reproduced here for completeness so a
reader of this report alone has the full context without cross-referencing.

## 5. Visual summary

`reports/eda/figures/label_balance_funnel_and_competitors.png`: left panel
is the funnel above on a log-x scale; right panel shows the three
per-competitor usable-binder counts against the n=7,316 binder total
(dashed line), visually confirming the near-even 3-way split.

## 6. Deferred to the clustering session

- Within-cluster label purity (does a cluster mix binders and non-binders,
  or is label status cluster-homogeneous?) — requires `Cluster`/`Cluster_size`.
- Cluster-size-weighted class balance (is the 37.8/62.2 split stable if
  reweighted by inverse cluster size, per `README.md` P2's
  cluster-balanced sampling principle?) — requires cluster membership.
- Per-cluster competition coverage (are the 3,746 competition-usable binders
  concentrated in a few large clusters, or spread out?) — requires cluster
  membership.

None of these were computed or approximated this session, per the explicit
scope instruction not to run clustering to produce them.
