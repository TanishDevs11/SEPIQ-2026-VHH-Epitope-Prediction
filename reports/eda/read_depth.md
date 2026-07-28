# Read depth (NGS sequencing depth)

**Phase 1 EDA, Task 3.** Source:
`src/eda/phase1_distributions.py::task3_read_depth`, run against
`data/raw/AVIDa-hHER2.csv` (read-only). Full numeric output:
`reports/eda/task3_read_depth.json`,
`reports/eda/task3_read_depth_log_histogram.csv`. Figure:
`reports/eda/figures/read_depth_distributions.png`.

## 1. Identifying the column

Per `docs/data_inventory.md` §4, the read-depth column is **`total`**
(int64, 0% null): "total NGS reads for this clone across all libraries."
This is the only depth/read-count field in the file; the 26 `Marin-*`
columns are IE-scores (derived statistics), not raw counts.

## 2. Overall distribution — heavy-tailed, log scale required

| Statistic | Value |
|---|---|
| n | 1,843,875 |
| mean | 2.889 |
| median | 1.0 |
| min | 1 |
| max | 23,939 |

The corpus-wide median read count is **1** — the large majority of the 1.84M
clones were seen exactly once in sequencing. This is consistent with the
extreme null rates on the 26 competition-assay columns (Task 4): a clone
needs enough depth to register a read in a specific, low-representation
sublibrary at all, and most clones simply don't have that depth.

## 3. Split by binder status

| Group | n | mean `total` | median `total` | q25 | q75 |
|---|---|---|---|---|---|
| Unlabeled | 1,824,508 | 1.97 | 1.0 | 1.0 | 1.0 |
| Non-binder | 12,051 | 56.96 | 26.0 | 12.0 | 55.0 |
| Binder | 7,316 | 143.66 | 37.0 | 16.0 | 115.0 |

Binders and non-binders both sit far above the unlabeled background on read
depth — expected, since the label-assignment algorithm itself
(`docs/data_inventory.md` §3) requires enough reads to compute a resolvable
IE-score in the first place. Binders in turn run deeper than non-binders
(median 37 vs. 26 reads) — a real, if smaller, distinction from the label
call itself.

## 4. Split by competition-assay availability, and the ~2× bias claim

`docs/g3_verdict.md` states competition-assayed binders carry "roughly 2×
the total NGS read count" of non-assayed binders (median 56 vs. 26).
Recomputed directly here, independent of the earlier analysis:

| Binder subset | n | mean `total` | median `total` |
|---|---|---|---|
| **With** competition data | 3,746 | 192.10 | 56.0 |
| **Without** competition data | 3,570 | 92.83 | 26.0 |
| **Ratio (with / without)** | — | **2.069×** | **2.154×** |

**Confirmed, and quantified precisely: mean ratio 2.069×, median ratio
2.154×.** Both `docs/g3_verdict.md`'s cited figures (192.1/56 vs. 92.8/26)
reproduce exactly from this independent pass over the raw CSV — no
correction needed, only added precision on the ratio itself (previously
described qualitatively as "roughly 2×"; it is 2.07–2.15× depending on
whether mean or median is used).

**Magnitude in context:** this is not a small effect. A clone in the
competition-assayed half of the binder pool has, on average, **more than
double** the sequencing depth of a clone in the non-assayed half. Restricted
to non-binders the same direction holds (competition-assayed non-binders:
mean 117.08, median 55.0 vs. non-assayed: mean 44.96, median 23.0 — ratio
2.60×/2.39×, if anything a *larger* gap than in binders), and even within
the unlabeled background the assayed subset skews deeper (mean 3.50 vs.
1.58, though both remain near the corpus floor since most unlabeled clones
have only 1 read regardless).

**Mechanistic read, unchanged from `docs/g3_verdict.md`:** the
antibody-blocked competition sublibraries are themselves low-representation
(82–96% null per column, Task 4), so only clones with enough baseline
sequencing depth will register a non-null read there at all — this is an
**ascertainment effect from sequencing depth**, not evidence that
higher-abundance clones are biologically more likely to compete. It remains
a real limitation for any Tier 1 classifier: training data is systematically
skewed toward the ~51% of binders with enough depth to be competition-tested,
and generalization to the lower-abundance 48.8% of binders that never
registered a competition read is untested by construction.

## 5. Visual summary

`reports/eda/figures/read_depth_distributions.png`: left panel shows
binder/non-binder/unlabeled read-depth density on a log10 scale (unlabeled
sequences pile up hard at `total`≈1; binder and non-binder both show a broad
hump one to two orders of magnitude higher). Right panel isolates binders
only, competition-assayed vs. not — a clear rightward shift for the
assayed group, visually confirming the ~2× ratio above.
