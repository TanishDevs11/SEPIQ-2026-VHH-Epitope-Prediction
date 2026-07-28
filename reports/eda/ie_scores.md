# IE-score distributions

**Phase 1 EDA, Task 4 — the most decision-relevant task this session.**
Source: `src/eda/phase1_distributions.py::task4_ie_scores`, run against
`data/raw/AVIDa-hHER2.csv` (read-only, one column at a time, streaming
aggregation — no 1.84M-row frame ever materialized). Full numeric output:
`reports/eda/task4_ie_scores.json`, histogram bins:
`reports/eda/task4_ie_score_histograms.csv`. Figure:
`reports/eda/figures/ie_score_ridge_by_competitor.png`. Column-to-competitor
mapping and sign convention: `docs/assay_dictionary.md`.

## Headline finding: every individual IE-score column is cleanly bimodal — the aggregate's "unimodal" shape washes it out

`docs/g3_verdict.md` (§"Distribution shape (G4 cross-reference)") states
"all six panels are unimodal — a sharp single peak just below 0" based on
`reports/figures/g4_competition_ie_score_distribution.png`, which plots the
full `[-500, 500]` clamp-inclusive range. **At that resolution a bimodal
split concentrated within roughly `[-3, +3]` is invisible — both peaks
collapse into what looks like one spike near zero.** This is not a
contradiction between the two analyses; it is a resolution artifact of
plotting the full clamp range. Re-examined here at fine resolution
(120 bins trimmed to each column's own 0.5th–99.5th percentile, clamp mass
reported separately, never re-included in the shape analysis):

**26 of 26 raw `Marin-*` columns are multimodal** (prominence-based peak
detection on the trimmed histogram; see Methodology below) — the overwhelming
majority resolve to exactly **2 dominant peaks**, a handful to 3. This is
visible directly in the ridge plot
(`reports/eda/figures/ie_score_ridge_by_competitor.png`): every one of the
26 rows shows the same two-spike comb shape, regardless of competitor,
control, or baseline category.

**Why: the raw IE-score is a near-discrete quantity, not a smooth
continuum.** IE-score = ln(p-value) from a chi-square test on tiny integer
NGS read counts (corpus-wide median `total` reads = 1, Task 3). With such
small counts, the chi-square statistic can only take a small number of
achievable values, so the resulting p-value — and therefore the IE-score —
clusters at a handful of exact, repeated floating-point values rather than
varying smoothly. Directly verified per column (`top-K value concentration`,
computed via exact value grouping, independent of any histogram binning
choice):

| Column (example) | n unique values | Top-1 value | Top-2 cumulative |
|---|---|---|---|
| `Marin-Her2_Trastuzumab_C3_37C-1st-B` | 405 | 49.6% | **88.3%** |
| `Marin-Her2_RabMAb_C3_37C-1st-B` | 462 | 45.0% | **86.6%** |
| `Marin-NC1_37C-1st-B` | 196 | 47.1% | **91.6%** |

Across all 26 raw columns, the **top 2 exact values alone cover 78.8%–91.7%
of every column's non-null mass** (full table in the JSON). This is not
"approximately bimodal" — it is two dominant discrete score levels covering
the vast majority of every column, plus a long thin tail of rarer levels
from clones with slightly higher read counts. Mechanistically this tracks a
roughly binary event per sublibrary — "did this clone register at the
minimum detectable count in this specific rare condition, or not" — rather
than a graded, continuously-varying enrichment signal.

**Skew/kurtosis are not meaningful summary statistics for these columns**
(reported in the JSON for completeness, but skew magnitudes of ±20 to ±300
are themselves symptoms of the near-discrete, heavily-tied data, not a
sign of a smooth heavy-tailed shape). Top-K value concentration and the
peak count are the metrics that actually characterize the shape here.

## The aggregates hide a second, independent artifact: a fake "0.0"

Investigating `target_IE_score` and `background_IE_score` specifically
(both documented as 0% null, per `docs/data_inventory.md`) surfaced a
**previously undocumented data-integrity finding**: their `0.0` value is not
a measured neutral score — it is a **default emitted when literally none of
the row's constituent per-sublibrary columns had data**, verified by a
clean cross-tabulation against the source columns:

| Aggregate | Rows with `value == 0.0` **and** zero non-null source columns | Rows with `value == 0.0` **and** ≥1 non-null source column | Rows with `value != 0.0` **and** zero non-null source columns |
|---|---|---|---|
| `target_IE_score` | 965,175 (100% of all `==0.0` rows) | **0** | **0** |
| `background_IE_score` | 528,535 (100% of all `==0.0` rows) | **0** | **0** |

The split is exact — 0 rows in either off-diagonal cell — confirming `0.0`
is a **clean missingness sentinel**, not a real "no net enrichment"
measurement: **52.3% of `target_IE_score`** and **28.7% of
`background_IE_score`** are this artifact, not data. Since the aggregation
rule (`docs/assay_dictionary.md` §2) is "most-negative-wins if any negative,
else largest-positive" over the constituent columns, a row with zero
constituent values apparently falls through to a hardcoded `0.0` default
rather than propagating a null — which is why the file's stated "0% null"
for these two columns is technically true but substantively misleading for
about a third to half of their rows.

**Consequence for the aggregate's own "unimodal" read:** over half of
`target_IE_score`'s mass at/near zero is this artifact, not a real
biological peak. Re-running the modality analysis **excluding the sentinel
rows** (i.e., only on rows where a target-condition sublibrary actually had
data):

| Aggregate | n (sentinel excluded) | Median | Peaks detected | Modality |
|---|---|---|---|---|
| `target_IE_score` | 878,700 | −0.355 | 2 | multimodal |
| `background_IE_score` | 1,315,340 | −0.364 | 3 | multimodal |

**The aggregates remain multimodal even after removing the artifact** — so
this is not the sole explanation for the discrepancy with `g3_verdict.md`;
the underlying per-condition discreteness (above) is the primary driver, and
the sentinel-zero issue is a compounding, independent problem specific to
the two aggregate columns.

## Per-column reference table (selected fields; full table in the JSON)

| Column | Category | n non-null | Median | IQR | Top-2 mass | Clamp % | Modality |
|---|---|---|---|---|---|---|---|
| `Marin-NC1_37C-1st-B` | control | 83,356 | 0.292 | 1.001 | 91.6% | 0.000% | bimodal |
| `Marin-Her2_37C-1st-B` | HER2 baseline | 77,954 | 0.468 | 0.999 | 91.0% | 0.000% | bimodal |
| `Marin-Her2_Trastuzumab_C1_37C-1st-B` | Trastuzumab | 78,345 | 0.448 | 1.004 | 91.4% | 0.000% | bimodal |
| `Marin-Her2_Trastuzumab_C3_37C-1st-B` | Trastuzumab | 82,242 | 0.695 | 1.058 | 88.3% | 0.001% | bimodal |
| `Marin-Her2_Pertuzumab_C3_37C-1st-B` | Pertuzumab | 86,096 | 0.687 | 1.054 | 88.5% | 0.000% | bimodal |
| `Marin-Her2_RabMAb_C3_37C-1st-B` | RabMAb | 88,694 | −0.050 | 1.068 | 86.6% | 0.000% | bimodal |
| `background_IE_score` | control (agg.) | 1,843,875 | −0.345 | 0.376 | 36.0% | 0.000% | multimodal (4 peaks) |
| `target_IE_score` | HER2 (agg.) | 1,843,875 | 0.000 | 0.355 | 57.8% | 0.001% | multimodal (4 peaks) |

**Clamp usage is negligible everywhere** (`-500`/`+500`): at most 0.003% of
any individual column's non-null values sit at the clamp. `docs/data_inventory.md`
correctly notes the clamp is *reached* (column ranges span exactly
`[-500, 500]`), but this refines that: the clamp is reached by only a
handful of rows per column, not a meaningful mass — it does not drive the
shape of any distribution analyzed here.

## What this means for the Phase 2 supervision question

The task framing asks one question: **does any assay column present a
natural cutoff for a "competes / doesn't" call, or does the shape argue for
regression (Option B)?** The honest answer, sharpened by this session, is
**neither framing fits cleanly, for a new reason** — the data is not a
smooth continuum with or without a valley, it is a **near-discrete,
2-level-dominant comb**:

- **Against pure regression (Option B) as previously scoped:** a smooth
  continuous target implicitly assumes graded variation is meaningful signal
  throughout its range. Here, 79–92% of each raw column's mass sits at just
  2 exact values — most of the "continuous" range is a sparse tail of rare
  discrete levels from higher-read-count clones, not a densely populated
  continuum. Standard regression losses (MSE) implicitly weight that sparse
  tail as if it were as reliable as the dominant levels, which it is not
  (rare levels come from far fewer supporting reads).
- **For a threshold-based call, but not from the raw column's own valley:**
  the strong 2-level concentration *does* suggest a natural low-cardinality
  structure exists — but the two dominant per-column values (e.g.
  Trastuzumab_C3: 0.695 at 49.6%, −0.363 at 38.7%) straddle zero in a way
  that plausibly reflects "did the clone clear the minimum read-count
  threshold for this specific blocked sublibrary at all," which is
  substantially about depth (Task 3), not purely about competition binding.
  A threshold set naively on one raw column's own two peaks would likely be
  rediscovering the read-depth split, not the biological competition
  signal — reinforcing `docs/assay_dictionary.md`'s existing finding that
  raw-column comparisons must be baseline-differenced, not read in
  isolation.
- **The existing Hybrid (D) recommendation in `docs/supervision_strategy.md`
  gets stronger, not weaker.** Multi-task regression on **baseline-differenced**
  scores (blocked-arm minus matched same-phase/same-cycle `Her2` baseline,
  per `docs/assay_dictionary.md` §2a) was already the top-ranked option
  before this session; the discreteness finding here is a concrete reason
  why: differencing against a matched baseline is what has a chance of
  cancelling the shared "did this clone have enough reads in this specific
  low-representation library" artifact that both the raw column *and* its
  matched baseline inherit from the same phase/cycle/depth structure. A
  Phase 2 threshold, if one is still wanted downstream, should be set **on
  the differenced score's distribution**, not on any raw column's own
  two-peak split — that raw-column split is now a documented, characterized
  artifact, not a discovery worth thresholding on directly.
- **Do not use `target_IE_score`/`background_IE_score` as regression
  targets or features without first excluding or explicitly encoding the
  `0.0` missingness sentinel.** Any Phase 2 or later code path that reads
  these two columns must treat `0.0` as "no measurement," not "neutral
  score" — using it as-is would silently inject 52.3%/28.7% synthetic
  zero-valued "data points" into any model or statistic downstream.

This sharpens, but does not finalize, the Phase 2 decision — consistent with
the roadmap's own sequencing (`README.md` Phase 2 is a separate, later
session). The concrete new input for that session: baseline-difference
first, always; never read a raw column or the aggregates at face value;
treat the aggregate `0.0` as missing.

## Methodology note: peak detection

Modality was assessed on a 120-bin histogram of each column trimmed to its
own 0.5th–99.5th percentile (clamp mass excluded and reported separately as
`n_clamp_neg500`/`n_clamp_pos500`), 5-bin moving-average smoothed, then
peaks counted via `scipy.signal.find_peaks` with a prominence threshold of
10% of the smoothed maximum and a minimum inter-peak distance of 4 bins —
deliberately conservative (higher prominence, wider smoothing than a naive
height-only threshold) specifically because these columns are known to be
spiky/discretized, so a lenient detector would over-count noise as peaks.
Top-K value concentration (exact-value `group_by`, no binning at all) is
reported alongside as a binning-independent cross-check, and the two agree:
every column both shows 2–4 detected peaks *and* has its mass concentrated
in exactly that few dominant exact values.

