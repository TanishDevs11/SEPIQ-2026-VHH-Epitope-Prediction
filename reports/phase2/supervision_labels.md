# Task 3: the threshold decision

**Source:** `src/labels.py` (`discreteness_report`, `formulation_comparison`),
`src/labels_figures.py`. Full numeric output: `reports/phase2/discreteness.json`,
`reports/phase2/formulation_comparison.json`. Figures: `reports/phase2/figures/`.
Builds on Task 1 (`effective_sample_size.md`) and Task 2
(`baseline_differencing.md`) — read those first for the sample-size and
formula context this task assumes.

## 1. Is there a principled cutoff? The discrete value structure, restated and re-verified on the labeled subset

`reports/eda/ie_scores.md` already established, corpus-wide, that every raw
`Marin-*` IE-score column is near-discrete (top-2 exact values cover
79–92% of non-null mass) because it is `ln(p-value)` from a chi-square test
on tiny integer NGS counts. Recomputed here on the labeled/differenced
subset specifically, the same structure holds: e.g.
`Marin-Her2_Trastuzumab_C3_37C-1st-B` restricted to labeled clones has its
top-4 exact values covering 48.8% of mass, and the matched baseline
(`Marin-Her2_37C-1st-B`) covers 52.4% in its top-4. **This is not resolved
by baseline-differencing** — differencing two near-discrete variables
produces a difference that is itself a sum of a small number of discrete
combinations, and the depth-stratified breakdown makes this concrete:

![Discreteness collapses with read depth](figures/discreteness_by_depth.png)

For the representative column's diff, restricted to clones with 1–9 total
NGS reads, **98.5% of all values collapse onto just 4 exact numbers** (5
unique values across 68 clones total). By 100–299 reads the same top-4 share
drops to 26.6% (366 unique values across 990 clones), and by 300+ reads it
is 5.4% (488 unique values across 596 clones) — approaching genuinely
continuous behavior. **This directly answers the "is it discrete" question:
yes, and the degree of discreteness is not a fixed property of the assay —
it is a direct, monotonic function of sequencing depth.** A clone with
single-digit reads does not carry a continuously-varying competition
signal; its diff is effectively one of a handful of categorical outcomes,
most of which are shared with dozens of other low-depth clones regardless
of what they actually did biologically.

**No natural valley exists to cut at.** The full per-competitor diff
distribution remains unimodal (confirmed below, not just asserted) — the
discreteness above describes *quantization*, not *bimodal separation*. A
"compete / doesn't" cutoff, if used at all, has to be **imposed**, not
**discovered**.

## 2. The cutoff used, and its justification

**`|diff_<competitor>| >= 1.3`** — magnitude reused directly from the
dataset's own established label-assignment thresholds (`data/raw/README.md`:
positive threshold 1.3, negative threshold −1.3, adjusted negative
threshold −3, used to call `Yes`/`Not`/`noise`/`non-sig.` from
`background_IE_score`/`target_IE_score`). `diff >= +1.3` → **competes**;
`diff <= −1.3` → **does not compete**; the band in between is **ambiguous**
and excluded from the binary formulation.

**Explicit caveat, not glossed over:** `diff` is a *difference of two
`ln(p-value)`s*, not itself a single condition's `ln(p-value)` — the
dataset's own 1.3/−1.3/−3 thresholds were calibrated for the latter, not the
former. Reusing the magnitude here is a **documented heuristic**, chosen
because (a) it is the dataset's own calibrated scale, not an invented
number, (b) no distribution-derived alternative exists (finding 1 above),
and (c) any other cutoff would carry equally weak formal justification while
losing the "reuses an existing, reviewed convention" property. This is
stated as a limitation of the BINARY formulation specifically, not resolved
away.

![Diff distribution with the +-1.3 cutoff marked](figures/diff_distribution_with_cutoff.png)

All three competitors' `diff_<competitor>` distributions are **unimodal**,
confirming finding 1's second half directly: the cutoff lines sit inside the
single central peak, not in a valley between two peaks.

## 3. Three formulations, compared empirically

![Usable label counts by formulation](figures/formulation_label_counts.png)

| Formulation | What it is | Usable labels lost to the formulation itself |
|---|---|---|
| **(a) BINARY** | `label = 1` if `diff >= 1.3`, `0` if `diff <= -1.3`, excluded otherwise | Discards the ambiguous middle band |
| **(b) CONTINUOUS** | `label = diff` (float), `mask = missing_<competitor>` | Keeps everything with a non-missing diff |
| **(c) HURDLE** | Stage 1: has-data gate (`missing_<competitor>`); Stage 2: magnitude/direction of `diff` where measured | Same usable population as (b) — hurdle is a *modeling* choice (two-stage architecture), not an additional *masking* choice, so its label count is identical to CONTINUOUS by construction |

### Usable-label counts per competitor (binders only, non-missing diff = "usable")

| Competitor | CONTINUOUS / HURDLE usable | BINARY usable (of which) | BINARY ambiguous (excluded) |
|---|---|---|---|
| Trastuzumab | **1,709** | 769 (422 competes, 347 not) | 940 (55.0%) |
| Pertuzumab | **1,647** | 810 (348 competes, 462 not) | 837 (50.8%) |
| RabMAb | **1,819** | 590 (279 competes, 311 not) | 1,229 (67.6%) |

**BINARY discards 51–68% of the population that CONTINUOUS/HURDLE would
use**, and the loss is worst for RabMAb (67.6% ambiguous) — the same
competitor whose usable-diff population is largest, so BINARY specifically
squanders RabMAb's relative data advantage. This is the single clearest
piece of quantitative evidence against BINARY as the primary formulation:
it is not just theoretically imprecise (finding 1), it is the formulation
that wastes the most of an already-small labeled set.

### Low-depth noise: does a minimum-depth filter cost much?

`DEPTH_FILTER_THRESHOLD = 10` total NGS reads — a textbook rule-of-thumb
floor for chi-square expected-cell-count validity (≥5 per cell, ≥2 cells),
not a data-derived optimum.

| Competitor | CONTINUOUS usable | ...after depth≥10 filter | Lost to filter |
|---|---|---|---|
| Trastuzumab | 1,709 | 1,698 | **0.64%** |
| Pertuzumab | 1,647 | 1,641 | **0.36%** |
| RabMAb | 1,819 | 1,810 | **0.49%** |

**The depth filter costs almost nothing once baseline-differencing has
already been applied — because baseline-differencing already acted as an
implicit depth filter.** Task 2 established that `HER2_BASELINE_COL` is the
scarcest phase-1st column in the dataset; requiring a clone to have *both*
the baseline and the competition arm already selects heavily for
higher-depth clones (median depth of the CONTINUOUS/HURDLE-usable population
is **143–159 reads**, versus a median of just 56 reads for the raw
"has-any-competition-data" binder population reported in
`reports/eda/read_depth.md`). Put plainly: **the ~40% attrition Task 2
already disclosed *is* most of the depth filtering this task would
otherwise need to do separately** — an explicit `depth >= 10` filter on top
of that is cheap insurance (removes only the residual 0.4–0.6% of clones
that squeaked past differencing on a thin read count) and is worth keeping
for exactly that reason: it is nearly free and removes the specific clones
most likely to be near-noise per finding 1's depth-stratified discreteness
curve.

**Where the real noise risk remains:** finding 1 showed 98.5% top-4 mass at
1–9 reads; the CONTINUOUS-usable population above has only a small tail
there (consistent with the >99% survival under the depth≥10 filter) — so
the *baseline-differenced, competitor-labeled* population is not where the
low-depth-noise risk concentrates. It concentrates in the raw, **not yet
differenced** "has competition data" population that Task 2's ~40%
attrition already excludes. This is a favorable, if unplanned, side effect
of the differencing requirement, not something this task had to separately
engineer.

## 4. Ranked recommendation

1. **CONTINUOUS regression on the baseline-differenced score, primary for
   all three competitors** — matches `docs/supervision_strategy.md`'s
   existing Option B/D-leaning ranking, is now empirically confirmed rather
   than only theoretically argued: it retains 1,647–1,819 usable labels per
   competitor (2.1–2.4× BINARY's 590–810), respects the unimodal,
   no-natural-valley shape (finding 1), and its usable population already
   sits mostly above the depth range where discreteness/noise dominates
   (finding 3's depth-filter result). All three competitors land within
   ~10% of each other on both effective cluster count (Task 1: 457–488) and
   usable-label count (1,647–1,819) — there is no data-driven reason to
   treat any one competitor differently at this stage.
2. **HURDLE as the recommended downstream *architecture*, not a separate
   label set** — identical usable-label count to CONTINUOUS, but a
   two-stage (has-data gate, then magnitude) model is a natural fit given
   the *mechanism* of missingness established in `docs/g3_verdict.md` and
   `reports/eda/read_depth.md`: missingness here is depth-driven
   ascertainment (a clone needs enough reads to register in a
   low-representation sublibrary at all), not a random or informative-about-
   competition mechanism, which is exactly the situation a hurdle model
   architecture is built for. This is a Phase 3 modeling decision, flagged
   here as the natural next step, not built in this phase.
3. **BINARY, derived downstream by thresholding the continuous score at
   |diff| ≥ 1.3 (or a value later revised against Phase 3 validation), for
   reporting only, never as the primary training target.** Confirms
   `docs/supervision_strategy.md`'s Option A ranking (acceptable only under
   time pressure) with the concrete cost now quantified: training directly
   on a hard binary cut discards 51–68% of the usable, baseline-corrected
   population — a real, measured cost, not a theoretical one.

**No competitor-specific formulation deviation is justified by this
evidence.** RabMAb has the largest CONTINUOUS-usable population (1,819) but
would lose the most to BINARY (67.6% ambiguous) — if anything this
strengthens, rather than weakens, the case for keeping RabMAb on the same
CONTINUOUS/HURDLE primary target as the other two, despite its separate,
already-flagged structural-localization gap (no known co-crystal structure,
`docs/supervision_strategy.md`).

## 5. Depth filter applied to the frozen label table

Given finding 3's result (depth≥10 removes <1% of the already-differenced
population but targets exactly the highest-risk clones per finding 1), the
`depth >= 10` filter **is applied** in `data/processed/labels.parquet`
(Task 4) as a boolean `depth_ok` column rather than baked into the primary
label — downstream consumers can choose to honor it or not, but it is
computed and carried, not silently dropped.
