# Task 2: baseline differencing

**Source:** `src/labels.py::compute_baseline_differenced()` /
`aggregate_competitor_diff()` / `baseline_differencing_summary()`, run
against `data/raw/AVIDa-hHER2.csv` (read-only), restricted to the 19,367
labeled clones (matches `splits.parquet`'s row count exactly). Full numeric
output: `reports/phase2/baseline_differencing.json`.

## The formula

For each of the 10 raw antibody-blocked `Marin-*` columns `c`:

```
diff_c = IE(c) - IE(HER2_BASELINE_COL)
```

where `HER2_BASELINE_COL = "Marin-Her2_37C-1st-B"` — **the only Her2
baseline column measured in the same experimental phase ("1st") as every
competition column** (`docs/assay_dictionary.md` S1/S2a; `Her2_C1`/`Her2_C2`
are phase "2nd" and were run alongside a different NC3/Comparator control
block entirely, established in Phase 0D as the dominant batch-confound
axis — ahead of antibody identity or temperature). This one baseline column
is used for **all 10** competition columns, including the four 4C
sub-conditions, for which **no phase-1st, 4C-specific Her2 baseline exists
in this dataset at all** — the only phase-1st Her2 baseline was run at 37C.
This is a genuine, disclosed data gap, not a convenience shortcut: the
same-phase principle established in Phase 0D outranks a
same-temperature-but-wrong-phase alternative, since phase, not temperature,
is the dominant confound. The 4C arms are therefore differenced against a
baseline with a temperature mismatch — carried forward as a named limitation
of every 4C-derived diff, not silently absorbed.

Per-competitor score: `diff_<competitor>` = the mean of that competitor's
available (non-null) replicate `diff_c` values (skipna) — a Phase 2
aggregation rule distinct from the dataset's own
min-if-any-negative-else-max aggregation (which was designed to aggregate
*single-condition enrichment scores*, not *differences*; a mean is the more
defensible choice for combining replicate diffs measuring the same
underlying competition status).

## The sign convention, restated unambiguously

**Global rule (STATED, `data/raw/README.md`):** lower IE-score = more
binding-likely; higher = less binding-likely.

**Competition-arm direction (INFERRED, `docs/assay_dictionary.md` S2a):** a
VHH whose epitope is occluded by a pre-bound competitor cannot enrich in
that blocked arm, so its abundance stays flat or drops relative to the
unblocked baseline.

**Therefore, for `diff_c = IE(c) - IE(baseline)`:**

| Value | Meaning |
|---|---|
| `diff_c > 0` | Arm scored **higher** than baseline → **less enrichment under the block** → the competition signal → plausibly **COMPETES** (blocked) |
| `diff_c <= 0` | Arm as strong or stronger than baseline → **unaffected by the block** → plausibly **DOES NOT compete** |

**A rise in IE-score from baseline to the blocked arm is the competition
signal — never the raw blocked-arm value read in isolation**, which would
conflate genuine competition with a clone simply having low HER2 affinity
to begin with, independent of any antibody block.

## Missingness handling

`diff_c` is `NaN` iff **either** the arm column **or** the baseline column
is null for that row — ordinary arithmetic propagates this correctly, no
explicit sentinel logic is required. `missing_<competitor>` is `True` iff
*every* one of that competitor's replicate `diff_c` values is `NaN` (no
sub-condition had both the arm and the baseline present for that clone).

**This formula never reads `background_IE_score` or `target_IE_score`,
which is a structural (not incidental) safeguard.** Those two aggregate
columns carry a documented `0.0`-as-missing sentinel — **52.3% of
`target_IE_score`** and **28.7% of `background_IE_score`** are a default
emitted when none of their constituent sublibrary columns had data, not a
real measured value (`reports/eda/ie_scores.md`). A differencing formula
built on the aggregates would silently inject that sentinel as if it were a
real "no net difference" data point unless explicitly masked. This formula
sidesteps the problem entirely by construction — it reads only the raw
per-sublibrary `Marin-*` columns, which use genuine `NaN` for missing, and
the one baseline column, never the aggregates — enforced by an `assert` in
`src/labels.py` rather than left to a review comment. **The instruction to
"handle aggregate zeros as missing throughout" is honored by not touching
the aggregates at all in this transform**; any future code path that *does*
read `background_IE_score`/`target_IE_score` directly (e.g. a coarse
binder/non-binder feature) must still apply the explicit `== 0.0` mask
documented in `reports/eda/ie_scores.md`.

## The finding this task surfaces: baseline availability, not competition-arm availability, is now the binding constraint

`HER2_BASELINE_COL` (`Marin-Her2_37C-1st-B`) is itself **the scarcest
phase-1st column in the entire dataset** — 77,954 non-null over the full
1.84M-row corpus, lower than every one of the 10 competition columns
(78,345–88,694 non-null each, `docs/assay_dictionary.md` S3). A clone needs
**both** the competition arm **and** this scarce baseline to produce a
differenced score at all, so baseline-differencing costs real attrition
beyond G3's "has competition data" count:

| Competitor | Raw usable binders (has arm data, G3 count) | Survive baseline-differencing (non-missing diff) | Attrition |
|---|---|---|---|
| Trastuzumab | 2,874 | **1,709** | 40.5% |
| Pertuzumab | 2,768 | **1,647** | 40.5% |
| RabMAb | 3,024 | **1,819** | 39.9% |

(All-labeled-clone denominators, for reference: baseline present for 4,128
of 19,367 labeled clones overall (21.3%), 2,123 of 7,316 binders (29.0%).)

**This is disclosed here, not glossed over, because it directly changes the
Task 1 effective-sample-size picture:** the ~450–490 independent clusters
per competitor reported in Task 1 were computed from the *raw* "has
competition data" flag; the population that actually yields a usable,
baseline-corrected label is roughly 40% smaller again. The three
competitors remain closely matched to each other after this shrinkage
(1,647–1,819, a 10% spread — proportionally similar to the ~9% spread in
the raw counts), so this does not change *which* competitors are viable —
it changes the absolute scale everyone downstream should expect, and it is
the reason Task 3's usable-label counts (after both differencing and any
depth filter) are meaningfully smaller than the raw G3 headline number.
