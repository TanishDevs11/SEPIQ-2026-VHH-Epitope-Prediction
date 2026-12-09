# Research log — 2026-12-09 — Track B: real data, schema, gates, first baseline

**Branch:** `track-b`. **Scope:** Track B only; no Track A file touched except
this log (see "Open item" at the end).

**One-line summary.** The gated Track B corpus is on disk and verified; the
pipeline now runs end to end on it; the first real baseline reads AUPRC 0.9661
— and most of that is near-duplicate memorisation, which is the finding of the
day.

---

## 1. Data: downloaded and verified

Access was approved for HF user `TanHUG11`. `snapshot_download` of
`sepiq-2026/SEPIQ-2026-training-data-Track-B` (commit `505d7b7`) into
`track_b/data/raw/`, 5 files, 596.5 MB, all matching the remote byte sizes.
SHA-256 of each is in `track_b/data/raw/CHECKSUMS.sha256` (gitignored).

`AVIDa-hHER2.csv`: **1,843,875 rows × 36 columns**, exactly the advertised row
count. Sequences unique and non-null, 100–199 aa (median 129). Full audit:
`track_b/reports/data_check.md`.

| `label` | n |
|---|---:|
| `non-sig.` | 1,823,762 |
| `Not` | 12,051 |
| `Yes` | 7,316 |
| `noise` | 746 |

`binary_label` is 1 on exactly the 7,316 `Yes` rows, 0 on exactly the 12,051
`Not` rows, null on the other 1,824,508 — the card's invariant holds exactly.

**Supervised corpus: 19,367 rows at 37.8% prevalence.** Worth writing down,
because earlier planning assumed ~3.5% positives. Both are right about
different denominators: `Yes` is 0.4% of *all* rows but 37.8% of *labelled*
ones. Every AUPRC must be read against 0.3778, not against 0.035.

Two surprises in the files:

- **104 rows have null `Cluster`/`#Cluster`/`Cluster_size`.** All 104 are
  `non-sig.`, so none reach the supervised subset. They are still handled
  rather than dropped (§2).
- **A second file nobody had enumerated:** `NGS_read_count_table.csv`,
  1,843,875 × 30, per-library NGS read counts. It contains two libraries that
  appear nowhere else: `Marin-Mother-*` (the pre-panning mother library) and
  `Marin-Her2_Companion_C3_*`, which occupies the same C3 slot the main table
  calls `RabMAb`. The two files appear to name one competitor library
  differently; recorded, not assumed.

## 2. Schema: the card's column names are not the file's

Seven of the ten documented columns are spelled differently in the shipped
CSV than on the dataset card:

| Card | File |
|---|---|
| `Sequence` | `sequence` |
| `Label` | `label` |
| `Binary Label` | `binary_label` |
| `Total` | `total` |
| `Cluster size` | `Cluster_size` |
| `Background IE-score` | `background_IE_score` |
| `Target IE-score` | `target_IE_score` |

`configs/schema.yaml` had been transcribed from the card, so G1 would have
FAILED on missing required columns. Fixed properly rather than by renaming
literals: `columns:` now maps logical names to real headers, the card's
spellings are preserved under `card_aliases`, and `SchemaConfig` moved into
its own module `src/sepiq_b/schema.py` as the only place allowed to know a
physical column name. Every hard-coded header in the test suite was replaced
with a schema-derived constant — those literals are precisely what made this
rename painful, and leaving them would hide the next one.

Also done in this step:

- **`NGS_read_count_table.csv` is now forbidden as model input.** All 30 real
  headers are enumerated in `forbidden_read_count_columns` and join the
  forbidden set unconditionally — not only when that table is the frame in
  hand, which matters because `Mother` and `Companion` appear in no other
  file, so joining that table in was the only path by which they could reach
  a model. Analysis use is still allowed. New injection tests cover it.
- **Unclustered rows get singleton groups.** Each row with no cluster becomes
  its own group (`singleton_<row index>`). Pooling them under one NaN group
  was the trap: it would force all 104 into a single fold *and* assert they
  are 93%-identical to each other, which nothing in the data says.
- **One-time Parquet conversion** moved to `track_b/data/processed/`:
  `avida_hher2.parquet` (56 MB, from 499 MB of CSV), `labeled.parquet` (19,367
  rows, 2.1 MB) and `processed_metadata.json` carrying the raw CSV's SHA-256.
  All gitignored.

## 3. Gates on real data

`python scripts/run_gates.py --data-source hf`. No gate FAILED.

| Gate | Status | Key measured value |
|---|---|---|
| G0 spec & access | WARN | task mismatch; Track B window closed |
| G1 schema & integrity | WARN | 1,843,875 × 36; 7 columns renamed; 104 cluster-size mismatches |
| G2 labels & leakage | WARN | **label agreement 100.0000%**; `total`-only AUROC 0.605 |
| G3 split integrity | WARN | 0 shared clusters, 0 shared sequences; **46.2% near-duplicates** |
| G4 sanity & nulls | PASS | **shuffled-label AUROC 0.4987 ± 0.0063** |
| G5 performance | PASS | LightGBM AUPRC 0.9661, margin +0.3295 over baseline |
| G6 calibration | WARN | isotonic ECE 0.0472 → 0.0035; Spearman 0.9782 across seeds |

Three results worth keeping:

**Label agreement is 100.0000%.** `label` is reproducible from
`background_IE_score` and `target_IE_score` on all 1.84M rows using the
card's six rules as transcribed, including the undocumented choice that a
background IE-score of exactly 0.0 counts as positive. The leakage hypothesis
is no longer a hypothesis: those two columns *are* the target, and the
`forbidden_features` enforcement is load-bearing.

**The shuffled-label control is clean**: 0.4987 ± 0.0063 over 5 permutations,
with labels permuted inside the fixed grouped folds. The plumbing does not
leak.

**G0 was lying about access.** It returned BLOCKED with "Real-data access is
not approved yet" during a run that read 1.84M real rows off disk, because the
probe computed `downloadable = token_present and not gated` — and `gated`
describes the repo (permanently `"manual"`), not our rights to it. Replaced
with a real authorisation check plus a separate "is the file already here"
flag. A gate that cannot report approval is worse than no gate.

## 4. Baseline — and why 0.9661 is not a result

`python scripts/run_baseline.py --data-source hf`. 19,367 rows, 5-fold
cluster-grouped CV (fold 0 held out), seed 20261129, 8,651 sequence-only
features. Full table: `track_b/reports/cv_metrics.md`.

| Model | AUPRC | lift | AUROC | MCC | Balanced acc. |
|---|---:|---:|---:|---:|---:|
| `majority` | 0.3777 | ×1.00 | 0.4999 | 0.0000 | 0.5000 |
| `length_only` | 0.3815 | ×1.01 | 0.5276 | 0.0892 | 0.5234 |
| `logistic_aac` | 0.6366 | ×1.69 | 0.7554 | 0.3356 | 0.6681 |
| `lightgbm` | **0.9661** | ×2.56 | 0.9680 | 0.8753 | 0.9304 |
| _1-NN lookup (no fitting)_ | _0.9204_ | _×2.44_ | _0.9378_ | _0.8511_ | _0.9189_ |

LightGBM fold std is 0.0041 and its cluster-bootstrap 95% CI is
[0.9570, 0.9730], so the number is stable. It is also mostly not learning.

**The finding: cluster grouping does not stop near-duplicate leakage here.**
G3 asserts zero clusters and zero sequences span folds, and that is true. It
is not sufficient. Measuring the *exact* nearest-neighbour identity between
each validation row and the training set:

- **46.2% of validation rows have a training neighbour at ≥93% true sequence
  identity** (7,152 of 15,494). Median nearest-neighbour identity 0.920, max
  0.996, and 17.0% are ≥97% identical.
- That neighbour's label is correct **98.2%** of the time when it is ≥93%
  identical, versus **83.3%** when it is not.
- So a 1-nearest-neighbour lookup — no model, just "copy the most similar
  training sequence's label" — reaches AUPRC 0.9204. LightGBM's 0.9661 is
  +0.046 on top of memorisation, not +0.59 on top of the prevalence floor.

The mechanism is USEARCH's greedy centroid assignment: two sequences can each
sit below 93% identity to *their own* centroid while being well above 93%
identical to *each other*, which lands them in different clusters and
therefore different folds. G3's old MinHash proxy hinted at this (it reported
max similarity 1.000) but was too coarse to act on — the exact Jaccard for
that same fold is 0.962. At 19k supervised rows the exact computation is
cheap, so `near_duplicate_audit` now runs on every gate pass and WARNs with
the measured fraction. The threshold stays at 0.05 — where a clean split would
put it — rather than being raised to pass.

**Consequence for reading every number in `track_b/reports/`:** they are an
upper bound on generalisation to *novel* VHH families, not an estimate of it.
The honest comparison is against the 1-NN row, not against 0.3778.

## 5. Next step

**Re-cluster for the split before any new model.** Single-linkage (connected
components) at ≥93% identity, or USEARCH at a lower threshold, so that
near-duplicates share a fold. Until that is done, a better architecture cannot
be distinguished from better memorisation — which makes ESM-2 vs. CNN the
*wrong* next question to spend compute on.

On that question, when it becomes answerable: **ESM-2 embeddings first, not a
CNN.** `facebook/esm2_t12_35M_UR50D`, 140 MB download, and embedding only
19,367 sequences of ~129 aa — roughly 3–6 minutes on this machine's GPU, under
30 minutes on CPU, cached under `track_b/cache/`. A CNN trained from scratch
on 19k sequences at 37.8% prevalence has far more parameters than the data
supports, and `pipeline.yaml` already has the ESM-2 block stubbed
(`features.plm`, off by default, with `approx_download_mb` recorded so nothing
downloads unannounced). Note also Phase 6's earlier verdict on Track A: ESM-2
showed no consistent win over handcrafted features there, so the honest prior
is that it will not transform this either — which is another reason to fix the
split first.

## 6. Housekeeping

- 306 tests pass (`pytest -q`). `make mock` and the mock gate run are green,
  so the MOCK path still works after the rename.
- Hygiene scan clean: nothing under `track_b/data/` is tracked, no
  token-shaped string in any tracked file, no data file committed.
- Commits: `98444b1` (schema → real headers), `d15cc9d` (G0 access fix +
  SPEC.md), `df4c70d` (near-duplicate audit), plus the baseline step.

**Open item — this file.** `hygiene.check_track_a_untouched` treats any file
outside `track_b/`, the root `README.md` and `.gitignore` as a Track A
modification, so this log counts as one. It was written here anyway because
that is where every other research log lives. Resolve by either moving Track B
logs under `track_b/reports/`, or adding `:!docs/research_log_*` to the
exception list — the guard was not weakened pending that decision.

---

*Data: `sepiq-2026/SEPIQ-2026-training-data-Track-B` (gated; SEPIQ/COGNANO).
Aggregate statistics only — no sequence or per-clone value appears in this
log. This work is Tier-2 supervision, not a Track B submission: the official
Track B deliverable is atomic complex structures assessed by CAPRI
(`track_b/SPEC.md` §1).*
