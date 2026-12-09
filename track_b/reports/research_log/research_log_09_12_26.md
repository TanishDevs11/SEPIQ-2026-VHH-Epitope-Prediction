# Research log — 2026-12-09 — Track B: real data, schema, gates, baseline, leak-free split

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

> **Superseded the same day — see §5.** The split was rebuilt with
> single-linkage grouping, which takes the near-duplicate rate to 0.00%. On
> that split the 1-NN lookup falls to AUPRC 0.5107 and LightGBM to 0.8000, so
> LightGBM's margin over memorisation *grows* from +0.046 to +0.289. The
> numbers in this section were correctly computed and are kept for the
> comparison, but `linkage` is the default grouping now and these are the
> `released_cluster` figures.

## 5. The leak-free split — built, and it changes the conclusion

Done the same day. `sepiq_b/linkage.py` + `scripts/build_linkage_groups.py`.
Groups are now the **single-linkage connected components** of the ≥93%
identity relation over the 19,367 labelled sequences, selected by
`cv.grouping: linkage`. Being a transitive closure, it makes the
near-duplicate rate **zero by construction** rather than small by measurement.

No external clustering tool is installed (vsearch, MMseqs2, USEARCH, CD-HIT,
DIAMOND all absent), so this is computed in-process. 187.5M pairs is too many
to score directly, so the work splits in two, and *both halves are exact*:

- **Same-length pairs** (13.9M) are scored exhaustively by one-hot matrix
  product — `H @ H.T` counts matching positions, so there is no filter and
  nothing to miss.
- **Different-length pairs** are reduced by three bounds, each a *proven
  necessary* condition for identity ≥ 0.93 (length ratio, amino-acid
  composition L1, dipeptide multiset). 6.11M survive the first two, 614k the
  third; those are scored exactly. ~5 minutes, cached.

### Component-size distribution, reported before the groups were used

| | |
|---|---:|
| Components | 8,438 (from 12,521 released clusters) |
| Largest component | **947 rows = 4.89%** of the corpus |
| Top 10 components, cumulative | 19.40% |
| Components of one row | 6,884 (35.55% of rows) |
| Median component size | 1 |
| Components ≥ 1,000 rows | 0 |

Single linkage chains, so the thing to fear was one giant component swallowing
the corpus. It did not happen: the largest group fits comfortably inside a 1/5
fold (3,873 rows), so no stricter threshold or group cap was needed.
`make_grouped_folds` now *refuses* a split whose largest group exceeds
`1/n_splits`, so this cannot silently degrade later. Full numbers:
`track_b/reports/linkage_components.json`.

### Two bugs found on the way, both of the same kind

Building this exposed two defects that a "does it return components?" test
would never have caught. Both made a split *report itself leak-free while
leaking*, which is the worst failure mode available here.

1. **`true_identity` was asymmetric.** `difflib.SequenceMatcher.ratio` indexes
   its second argument and decomposes greedily, so `ratio(a, b) ≠
   ratio(b, a)` for **70.3%** of this corpus's unequal-length pairs, with gaps
   up to 0.167. An identity that depends on argument order is not an identity:
   it let 5 pairs sit above 0.93 in one direction and below it in the other.
   `true_identity` is now the maximum over both orders — symmetric, and the
   tighter lower bound on the true correspondence, since the greedy
   decomposition can only under-report.
2. **The dipeptide bound was too aggressive.** It assumed every gap between
   matching blocks costs a skipped character in *both* sequences. `difflib`
   collapses only blocks adjacent in both, so a gap costs a skip in one *or*
   the other: `B ≤ la + lb − 2M + 1`, not `min(la, lb) − M + 1`.
   The wrong bound kept 30k pairs where the right one keeps 614k, and the
   missing edges left 11 validation rows with a near-identical training
   neighbour.

Neither was found by reading the code. Both were found because G3 now **FAILS**
if the near-duplicate rate is non-zero under linkage grouping — an
impossibility assertion rather than a tolerance. It fired twice and was right
twice. `tests/test_linkage.py` checks the whole grouping against brute-force
all-pairs, and the adversarial fixture (7–9 scattered substitutions plus a
short indel, identity 0.930–0.936) was chosen *because* it fails under the
old bound — verified by reinstating the bug and watching the test go red.

### The same models on both splits

Same seed, same features, same labelled rows; the grouping is the only
difference. Generated by `scripts/compare_splits.py` — full table at
`track_b/reports/split_comparison.md`.

| | `released_cluster` | `linkage` |
|---|---:|---:|
| Groups | 12,521 | 8,438 |
| **Validation rows with a ≥93% training neighbour** | **46.29%** | **0.00%** |
| Median nearest-neighbour identity | 0.9206 | 0.8659 |
| Max nearest-neighbour identity | 0.9962 | 0.9299 |

AUPRC:

| Model | `released_cluster` | `linkage` | Δ |
|---|---:|---:|---:|
| `majority` | 0.3777 | 0.3777 | −0.0000 |
| `length_only` | 0.3815 | 0.3869 | +0.0054 |
| `logistic_aac` | 0.6366 | 0.5651 | −0.0715 |
| `lightgbm` | 0.9661 | **0.8000** | −0.1661 |
| _1-NN lookup (no fitting)_ | _0.9204_ | _**0.5107**_ | _−0.4097_ |

Shuffled-label control lands at chance on both (0.4987 ± 0.0063 and
0.4993 ± 0.0061), so the comparison is between two working pipelines.

**This reverses section 4's conclusion, and that is the point of having done
it.** The 1-NN lookup — which does no fitting at all — collapses from
0.9204 to 0.5107 AUPRC, and its MCC from 0.8511 to 0.0000. That is the leak
being removed: almost everything the lookup "knew" was a near-duplicate it had
already seen. LightGBM drops far less, 0.9661 → 0.8000, so its margin over
memorisation **grows from +0.046 to +0.289**.

So the honest reading flips. On the leaky split, LightGBM looked excellent and
was mostly recalling. On the clean split it looks worse and is mostly
learning: 0.8000 AUPRC against a 0.3777 floor and a 0.5107 lookup, AUROC
0.8330, MCC 0.4800, fold std 0.0330. Section 4's numbers are not retracted —
they were correctly computed and correctly caveated — but `linkage` is the
default from here, and the `released_cluster` numbers should not be quoted
without the grouping named beside them.

G3 under the new split: zero shared groups, zero shared sequences, zero
near-duplicates (0 of 15,490 validation rows; max nearest-neighbour identity
0.9299), largest group 4.89% of rows, per-fold positive-rate deviation
0.00017. The one remaining WARN is the MinHash proxy reading 0.953, which
under linkage grouping is a statement about the proxy — k-mer Jaccard is
inflated by the VHH framework every clone shares — not about the split; the
gate now says so instead of recommending a fix that has been applied.

## 6. The next question, now that it is answerable

**ESM-2 embeddings first, not a CNN.** `facebook/esm2_t12_35M_UR50D`, 140 MB download, and embedding only
19,367 sequences of ~129 aa — roughly 3–6 minutes on this machine's GPU, under
30 minutes on CPU, cached under `track_b/cache/`. A CNN trained from scratch
on 19k sequences at 37.8% prevalence has far more parameters than the data
supports, and `pipeline.yaml` already has the ESM-2 block stubbed
(`features.plm`, off by default, with `approx_download_mb` recorded so nothing
downloads unannounced). Note also Phase 6's earlier verdict on Track A: ESM-2
showed no consistent win over handcrafted features there, so the honest prior
is that it will not transform this either — which is another reason to fix the
split first.

## 7. Housekeeping

- **329 tests pass** (`pytest -q`), including 18 new ones in
  `tests/test_linkage.py`. The mock corpus regenerates and the mock gate run
  is green (PASS=4 WARN=3), so the MOCK path survives the grouping change.
- Real-data gate run: **PASS=2 WARN=5, no FAIL** (G0 WARN task mismatch, G1
  WARN card-vs-file names, G2 WARN label leakage confirmed, G3 WARN MinHash
  proxy only, G4 PASS, G5 PASS, G6 WARN).
- Hygiene scan clean: nothing under `track_b/data/` is tracked, no
  token-shaped string in any tracked file, no data file committed. The
  Parquet caches and the linkage group ids all live under
  `track_b/data/processed/`, which is gitignored.
- G0's TASK MISMATCH is now explained in plain words, with source URLs, in
  `track_b/reports/task_mismatch.md`. The gate was not changed to hide it:
  the short version is that Track B asks for 3D atomic coordinates of
  antigen–VHH complexes scored by DockQ, and the released table has one
  sequence and one assay verdict per clone — no antigen, no coordinates, no
  residue-level anything. The G7 submission gate FAILS by construction so no
  file can claim otherwise.
- Commits: `98444b1` (schema → real headers), `d15cc9d` (G0 access fix +
  SPEC.md), `df4c70d` (near-duplicate audit), `06746e3` (first real
  baseline), `510e9de` (this log), plus today's later steps for the move, the
  mismatch write-up and the leak-free split.

**Resolved — the location of this file.**
`hygiene.check_track_a_untouched` treats any file outside `track_b/`, the root
`README.md` and `.gitignore` as a Track A modification. This log was first
written to `docs/`, where Track A's ten logs live, and so tripped the guard.
The guard was *not* weakened. The log was moved to
`track_b/reports/research_log/research_log_09_12_26.md` instead, and that
directory is now the home of every future Track B log (see
`track_b/reports/research_log/README.md`). Track A's logs stay in `docs/`
untouched, so the two tracks keep separate histories and the guard keeps its
original meaning: nothing Track B writes reaches a Track A path.

---

*Data: `sepiq-2026/SEPIQ-2026-training-data-Track-B` (gated; SEPIQ/COGNANO).
Aggregate statistics only — no sequence or per-clone value appears in this
log. This work is Tier-2 supervision, not a Track B submission: the official
Track B deliverable is atomic complex structures assessed by CAPRI
(`track_b/SPEC.md` §1).*
