# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-03 — PR #5 (H-branch) integration: baseline evaluation, embedding interface, model registry land on main

**What happened.** PR #5 continued the same `H-branch` PR #3 was closed
on 2026-07-30 (still diverged from `main` at the pre-Phase-1.5 commit
`03ff47d`, never rebased), but added 12 new commits on top with
genuinely new Phase 3 payload: `src/evaluate.py`, `src/embeddings.py`,
`src/models/`, and Phase 3 docs/configs. Same stale-base problem as
before, so merging the branch directly was not an option — its copies
of `her2_numbering.py`, `clustering.py`, and `features.py` would have
silently reverted the fixes `#4` already landed on `main` (confirmed
again via `git diff origin/main origin/H-branch -- <file>` per file,
same as the PR #3 review). Posted a full per-file disposition table as
a PR #5 comment before touching anything, then built a clean
`phase3-integration` branch off current `main` and re-applied only the
new payload, rather than resolving the conflicts in place.

**What landed (PR #6, merged into `main`):**
- `src/evaluate.py` — baseline train/eval pipeline: loads the frozen
  `labels.parquet` (already carries `split`/`fold` from Phase 2),
  partitions on `split == "frozen_test"` (verified exactly equivalent
  to `fold == 0`, no overlap with the `cv_pool` folds), trains
  registered classifiers per `binary_*` competitor target, reports
  ROC-AUC/PR-AUC/accuracy/precision/recall/F1 and a confusion matrix.
  One bug fixed before landing: it called
  `features.build_feature_dataframe()` directly, which would `KeyError`
  on main's tail-aware `features.py` (`labels.parquet` has no
  `sequence` column by design) — added the missing
  `features.attach_stripped_sequences()` call. Ran end-to-end on real
  data; see baseline numbers below.
- `src/models/__init__.py`, `src/models/registry.py` — clean registry
  for `logistic_regression` (scaled, class-balanced) and
  `random_forest` (class-balanced) baselines.
- `src/embeddings.py` — Phase 4 embedding interface (model metadata for
  ESM2/ProtT5/AntiBERTy, `.npy` cache save/load helpers,
  `embed_sequences()` raises `NotImplementedError`). Verified no
  `torch`/`esm`/`transformers` imports and no network calls before
  landing; only stdlib + numpy.
- `configs/baseline.yaml`, `reports/baseline_protocol.md` — taken
  as-is, consistent with the frozen-split/no-leakage protocol already
  established.
- `docs/feature_inventory.md`, `reports/Phase3_Summary.md` — **not**
  ported verbatim. The PR's versions documented feature groups
  `src/features.py` doesn't actually compute (CDR/framework
  statistics, sulfur-containing/small-residue counts, charge/
  hydrophobicity/flexibility descriptors) and listed
  `her2_numbering.py`/`clustering.py`/`labels.py`/etc. as this PR's
  "implemented modules" when those are either the rejected
  regressions below or pre-existing `main` modules untouched by this
  work. Rewritten to describe only the 36 features `features.py`
  actually emits and only the modules this integration actually adds.
- `.gitignore` — added `*.pyc` (the one clean hunk in the branch's
  gitignore change).
- `src/eda/sequence_quality.py` — cherry-picked only the two good
  hunks out of a mixed file: the duplicate-percentage denominator fix
  (`duplicate_count/len(df)` → `duplicate_count/non_missing_count`)
  and a caveat note that the check is exact-duplicate-only, not
  clonal/biological redundancy. The accompanying regression in the
  same commit (`pd.read_csv(..., usecols=["sequence"])`, which breaks
  `inspect_dataset()`) was rejected — re-ran `inspect_dataset()` after
  the fix to confirm the full 36-column overview still prints
  (`shape (1843875, 36)`).

**What was rejected as regression (kept `main`'s version, byte-identical):**
- `src/her2_numbering.py` — branch fully reverts to VHH/ANARCI numbering
  logic (`load_anarci`, IMGT region splitting), overwriting the
  antigen-numbering module (`get_residue_ids`, `PROVISIONAL_RESIDUE_IDS`,
  `TODO(G2b)`) `#4` established. Same regression as PR #3.
- `src/clustering.py` — branch deletes `load_labeled_sequences_stripped()`
  (inlines its body into `prep_labeled_fasta` only), which
  `features.py` depends on for the tail-stripped sequence join.
- `src/features.py` — branch drops the `attach_stripped_sequences()`
  step, reverting to reading a `sequence` column that doesn't exist in
  `labels.parquet`.
- `README.md` — branch reverts status/progress sections to
  "Phase 0, planning," deleting references to merged Phase 1/2 results.
- `.gitignore`'s un-ignoring of `tools/` (~100MB of mmseqs binaries).
- `docs/research_log_*.md`, `reports/eda/`, `reports/clustering/`,
  `reports/phase2/`, `src/eda/phase1_distributions.py` — not real
  conflicts, just the branch predating these files; diff showed
  spurious deletions. Untouched.

**Excluded (new files, but not brought over):**
`src/eda/label_analysis.py`, `src/eda/sequence_statistics.py` — both
genuinely new and run cleanly, but excluded per the same finding the
PR #3 review already made: both substantially duplicate, at lower
rigor, the already-merged `reports/eda/` reports, and
`sequence_statistics.py` specifically reads raw (untrimmed) sequences,
reproducing the documented 6xHis-tag histidine-inflation issue.

**Baseline evaluation numbers** (`python -m src.evaluate`, frozen test
split, seed 42):

| Target | Model | Train n | Test n | ROC-AUC | PR-AUC | Accuracy | F1 |
|---|---|---|---|---|---|---|---|
| binary_Pertuzumab | logistic_regression | 709 | 99 | 0.7648 | 0.6877 | 0.6566 | 0.4516 |
| binary_Pertuzumab | random_forest | 709 | 99 | 0.9284 | 0.8845 | 0.8586 | 0.8511 |
| binary_RabMAb | logistic_regression | 507 | 82 | 0.5381 | 0.3632 | 0.5244 | 0.4800 |
| binary_RabMAb | random_forest | 507 | 82 | 0.6561 | 0.5100 | 0.6098 | 0.4667 |
| binary_Trastuzumab | logistic_regression | 674 | 93 | 0.8744 | 0.8757 | 0.7419 | 0.7143 |
| binary_Trastuzumab | random_forest | 674 | 93 | 0.9288 | 0.9182 | 0.8817 | 0.8972 |

Random forest beats logistic regression on all three competitors on the
handcrafted-feature baseline; RabMAb is markedly harder than
Trastuzumab/Pertuzumab across both models, consistent with its smaller
usable-label count (589 vs. 771-808). Per the 90%-identity clustering
caveat already logged (`reports/clustering/`), treat these as a baseline
reference point rather than a final generalization estimate — some
CV/test optimism from near-duplicate VHH framework sequences surviving
within the same split is expected.

**Verdict.** Landed via a clean `phase3-integration` branch (#6, merged
into `main`), not by merging `H-branch` directly. PR #5 closed with a
comment explaining the stale-history/regression reasoning and pointing
to the merged replacement; `H-branch` not deleted. Re-verified after
merge: `git diff <pre-merge main> -- src/her2_numbering.py` empty,
`pytest -q` 8/8, `python -m src.submit --null` + `--validate` passes,
`git status` clean, no `data/raw/` writes, no re-tracked `.pyc`, no
giant binaries.
