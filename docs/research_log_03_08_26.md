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

---

## 2026-08-03 — Phase 4: CDR features, classical sweep, RabMAb verdict, generalization probe

**What happened.** Five tasks against the Phase 3 baseline (Trastuzumab
0.918, Pertuzumab 0.885, RabMAb 0.510 PR-AUC, whole-sequence
`random_forest`), full detail in `reports/phase4/README.md`.

**ANARCI: installed for real, not stubbed.** Bioconda has no native
Windows build for ANARCI or its HMMER dependency, so it went into a WSL
Ubuntu conda env via a user-space Miniforge install (no sudo available
in this environment). `src/numbering.py` now calls that environment as a
subprocess bridge (`src/anarci_runner.py`) instead of the never-working
in-process `from anarci import anarci`. Validated on all 19,367 labeled
sequences (not a sample): 99.99% numbered, all heavy-chain-type, CDR3
mean 14.7 aa, and the IMGT 37/44/45/47 hallmark tetrad reproduces the
textbook camelid substitutions (47=G in 97.2%) - real, biologically
sensible signal, the actual bar for "verified."

**RabMAb: labels sound, signal genuinely weaker.** Checked every
label-quality axis Phase 2 already computed - RabMAb has the *most*
usable clones and independent clusters of the three competitors, the
most balanced binary split, and unremarkable hurdle-masking and
diff-distribution shapes. Labels-broken is ruled out. The 0.510 baseline
is weak but not zero-information (+44% relative lift over its fold's
~0.35 no-skill rate); `docs/g3_verdict.md` already flagged RabMAb (clone
D8F12) as having no published co-structure, unlike Trastuzumab/
Pertuzumab's atomically characterized footprints, as a plausible driver.
Demoted to secondary/exploratory target, kept in the sweep rather than
dropped.

**CDR features: 86 new ANARCI/IMGT descriptors, CDR3-weighted.**
`src/cdr_features.py`: CDR1/2/3 lengths, physicochemical aggregates for
all three CDRs, full 20-aa composition and top-20 3-mers for CDR3 only,
hallmark-tetrad one-hot, extra-cysteine (non-canonical disulfide
candidate) counts. Cached to `data/interim/` (gitignored, regenerable).
2/19,367 numbering failures flagged rather than crashing.

**Model sweep: CDR features help, consistently but modestly; random
forest wins.** `src/model_sweep.py`: 7 models (logistic L1/L2, random
forest, XGBoost, LightGBM, CatBoost) x 2 feature arms x 3 competitors x
proper 4-fold cluster-grouped CV. Whole-sequence `random_forest`
frozen_test numbers reproduce Phase 3's exactly (0.918/0.885/0.510),
confirming the new harness matches the old one. CDR features improved
cv_pool mean PR-AUC in **21/21** model x competitor comparisons
(sign-test p=4.8e-7 vs. a 50/50 null) - real and consistent in
aggregate, but only 1 of the 21 individual deltas clears its own
fold-to-fold noise band, so no single comparison should be oversold.
SHAP (`src/shap_analysis.py`) on the best config confirms the intended
mechanism: CDR3 features are 50-55% of top-20 mean-|SHAP| mass for all
three competitors, no framework/cluster-adjacent feature anywhere near
the top - no leakage signature. `random_forest` is the recommended pick
for all three competitors: not just tied-or-best by cv_pool mean, but
also the most consistent between cv_pool mean and the frozen_test read
- Pertuzumab's nominal cv-mean winner (`lightgbm`, 0.978) has a frozen
test PR-AUC of only 0.804 versus random_forest's 0.935, a concrete
instance of exactly the CV-optimism risk Task 4 investigated, caught
directly in model selection.

**Generalization probe: ~0.9 is an upper bound, not a forecast.** Two
probes. Coarse (Phase 1.5's 90/70/50% cluster TSVs): 0/3,874 frozen-test
clones share a 90% cluster with training (by construction), 98.5% still
share a 70% cluster, and of the 58 that don't, *zero* carry a usable
label for any competitor - this corpus has essentially no
sub-70%-identity labeled diversity to test true novel-VHH generalization
against, a direct consequence of Phase 1's "single alpaca, one
framework-dominated scaffold" finding. Continuous (3-mer Jaccard
nearest-neighbor similarity, finer resolution than the coarse buckets):
positive correlation between similarity and correct classification for
all three competitors, but the size of the within-corpus drop differs
sharply - Trastuzumab barely moves (0.960->0.945), Pertuzumab drops hard
(1.000->0.856), RabMAb drops further from an already-weak baseline
(0.585->0.428). Read: expect Trastuzumab to hold up best on a blind
leaderboard, Pertuzumab's strong CV number to be the least trustworthy
at face value, and RabMAb to underperform its already-weak baseline
further.

**Verdict.** `reports/phase4/README.md` consolidates all five pieces
with the per-competitor bottom line; `configs/phase4_best_configs.yaml`
records the winning configs. README status board and top status line
updated (Phase 4/"classical ML baseline" done out of table order, ahead
of Phase 3/"composite HER2 prior" which remains not started and is not
consumed here - logged as a scope decision). Re-verified: `git diff
origin/main -- src/her2_numbering.py` empty, `pytest -q` 20/20 (12 new
CDR-feature unit tests, no WSL dependency), `git status` clean, no
`data/raw/` writes, `data/processed/{labels,splits}.parquet` untouched.

**Report back, lead-with-answers form (as requested at session close):**

1. *Did CDR features beat the 0.918/0.885 baseline, by how much vs. fold
   variance?* Yes, consistently - CDR features improved cv_pool mean
   PR-AUC in 21/21 model x competitor comparisons (sign-test p=4.8e-7 vs.
   a 50/50 null), which rules out chance. The effect is individually
   small, though: only 1 of those 21 deltas (RabMAb + logistic
   regression, +0.099) exceeds its own fold-to-fold noise band - every
   tree-ensemble delta is smaller than that fold's std. Best
   random-forest frozen_test results: Trastuzumab 0.918->0.946,
   Pertuzumab 0.885->0.935, RabMAb 0.510->0.514. Real signal in
   aggregate, not "beats baseline every time you check."
2. *RabMAb verdict - labels-broken or no-signal, keep or drop?* Labels
   sound, signal genuinely weaker - not broken. RabMAb has the most
   usable clones (3,024) and independent clusters (488) of the three
   competitors, the most balanced binary split (47.2% positive), and
   unremarkable coverage/distribution shapes. The 0.510 baseline is weak
   but not zero-information (+44% relative lift over its fold's ~35%
   no-skill rate). Plausible driver: RabMAb has no published
   co-structure, unlike Trastuzumab/Pertuzumab's atomically
   characterized footprints. Demoted from primary to secondary/
   exploratory target, kept in the sweep rather than dropped.
3. *Distance-decay result - how much of ~0.9 likely survives to novel
   VHHs?* Treat it as an upper bound, not a forecast. This corpus can't
   supply a rigorous floor on its own - of 3,874 frozen-test clones, only
   58 (1.5%) fail even a 70%-identity match to training, and none of
   those 58 carry a usable label. A finer continuous nearest-neighbor
   probe shows the expected direction for all three competitors, but
   magnitude varies sharply: Trastuzumab barely drops (0.960->0.945,
   most robust), Pertuzumab drops hard (1.000->0.856, least trustworthy
   at face value), RabMAb drops further from an already-weak base
   (0.585->0.428).

   ANARCI status: real, verified (not stubbed) - installed via WSL Ubuntu
   + user-space Miniforge (bioconda has no native Windows build).
   Validated on all 19,367 sequences: 99.99% numbered, all
   heavy-chain-type, CDR3 mean 14.7 aa, IMGT hallmark tetrad reproduces
   textbook camelid substitutions (47=G in 97.2%).

   SHAP top features: CDR3 features are 50-55% of top-20 mean-|SHAP|
   mass for all three competitors (tryptophan frequency, both
   whole-sequence and CDR3-specific, is consistently the single
   strongest feature). No framework or cluster-adjacent feature appears
   near the top - no leakage signature.

   Per-competitor best configs: all three use `random_forest` +
   whole_sequence+CDR features. Pertuzumab's nominal CV-mean winner was
   `lightgbm` (0.978) but its frozen_test read was only 0.804 vs.
   random_forest's 0.935 - a concrete instance of the exact CV-optimism
   risk this phase was built to investigate, caught directly in model
   selection.
