# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-11 — PR #9 (H-branch) integration: Phase 5B real embedding inference lands on main

**What happened.** PR #9 was H-branch's Phase 5A+5B superset, submitted
after Phase 5A had already landed via PR #7/#8 (`docs/research_log_06_08_26.md`).
Same stale-base problem as #3/#5/#7: alongside the genuinely new Phase 5B
payload it reintroduced `src/her2_numbering.py` and `src/numbering.py` in
their old stale forms, reverted `docs/feature_inventory.md`,
`reports/Phase3_Summary.md`, and `reports/eda/ie_scores.md` to older
drafts, and this time also **deleted** `docs/research_log_06_08_26.md`
outright (H-branch predates that file's existence). `src/eda/label_analysis.py`
and `src/eda/sequence_statistics.py` were excluded again per the standing
redundant-duplicate/His-tag-bug finding.

**Beyond stale-base drift, the new Phase 5B code itself needed fixes before
merge, not after:**

- `src/embedding_cache.py` and `configs/phase5_embeddings.yaml` had regressed
  the exact compute-discipline decisions PR #8 had already fixed once:
  cache entries keyed by `model_name+dataset_id` again (index/ID-keyed, not
  sequence-hash), `precision: float32` on disk, the `model_tiering`
  section removed (ESM-2 defaulted to the 650M "final config" checkpoint,
  not 150M), the `scope: cluster_representatives_plus_tier1` section
  removed, the AntiBERTy VHH-transfer caveat removed, and
  `pooling: mean` (uniform) instead of `cdr3_weighted_plus_whole_sequence`.
  Extended (not replaced) `EmbeddingCache` with a `save_embeddings()`/
  `save_metadata()` write path that preserves the sequence-hash manifest,
  float16 default, and required provenance fields; kept main's config
  untouched apart from updating the pooled-dimension numbers.
- Pooling was implemented as uniform whole-sequence mean-pool only in all
  three backends. Implemented CDR3 mean-pool concatenated with
  whole-sequence mean-pool (README.md P1) by encoding each sequence twice
  (whole sequence, then its CDR3 substring) and concatenating - CDR3 spans
  come from the existing Phase 4 ANARCI/IMGT numbering cache
  (`data/interim/anarci_numbering_cache.parquet`, full coverage on all
  19,367 labeled rows, no live ANARCI/WSL call needed). A sequence without
  a resolvable CDR3 falls back to using its whole sequence as the CDR3 arm
  too, with the fallback count recorded in cache metadata rather than
  silently absorbed.
- `src/esm2_embeddings.py` defaulted to `facebook/esm2_t33_650M_UR50D` (the
  650M/final-only checkpoint) for every run, including the full labeled-set
  embedding path - a direct violation of "never run a sweep at 650M."
  Switched the default to `esm2_t30_150M_UR50D` (150M); the 650M checkpoint
  is reachable only via an explicit `model_id=FINAL_MODEL_ID` override.
- `src/embedding_benchmark.py`'s feature-arm loader read the cache through
  the now-removed `cache.model_entry`/dataset-id API; rewired onto
  `cache.lookup` + `resolve_row_indices` (hash-keyed).

**AntiBERTy overclaim guard.** Added an explicit caveat string
(`ANTIBERTY_VHH_TRANSFER_CAVEAT`) into every report surface that could
carry an AntiBERTy number - the "Models" section, each scientific-comparison
question, the best-model summary (if AntiBERTy happens to win), and the
limitations section - so a benchmark number for that arm can never be read
as evidence AntiBERTy is validated for VHHs. Confirmed via a full-repo grep
that no doc, report, or docstring makes that claim.

**Verification before merge.** Invariant diffs vs `origin/main` confirmed
empty for `src/her2_numbering.py`, `src/features.py`, `src/clustering.py`,
`src/numbering.py`, `src/eda/sequence_quality.py`, `README.md`,
`.gitignore`, and both frozen parquet artifacts plus the ANARCI numbering
cache. `import src.embeddings` and `import src.embedding_benchmark` succeed
with zero PLM dependencies installed (confirmed both by grep for top-level
`import torch`/`transformers`/`antiberty` and by running the import before
installing anything). With no PLM deps installed, `run_phase5b_validation`
correctly reported all three backends `skipped` with their real
`ModuleNotFoundError`, not a placeholder/zero embedding.

Installed torch/transformers (CPU-only) and ran a real `--subset 20`
Phase 5B validation with ESM-2 150M: cache round-tripped byte-identical at
float16 (`cache_identical: true`), the metadata sidecar carried all five
required provenance fields plus the CDR3-fallback count (0/20 - full
resolution), and the sequence-hash manifest was confirmed robust to a
shuffled lookup order in both a unit test and a live check against the
subset cache. ProtT5 and AntiBERTy stayed correctly "unavailable"
(sentencepiece/antiberty deliberately not installed) throughout - no
ProtT5-XL or AntiBERTy weights were downloaded. `generate_embedding_cache`
(the full-run path) only ever loads `labels.parquet` (~19K rows); nothing
in this PR touches the 1.84M-sequence Tier 3 corpus, and the full labeled
set was never embedded in this session per the task's explicit compute-budget
instruction. Added `tests/test_embedding_cache.py` (9 tests) since PR #9
shipped none for any of the new infrastructure. `pytest -q`: 29 passed (20
existing + 9 new). `python -m src.submit --validate submissions/latest.csv`:
all 5 checks PASS. `git status` clean post-merge, no giant files, no
weights, no new tracked `.pyc`.

PR #10 (`phase5-integration`) merged to `main` via merge commit (repo
convention, matching PRs #1/#4/#6/#8). PR #9 closed with a one-line comment
pointing to #10; `H-branch` was not deleted.

**Status:** MERGED. Phase 5B infrastructure is real and verified on a
small subset; the full labeled-set embedding generation and the scientific
PLM-vs-handcrafted comparison (`src.embedding_benchmark`'s
`reports/Phase5_Report.md`/`scientific_comparison.md`) have **not** been
run - that requires downloading three PLM checkpoints (plus sentencepiece
and the optional `antiberty` package) against ~19K sequences and belongs
on a GPU-enabled environment, not this integration pass. No fabricated or
placeholder benchmark numbers were written for that comparison.
