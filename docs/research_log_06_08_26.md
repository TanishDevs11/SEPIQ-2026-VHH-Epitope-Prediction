# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-06 — PR #7 (H-branch) integration: Phase 5A embedding framework lands on main

**What happened.** PR #7 carried the same stale-base problem as #3 and
#5 — `H-branch` forked before recent fixes on `main` landed, so alongside
the genuinely new Phase 5A payload it also reintroduced reverted content:
a full overwrite of `src/her2_numbering.py` with unrelated VHH-numbering
code (clobbering the HER2-indexing invariant module entirely), a
`src/numbering.py` change reintroducing a stale Phase 3
"UNVERIFIED-PENDING-ANARCI" docstring and a conflicting dual-dispatch
`number_sequences()` API that contradicted `main`'s VERIFIED Phase 4
WSL-bridge design, and stale-draft reversions of
`docs/feature_inventory.md`, `reports/Phase3_Summary.md`, and
`reports/eda/ie_scores.md`. `src/eda/label_analysis.py` and
`src/eda/sequence_statistics.py` were excluded per the standing
redundant-duplicate/His-tag-bug finding from earlier phases.

Posted a full per-file NEW/CONFLICT/REGRESS table as a PR comment before
touching anything, then built a clean `phase5a-integration` branch off
current `main` (PR #8) carrying only the genuine Phase 5A payload: ESM-2/
ProtT5/AntiBERTy backend stubs, `src/embedding_benchmark.py`, the Phase 5
status update to `src/embeddings.py` (phase 3→5, `NotImplementedError`→
`RuntimeError`), and `PLM_REGISTRY` additions to `src/models/registry.py`
(all `available: False`, no fabricated checkpoint hashes or metrics).

**Two fixes made before merge, not after.** The original
`src/embedding_cache.py` keyed cache entries by `model_name+dataset_id` —
effectively one blob per whole dataset, row-order dependent — and
defaulted precision to float32 with no checkpoint hash/pooling/date in
the metadata sidecar. This violated README.md P1 (cache format: float16,
keyed by sequence hash never row index; provenance = model name,
checkpoint hash, pooling scheme, date). Rewrote `EmbeddingCache` to key
every entry by sequence-content SHA-256 hash via a per-model
hash-to-row-index manifest, made `checkpoint_hash`/`pooling`/
`generated_date`/`dtype` required provenance fields enforced by
`validate_metadata()`, and defaulted dtype to float16. Rewrote
`EmbeddingDataset.load_embeddings()` to resolve rows through that hash
manifest instead of positional lookup — verified with a synthetic cache
that shuffled-order lookups still return the correct rows by content
hash, not position.

`configs/phase5_embeddings.yaml` and `reports/Phase5_Plan.md` were
similarly silent on decisions already logged for this project: cache
root pointed at `data/interim/embeddings` instead of the documented
`data/processed/embeddings/`, and neither file mentioned
cluster-representative embedding scope (don't embed the full
1.84M-sequence corpus), the ESM-2 150M-for-sweeps tiering rule, CDR3+
whole-sequence pooling, or the AntiBERTy/AbLang VHH-transfer caveat
(both are trained on conventional VH/VL, not camelid VHH — transfer is
benchmarked, not assumed). Rewrote both files to state these decisions
explicitly, plus a pointer to the existing 90%-identity CV-optimism
caveat from `reports/Phase3_Summary.md`.

**Verification before merge.** Invariant diffs vs `origin/main` confirmed
empty for `src/her2_numbering.py`, `src/features.py`, `src/clustering.py`,
`src/numbering.py`, `src/eda/sequence_quality.py`, `README.md`,
`.gitignore`, and both frozen parquet artifacts. `import src.embeddings`
plus all five new modules and the registry succeed with torch/
transformers **not installed** in this environment (the critical Phase 5A
gate: backends are defined but structurally inert, no eager heavy imports
anywhere — confirmed by grep as well as by import). `pytest -q`: 20
passed. `python -m src.submit --null` + `--validate`: all 5 checks PASS.
`git status` clean post-merge, no `data/raw` writes, no new tracked
`.pyc`/binaries (the two pre-existing tracked `.pyc` files predate this
branch and are unrelated to it).

PR #8 merged to `main` via merge commit (repo convention, matching PRs
#1/#4/#6). PR #7 closed with a comment pointing to #8 and the diagnostic
table; `H-branch` was not deleted.

**Status:** MERGED. Phase 5A is interface-only by design — no PLM
weights installed, no embeddings generated, no inference run this
session. That is Phase 5B.
