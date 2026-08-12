# Phase 6 Task 1: ESM-2 150M embeddings for the full labeled set

## Compute mode

GPU MODE. `torch==2.11.0+cu128` on an NVIDIA GeForce RTX 4060 Laptop GPU
(8.6 GB VRAM). Python 3.14 only has CUDA-enabled torch wheels on the `cu128`
index (`cu121`/`cu124`/`cu126` do not publish `cp314` builds yet).

## What was generated

`src.embeddings.generate_embedding_cache(model_name="esm2", device="cuda",
precision="float16")` embedded all 19,367 frozen-labeled-set sequences
(`data/processed/labels.parquet`) with the ESM-2 150M checkpoint
(`facebook/esm2_t30_150M_UR50D`), never the 650M "final config" checkpoint
(README.md P1 model tiering). Runtime: 102.5s on GPU.

Pooling (README.md P1 - never whole-sequence pooling alone): CDR3 mean-pool
concatenated with whole-sequence mean-pool, dimension 640+640=1280. CDR3
spans come from the Phase 4 ANARCI/IMGT numbering cache
(`data/interim/anarci_numbering_cache.parquet`); only 3/19,367 sequences
(0.015%) fell back to using their whole sequence as the CDR3 arm too
(no resolved CDR3 span), recorded in cache metadata as
`cdr3_fallback_count: 3`.

## Cache verification

- Shape: `(19367, 1280)`, dtype `float16` (matches `EmbeddingCache`'s
  `DEFAULT_CACHE_DTYPE`).
- `embedding_sha256` in `esm2.metadata.json` matches
  `EmbeddingCache.verify_hash()` against the written `.npy` file.
- Every one of the 19,367 labeled sequences resolves through
  `EmbeddingCache.resolve_row_indices()` (content-hash-keyed manifest,
  never row position - README.md P1).
- Required provenance fields present: `model_name`, `checkpoint_hash`,
  `pooling`, `generated_date`, `dtype`, plus `device=cuda`,
  `precision=float16`, `seed=42`, `model_id`.

Cache location: `data/processed/embeddings/esm2.{npy,metadata.json,
manifest.json}` - gitignored (`data/processed/` in `.gitignore`), not
committed. This report is the tracked record of what was generated and how
it was verified.

## ProtT5 and AntiBERTy: not cached

Both were attempted and both failed for reasons unrelated to compute mode:

- **ProtT5** (`Rostlab/prot_t5_xl_uniref50`, ~3B params): tokenizer loading
  initially failed on missing `protobuf`/`tiktoken` (installed both). After
  that fix, loading the model itself onto this machine crashed with a
  Rust-level allocator abort (`memory allocation of 66979400 bytes failed`)
  - not a catchable Python exception, a hard process abort. The XL
    checkpoint does not fit this environment's available memory even before
    the float16 cast. No ProtT5 cache was generated; no ProtT5 arm will
    appear in the Task 2 encoder comparison.
- **AntiBERTy**: installed cleanly, but instantiating `AntiBERTyRunner()`
  raises `AttributeError: 'AntiBERTy' object has no attribute
  'all_tied_weights_keys'` inside `transformers` 5.15.0's
  `_finalize_model_loading` - a genuine version incompatibility between the
  `antiberty` package (built against an older transformers internal API)
  and the transformers release available for Python 3.14 in this
  environment. No AntiBERTy cache was generated.

Both are recorded as unavailable with their real errors (via
`src.embeddings.validate_plm_dependencies()` /
`src.esm2_embeddings`-style `dependency_error()` conventions) - neither
produced a placeholder or zero-filled embedding.
