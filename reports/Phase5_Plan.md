# Phase 5 Plan: Protein Language Model Infrastructure

## Purpose

Phase 5A introduced the repository infrastructure needed to support Protein
Language Model (PLM) benchmarks while preserving the completed Phase 0-4
preprocessing, labels, splits, handcrafted features, and classical ML
baselines. Phase 5B is the inference phase that infrastructure was built
for: it implements real embedding generation for ESM-2, ProtT5, and
AntiBERTy, and a scientific benchmark comparing PLM embeddings against the
Phase 4 handcrafted-feature baseline (`src/embedding_benchmark.py`).

Phase 5B has been verified end-to-end on a small subset (real ESM-2 150M
inference on `--subset 20`, ProtT5/AntiBERTy exercised via their clean-skip
path with their dependencies absent - see "Phase 5B Validation Status"
below). It has **not** been run against the full labeled set or produced
the scientific PLM-vs-handcrafted comparison numbers: that requires
downloading and running three PLM checkpoints (including sentencepiece for
ProtT5 and the optional `antiberty` package) against ~19K sequences, which
is deliberately out of scope for this integration pass and belongs on a
GPU-enabled environment per the "Recommendations for Phase 6" note this
report's benchmark output carries.

## Architecture

The PLM layer is split into small backend modules with a shared interface:

- `load_model()`
- `generate_embeddings()`
- `embedding_dimension()`
- `model_name()`
- `available()` / `dependency_error()`

Each backend performs real inference when its dependencies (and, for
ESM-2/ProtT5, model weights on first download) are available, and reports
itself unavailable with a specific reason otherwise - never a placeholder
or zero-filled embedding. All heavy imports (torch, transformers,
sentencepiece, antiberty) are lazy: `import src.embeddings` succeeds with
none of them installed.

## Directory Layout

```text
src/
  esm2_embeddings.py
  prott5_embeddings.py
  antiberty_embeddings.py
  embedding_cache.py
  embedding_dataset.py
  embedding_benchmark.py
configs/
  phase5_embeddings.yaml
reports/
  Phase5_Plan.md
data/processed/embeddings/
  cache root for .npy/.parquet artifacts, .metadata.json provenance
  sidecars, and .manifest.json sequence-hash indexes (gitignored)
```

## Supported PLMs

Phase 5 registers the following PLM backends. Each dimension is the cached
(pooled) width - CDR3 mean-pool concatenated with whole-sequence mean-pool,
i.e. 2x the backend's single-arm embedding width:

- ESM-2: pooled embedding dimension 1280 (2 x 640, the 150M sweep
  checkpoint - see Model tiering below; the 650M "final config" checkpoint
  is 2 x 1280 = 2560 and must be requested explicitly, never by default)
- ProtT5: pooled embedding dimension 2048 (2 x 1024)
- AntiBERTy: pooled embedding dimension 1024 (2 x 512)

ESM-2 and ProtT5 report `available` once torch/transformers (and, for
ProtT5, sentencepiece) import successfully. AntiBERTy is gated on the
optional `antiberty` package. None of the three are installed in this
repository's base environment - they are extras (`pip install -e .[plm]`
plus, for AntiBERTy, `pip install antiberty` separately).

**AntiBERTy/AbLang VHH-transfer caveat:** AntiBERTy (and AbLang) are trained
on conventional paired VH/VL antibody sequences, not camelid single-domain
VHH sequences. Nothing about that training distribution guarantees the
learned representation transfers to VHH framework/CDR structure. Domain
transfer must be benchmarked explicitly against the handcrafted and
ESM2/ProtT5 arms once inference lands — it is not assumed to work by
default, and a poor AntiBERTy result would itself be an informative finding,
not a bug.

## Compute Discipline (README.md P1/P2)

- **Cluster before embedding.** Do not embed the full 1.84M-sequence corpus.
  MMseqs2 cluster representatives at 90% identity carry the embedding cost;
  results propagate from each representative to its cluster members. All
  Tier 1 (competition-labelled) clones are embedded at full resolution
  regardless of cluster membership, since labelled data is scarce and must
  not be compressed.
- **Model tiering.** ESM-2 150M for every sweep and ablation; the 650M
  checkpoint only for the final selected configuration. Never run a
  hyperparameter search at 650M.
- **Cache format.** float16, keyed by sequence-content SHA-256 hash (see
  `src/embedding_cache.py`), never by row index or dataset position — a
  re-sorted or regenerated dataframe must still resolve the same cache rows.
- **Provenance per cache entry.** Model name, checkpoint hash, pooling
  scheme, and generation date are required fields on every metadata sidecar
  (`EmbeddingCache.validate_metadata` rejects entries missing any of them).
- **Pooling.** CDR3-weighted pooling alongside whole-sequence mean pooling,
  not whole-sequence pooling alone — CDR3 does most of the antigen contact
  work (see `docs/feature_inventory.md`), and pure whole-sequence pooling
  under-weights it.

## Phase 5B Validation Status

What has actually been run, as of this integration:

- `python -m src.embeddings --benchmark --subset 20` with torch/transformers
  installed (no other PLM weights downloaded): ESM-2 150M loaded and
  encoded 20 real labeled sequences with CDR3+whole-sequence pooling,
  wrote a hash-keyed float16 cache entry with full provenance, and
  round-tripped byte-identical on reload (`cache_identical: true` in
  `reports/phase5/benchmark_results.csv`).
- With sentencepiece and the `antiberty` package absent, ProtT5 and
  AntiBERTy both reported `status: skipped` with their real
  `ModuleNotFoundError` as the reason - not a placeholder/zero embedding.
- `import src.embeddings` and `import src.embedding_benchmark` both
  succeed with zero PLM dependencies installed.

What has **not** been run: embedding generation against the full ~19K-row
labeled set, and the scientific `src.embedding_benchmark` comparison
against the Phase 4 handcrafted baseline. Both require downloading and
running three PLM checkpoints at full labeled-set scale, which is
deliberately out of scope here (see "Recommendations for Phase 6" in the
scientific comparison report once it exists) - this report does not carry
fabricated or placeholder benchmark numbers for that comparison.

## Future Workflow

1. Install the remaining PLM extras (`pip install -e .[plm]` for ESM-2/
   ProtT5; `pip install antiberty` separately) on a machine with enough
   compute for the full labeled set.
2. Generate embeddings for the frozen labeled set (`src.embeddings
   --model all`) using the 150M ESM-2 checkpoint for any sweep/ablation
   work; reserve the 650M checkpoint for the final config.
3. Store embedding arrays as `.npy` files, keyed by sequence hash, with
   `.metadata.json` provenance sidecars and `.manifest.json`
   hash-to-row-index indexes (`src/embedding_cache.py`).
4. Verify cache version, provenance completeness, and SHA-256 hashes before
   benchmark use.
5. Run `src.embedding_benchmark` to compare handcrafted features,
   individual PLM embeddings, and combined feature arms using the existing
   frozen split protocol.
6. If embedding the unlabeled Tier 3 corpus is ever needed, cluster it
   first (MMseqs2, 90% identity) and embed representatives only, per
   `configs/phase5_embeddings.yaml`'s `scope` block - never the full 1.84M
   sequences.

## Expected Outputs

Full embedding runs are expected to produce:

- one embedding artifact per model, keyed by sequence hash (not per
  dataset/split — the same cached embedding is reusable across any split
  that includes that sequence)
- one metadata JSON sidecar per embedding artifact with full provenance
  (model, checkpoint hash, pooling, date)
- benchmark tables comparing handcrafted, ESM-2, ProtT5, AntiBERTy, and
  combined feature arms

Reported benchmark metrics may carry some CV/test optimism from
near-duplicate VHH framework sequences surviving within the same
90%-identity split (see `reports/Phase3_Summary.md`, Known Limitations) —
treat absolute numbers as a baseline reference point, not a final
generalization estimate. Any AntiBERTy number is one data point in an open
comparison, not evidence AntiBERTy is validated for VHHs (see the caveat
above and in `configs/phase5_embeddings.yaml`).
