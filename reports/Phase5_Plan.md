# Phase 5 Plan: Protein Language Model Infrastructure

## Purpose

Phase 5 introduces the repository infrastructure needed to support future
Protein Language Model (PLM) benchmarks while preserving the completed Phase
0-4 preprocessing, labels, splits, handcrafted features, and classical ML
baselines. No model weights are downloaded and no embeddings are generated in
this phase.

## Architecture

The PLM layer is split into small backend modules with a shared interface:

- `load_model()`
- `generate_embeddings()`
- `embedding_dimension()`
- `model_name()`
- `available()`

Each backend currently reports its expected embedding dimension and raises a
clear `RuntimeError` if model loading or embedding generation is requested
before weights are installed.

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
  future cache root for .npy/.parquet artifacts, .metadata.json provenance
  sidecars, and .manifest.json sequence-hash indexes (gitignored)
```

## Supported PLMs

Phase 5 registers the following planned PLM backends:

- ESM-2: expected pooled embedding dimension 1280
- ProtT5: expected pooled embedding dimension 1024
- AntiBERTy: expected pooled embedding dimension 512

All three are marked unavailable until their weights and inference adapters
are installed in a later phase.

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

## Future Workflow

1. Install model weights outside the Phase 5 infrastructure work.
2. Enable one backend in `configs/phase5_embeddings.yaml`.
3. Cluster the corpus (if not already clustered) and select the embedding
   scope: cluster representatives at 90% identity plus all Tier 1 labelled
   clones — not the full 1.84M-sequence pool.
4. Generate embeddings for that scope using the 150M checkpoint for any
   sweep/ablation work; reserve the 650M checkpoint for the final config.
5. Store embedding arrays as `.npy` or `.parquet` files, keyed by sequence
   hash, with `.metadata.json` provenance sidecars and `.manifest.json`
   hash-to-row-index indexes.
6. Verify cache version, provenance completeness, and SHA-256 hashes before
   benchmark use.
7. Compare handcrafted features, individual PLM embeddings, and combined
   feature arms using the existing frozen split protocol.

## Expected Outputs

Future embedding runs are expected to produce:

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
generalization estimate.

Phase 5 intentionally produces no benchmark results.
