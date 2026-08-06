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
data/interim/embeddings/
  future cache root for .npy, .parquet, and .metadata.json artifacts
```

## Supported PLMs

Phase 5 registers the following planned PLM backends:

- ESM-2: expected pooled embedding dimension 1280
- ProtT5: expected pooled embedding dimension 1024
- AntiBERTy: expected pooled embedding dimension 512

All three are marked unavailable until their weights and inference adapters
are installed in a later phase.

## Future Workflow

1. Install model weights outside the Phase 5 infrastructure work.
2. Enable one backend in `configs/phase5_embeddings.yaml`.
3. Generate embeddings for the frozen Phase 2 label/split dataset.
4. Store embedding arrays as `.npy` or `.parquet` files with
   `.metadata.json` sidecars.
5. Verify cache version, row alignment, and SHA-256 hashes before benchmark
   use.
6. Compare handcrafted features, individual PLM embeddings, and combined
   feature arms using the existing frozen split protocol.

## Expected Outputs

Future embedding runs are expected to produce:

- one embedding artifact per model/dataset pair
- one metadata JSON sidecar per embedding artifact
- benchmark tables comparing handcrafted, ESM-2, ProtT5, AntiBERTy, and
  combined feature arms

Phase 5 intentionally produces no benchmark results.
