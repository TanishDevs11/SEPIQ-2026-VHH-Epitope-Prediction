# Phase 3 Summary

## Overview

Phase 3 establishes the classical feature, evaluation, leakage-control, numbering, clustering, and embedding-interface infrastructure needed before learned protein language model work begins.

## Completed Work

- Implemented handcrafted sequence feature extraction.
- Added HER2 and antibody numbering utilities.
- Implemented frozen-label and frozen-split evaluation support.
- Added redundancy, clustering, leakage, and cluster-aware analysis utilities.
- Added reporting and figure helpers for labels and clustering.
- Added a Phase 3 embedding framework that defines the public API for future protein language model integration without running inference.
- Documented the feature inventory and baseline evaluation protocol.
- Added a baseline experiment configuration.

## Implemented Modules

- `src/features.py`
- `src/her2_numbering.py`
- `src/evaluate.py`
- `src/models/`
- `src/labels.py`
- `src/splitting.py`
- `src/redundancy.py`
- `src/clustering.py`
- `src/clustering_figures.py`
- `src/labels_figures.py`
- `src/leakage.py`
- `src/numbering.py`
- `src/embeddings.py`

## Known Limitations

- Protein language model inference is not implemented in Phase 3.
- Embedding model weights are not downloaded or initialized.
- Baselines are limited to handcrafted features unless cached embeddings are supplied in a future phase.
- The baseline protocol depends on frozen Phase 2 labels and splits remaining unchanged.

## Future Work

Phase 4 will integrate:

- ESM2
- ProtT5
- AntiBERTy

These models will use the embedding framework created in Phase 3. Phase 4 work should add actual model loading, batched inference, embedding cache generation, and downstream experiments while preserving the frozen-split and leakage-prevention rules defined here.

## Transition to Phase 4

The repository is prepared for Phase 4 once the Phase 3 validation commands pass. The next phase should connect the planned embedding model metadata in `src/embeddings.py` to real inference backends, generate caches in a controlled way, and evaluate learned embeddings against the established handcrafted baselines.
