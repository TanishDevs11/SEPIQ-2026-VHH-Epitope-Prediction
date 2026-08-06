# Phase 3 Summary

## Overview

Phase 3 establishes the classical feature, evaluation, leakage-control,
numbering, clustering, and embedding-interface infrastructure needed before
learned protein language model work begins.

It also adds a baseline evaluation pipeline and a forward-looking embedding
interface on top of the tail-aware handcrafted features and
antigen-numbering infrastructure already established earlier in Phase 3.

## Completed Work

- Implemented handcrafted sequence feature extraction on tail-stripped VHH sequences.
- Added HER2 antigen numbering utilities and VHH antibody numbering utilities.
- Implemented frozen-label and frozen-split evaluation support.
- Added redundancy, clustering, leakage, and cluster-aware analysis utilities.
- Added reporting and figure helpers for labels and clustering.
- Added a baseline train/evaluate pipeline in `src/evaluate.py`: trains registered classical classifiers per binary competitor target on the frozen cluster-aware split, reports ROC-AUC, PR-AUC, accuracy, precision, recall, F1, and a confusion matrix.
- Added a model registry in `src/models/` with `logistic_regression` and `random_forest` Phase 3 baselines, while preserving the registry surface for newer Phase 4 model additions.
- Added a Phase 3 embedding framework in `src/embeddings.py` that defines the public API for future protein language model integration without running inference.
- Documented the feature inventory and baseline evaluation protocol.
- Added a baseline experiment configuration.

## Implemented Modules

- `src/features.py`
- `src/her2_numbering.py`
- `src/evaluate.py`
- `src/models/__init__.py`
- `src/models/registry.py`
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
- `evaluate.py` reports metrics on a single frozen train/test partition (`cv_pool` vs. `frozen_test`), not full grouped cross-validation within `cv_pool`; grouped CV is future work.
- Per the project's 90%-identity clustering caveat (`reports/clustering/`), reported metrics may carry some CV/test optimism from near-duplicate VHH framework sequences surviving within the same split; treat absolute numbers as a baseline reference point, not a final generalization estimate.

## Future Work

Phase 4 will integrate:

- ESM2
- ProtT5
- AntiBERTy

These models will use the embedding framework created in Phase 3. Phase 4
work should add actual model loading, batched inference, embedding cache
generation, and downstream experiments while preserving the frozen-split and
leakage-prevention rules defined here.

## Transition to Phase 4

The repository is prepared for Phase 4 once the Phase 3 validation commands
pass. The next phase should connect the planned embedding model metadata in
`src/embeddings.py` to real inference backends, generate caches in a
controlled way, and evaluate learned embeddings against the established
handcrafted baselines.
