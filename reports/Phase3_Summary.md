# Phase 3 Summary

## Overview

Phase 3 adds a baseline evaluation pipeline and a forward-looking embedding interface on top of the tail-aware handcrafted features and antigen-numbering infrastructure already established earlier in Phase 3 (`#4`).

## Completed Work

- Baseline train/evaluate pipeline (`src/evaluate.py`): trains registered classical classifiers per binary competitor target on the frozen cluster-aware split, reports ROC-AUC, PR-AUC, accuracy, precision, recall, F1, and a confusion matrix.
- Model registry (`src/models/`): `logistic_regression` (scaled, class-balanced) and `random_forest` (class-balanced) constructors.
- Embedding interface (`src/embeddings.py`): defines the public API future protein language model work (Phase 4) will use — model metadata, `.npy` cache save/load — without downloading weights or running inference.
- Baseline evaluation protocol (`reports/baseline_protocol.md`) and experiment config (`configs/baseline.yaml`).
- Feature inventory (`docs/feature_inventory.md`) documenting the 36 handcrafted features `src/features.py` computes on tail-stripped sequences.

## Implemented Modules

- `src/evaluate.py`
- `src/models/__init__.py`, `src/models/registry.py`
- `src/embeddings.py`

`src/features.py`, `src/her2_numbering.py` (antigen numbering), and `src/numbering.py` (VHH/ANARCI numbering) were established earlier and are unchanged by this work.

## Known Limitations

- Protein language model inference is not implemented; `src/embeddings.py` is interface-only.
- Baselines use handcrafted features only; embeddings are not yet available as model inputs.
- `evaluate.py` reports metrics on a single frozen train/test partition (`cv_pool` vs. `frozen_test`), not full grouped cross-validation within `cv_pool` — grouped CV is future work.
- Per the project's 90%-identity clustering caveat (`reports/clustering/`), reported metrics may carry some CV/test optimism from near-duplicate VHH framework sequences surviving within the same split; treat absolute numbers as a baseline reference point, not a final generalization estimate.

## Future Work

Phase 4 will connect the embedding model metadata in `src/embeddings.py` to real inference backends (ESM2, ProtT5, AntiBERTy), generate cached embeddings, and evaluate them against the handcrafted baselines here using the same frozen-split, leakage-free protocol.
