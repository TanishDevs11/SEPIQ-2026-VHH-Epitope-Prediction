# Baseline Evaluation Protocol

This protocol defines the Phase 3 baseline evaluation rules for SEPIQ VHH epitope prediction. It uses frozen Phase 2 labels and frozen Phase 2 train/test assignments.

## Frozen Inputs

- Labels are frozen from Phase 2 and must not be regenerated during baseline evaluation.
- Train/test assignments are frozen from Phase 2 and must not be recomputed.
- Cluster assignments and leakage reports are used as evaluation safeguards.

No random splitting.

No data leakage.

## Split Policy

All baselines must use the existing frozen split files. Random train/test splitting is prohibited because related VHH sequences can share strong sequence identity and would otherwise inflate performance estimates.

Cross-validation, when used inside the training set, must be cluster-aware and group-preserving. The configured default is `StratifiedGroupKFold` with a fixed random seed.

## Cluster-Aware Evaluation

Evaluation must respect sequence clusters so that highly similar VHHs do not appear across evaluation boundaries in a way that overstates generalization. Cluster-aware reporting should include performance on the frozen test set and, where applicable, grouped cross-validation performance within training data.

## Leakage Prevention

Feature generation must not use held-out labels, test-set statistics, regenerated labels, regenerated splits, or model outputs from the test set. Preprocessing steps that learn parameters, such as scaling or imputation, must be fit only on training folds and then applied to validation or test data.

Artifacts under `data/raw/` and `data/processed/` are treated as frozen for Phase 3 evaluation. Baseline runs must not regenerate `labels.parquet` or `splits.parquet`.

## Evaluation Metrics

Supported baseline metrics include:

- Accuracy for overall label agreement.
- Balanced accuracy for class-imbalance robustness.
- Macro F1 for class-level performance across epitope labels.
- Weighted F1 for support-weighted multiclass performance.
- Precision and recall per class for epitope-specific error analysis.
- Confusion matrix for inspecting systematic label confusions.

Probabilistic models may also report ROC AUC or average precision when the label structure and class support make those metrics valid.

## Reproducibility

All stochastic components must use the project seed:

```yaml
seed: 42
```

The seed applies to cross-validation shuffling, model initialization, and any randomized preprocessing or hyperparameter search used by classical baselines.

## Supported Baseline Models

Phase 3 supports classical baselines using handcrafted features:

- Logistic regression.
- Random forest.

Additional classical models may be evaluated later only if they follow the same frozen-label, frozen-split, cluster-aware, leakage-free protocol.
