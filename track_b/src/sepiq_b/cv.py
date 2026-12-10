"""The cross-validation driver. One implementation, used by G4, G5, G6 and train_cv.

Having exactly one of these matters more than it looks. The subtle mistakes in
CV code are all of the "two call sites disagree" kind:

* one path scores the hold-out fold and another does not, so two reported
  numbers are not comparable;
* one path picks the F1 threshold inside the fold and another on the pooled
  out-of-fold vector, so one is optimistically biased;
* one path refits on the full data before predicting and another does not.

So the rules are enforced here, once:

1. **The hold-out fold is never scored during development.** Its rows keep NaN
   in the OOF vector and are excluded by ``scored_mask``.
2. **A fold's model only ever sees that fold's training rows.** The model is
   constructed fresh per fold -- reusing one instance would let state leak
   between folds.
3. **Thresholds are chosen on the pooled OOF vector, never per fold.** A
   threshold fitted inside the fold it is evaluated on is biased.
4. **Per-fold metrics and pooled-OOF metrics are both reported.** They answer
   different questions: the pooled number is the point estimate, the spread
   across folds is how much to trust it.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .eval.metrics import MetricResult, aggregate_folds, bootstrap_metric, compute_metrics
from .features.matrix import FeatureMatrix
from .models.baselines import FitResult, build_model
from .splits import FoldAssignment


def slice_matrix(matrix: FeatureMatrix, indices: np.ndarray) -> FeatureMatrix:
    """Row-slice a feature matrix, keeping names and block layout intact."""
    return FeatureMatrix(
        X=matrix.X[indices],
        names=list(matrix.names),
        blocks=dict(matrix.blocks),
        provenance=dict(matrix.provenance),
    )


def restrict_to_blocks(matrix: FeatureMatrix, blocks: list[str]) -> FeatureMatrix:
    """Column-slice one or more blocks out of a feature matrix."""
    from scipy import sparse

    pieces = []
    names: list[str] = []
    layout: dict[str, tuple[int, int]] = {}
    for block in blocks:
        start, stop = matrix.blocks[block]
        pieces.append(matrix.X[:, start:stop])
        layout[block] = (len(names), len(names) + (stop - start))
        names.extend(matrix.names[start:stop])
    X = (
        sparse.hstack(pieces, format="csr")
        if any(sparse.issparse(p) for p in pieces)
        else np.hstack([np.asarray(p) for p in pieces])
    )
    return FeatureMatrix(X=X, names=names, blocks=layout)


@dataclass
class CVResult:
    """Everything one cross-validated model run produced."""

    model_name: str
    #: Out-of-fold predictions aligned to ``y``; NaN on hold-out rows.
    oof: np.ndarray
    #: True where ``oof`` is a genuine out-of-fold prediction.
    scored_mask: np.ndarray
    per_fold: list[MetricResult]
    overall: MetricResult
    summary: dict[str, Any]
    fit_results: list[FitResult] = field(default_factory=list)
    seconds: float = 0.0
    seed: int = 0

    @property
    def scored_oof(self) -> np.ndarray:
        return self.oof[self.scored_mask]

    def primary(self, metric: str) -> float:
        return self.overall.get(metric)

    def fold_std(self, metric: str) -> float:
        entry = self.summary.get(metric)
        return float(entry["std"]) if isinstance(entry, dict) else float("nan")

    def as_dict(self) -> dict[str, Any]:
        """Aggregate-only, so it is safe to write into a tracked report.

        Deliberately excludes ``oof``: a per-clone prediction vector is
        row-level derived data from a licensed corpus and must not be committed
        (CLAUDE.md rule 1).
        """
        return {
            "model": self.model_name,
            "seed": self.seed,
            "n_scored": int(self.scored_mask.sum()),
            "n_folds": len(self.per_fold),
            "seconds": round(self.seconds, 2),
            "overall": self.overall.as_dict(),
            "per_fold_summary": self.summary,
            "fit_seconds_per_fold": [round(f.fit_seconds, 2) for f in self.fit_results],
            "n_features": self.fit_results[0].n_features if self.fit_results else 0,
        }


def run_cross_validation(
    matrix: FeatureMatrix,
    y: np.ndarray,
    assignment: FoldAssignment,
    model_name: str,
    seed: int = 0,
    config: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
    exclude_holdout: bool = True,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> CVResult:
    """Cluster-grouped cross-validation for one model.

    ``exclude_holdout=False`` is for the final hold-out evaluation only, and
    should be run once, at the end, deliberately.

    ``progress``, if given, is called once per fold with a small aggregate
    dict (fold, fold index, fold count, rows, fit seconds, fold AUPRC). It
    only observes: nothing it returns is used.
    """
    started = time.perf_counter()
    y = np.asarray(y).astype(int)
    config = config or {}

    oof = np.full(len(y), np.nan, dtype=float)
    per_fold: list[MetricResult] = []
    fit_results: list[FitResult] = []

    folds = list(assignment.cv_folds(exclude_holdout=exclude_holdout))
    for position, (fold, train_idx, valid_idx) in enumerate(folds):
        # Fresh model per fold: reusing one instance would carry state across
        # folds, which is a silent leak.
        model = build_model(model_name, seed=seed, config=config)
        weights = None if sample_weight is None else sample_weight[train_idx]
        train = slice_matrix(matrix, train_idx)
        fit_results.append(model.fit(train, y[train_idx], sample_weight=weights))
        del train
        valid = slice_matrix(matrix, valid_idx)
        predictions = model.predict_proba(valid)
        oof[valid_idx] = predictions
        # Release the fitted model (a LightGBM booster holds its binned
        # training data and histogram pool) and the row slices before the
        # next fold allocates its own; on the real corpus that is the
        # difference between one fold's memory and several.
        del model, valid
        gc.collect()

        fold_metrics = None
        if len(np.unique(y[valid_idx])) >= 2:
            fold_metrics = compute_metrics(y[valid_idx], predictions)
            per_fold.append(fold_metrics)
        if progress is not None:
            progress(
                {
                    "fold": int(fold),
                    "index": position + 1,
                    "n_folds": len(folds),
                    "n_train": int(len(train_idx)),
                    "n_valid": int(len(valid_idx)),
                    "fit_seconds": float(fit_results[-1].fit_seconds),
                    "auprc": float(fold_metrics.auprc) if fold_metrics else float("nan"),
                }
            )

    scored_mask = ~np.isnan(oof)
    overall = compute_metrics(y[scored_mask], oof[scored_mask])

    return CVResult(
        model_name=model_name,
        oof=oof,
        scored_mask=scored_mask,
        per_fold=per_fold,
        overall=overall,
        summary=aggregate_folds(per_fold),
        fit_results=fit_results,
        seconds=time.perf_counter() - started,
        seed=seed,
    )


def bootstrap_cv_metric(
    result: CVResult,
    y: np.ndarray,
    metric: str = "auprc",
    n_resamples: int = 1000,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Bootstrap CI for a CV result's pooled OOF metric.

    ``groups`` should be the cluster ids of the scored rows, which switches to
    the cluster bootstrap -- the correct procedure, because rows inside a
    93%-identity cluster are not independent.
    """
    y = np.asarray(y).astype(int)
    scored_groups = None if groups is None else np.asarray(groups)[result.scored_mask]
    interval = bootstrap_metric(
        y[result.scored_mask],
        result.scored_oof,
        metric=metric,
        n_resamples=n_resamples,
        seed=seed,
        groups=scored_groups,
    )
    return interval.as_dict()


def shuffled_label_control(
    matrix: FeatureMatrix,
    y: np.ndarray,
    assignment: FoldAssignment,
    repeats: int = 5,
    seed: int = 0,
    config: dict[str, Any] | None = None,
    model_name: str = "logistic_aac",
    blocks: list[str] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train on permuted labels; the result must be chance.

    The labels are permuted while the fold assignment is held **fixed**, which
    is what makes this a test of the plumbing rather than of the split: if the
    split were leaking, that would show up as above-chance performance here
    even though the permuted labels carry no information at all.

    A cheap model by default. The control is about whether information reaches
    the model it should not, not about model capacity, and a 400-tree ensemble
    per permutation per fold would blow G4's runtime budget for no added
    sensitivity.
    """
    y = np.asarray(y).astype(int)
    working = matrix if blocks is None else restrict_to_blocks(matrix, blocks)

    scores: list[float] = []
    for repeat in range(repeats):
        rng = np.random.default_rng(seed + 1000 + repeat)
        permuted = rng.permutation(y)
        result = run_cross_validation(
            working,
            permuted,
            assignment,
            model_name=model_name,
            seed=seed,
            config=config,
            progress=(
                None
                if progress is None
                else lambda info, r=repeat: progress({**info, "repeat": r + 1, "repeats": repeats})
            ),
        )
        if np.isfinite(result.overall.auroc):
            scores.append(result.overall.auroc)
        del result
        gc.collect()

    array = np.array(scores, dtype=float)
    return {
        "repeats": int(len(array)),
        "mean_auroc": float(array.mean()) if len(array) else float("nan"),
        "std_auroc": float(array.std(ddof=0)) if len(array) else float("nan"),
        "per_repeat_auroc": [float(v) for v in array],
        "model": model_name,
        "note": (
            "labels permuted within the fixed grouped-fold structure, so a "
            "non-chance result cannot be attributed to the split"
        ),
    }
