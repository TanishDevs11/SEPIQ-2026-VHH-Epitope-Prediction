"""Probability calibration on out-of-fold predictions.

Calibration is where it is easiest to fool yourself, so the rule here is
strict: **a calibrator is never fitted on the predictions it is then used to
score.** Fitting isotonic regression on a fold and evaluating ECE on that same
fold produces a near-zero ECE for any model at all -- isotonic regression is
flexible enough to fit the empirical curve exactly -- so the number would be
meaningless.

:func:`cross_fitted_calibration` enforces it: for each fold, the calibrator is
fitted on the out-of-fold predictions of the **other** folds and applied to
this one. Every calibrated prediction is therefore out-of-sample with respect
to both the model and the calibrator.

Two methods:

* **Isotonic** -- non-parametric and monotone. Flexible, and prone to
  overfitting on few positives, which matters here: at ~3.5% prevalence a fold
  may hold only a few dozen binders.
* **Platt / sigmoid** -- a two-parameter logistic fit. Less flexible, far more
  stable on small positive counts. :func:`choose_method` prefers it below a
  positive-count threshold rather than silently using isotonic everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .metrics import expected_calibration_error

#: Below this many positives, isotonic regression overfits badly enough that
#: Platt scaling is the better default.
ISOTONIC_MIN_POSITIVES = 200


@dataclass
class CalibrationResult:
    """Before/after calibration, with everything needed to judge it."""

    method: str
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    #: Calibration never changes ranking when the map is monotone, so AUROC/
    #: AUPRC must be unchanged. Recorded so that can be verified, not assumed.
    auroc_before: float
    auroc_after: float
    n: int
    n_positive: int
    improved: bool
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "ece_delta": self.ece_after - self.ece_before,
            "brier_before": self.brier_before,
            "brier_after": self.brier_after,
            "auroc_before": self.auroc_before,
            "auroc_after": self.auroc_after,
            "n": self.n,
            "n_positive": self.n_positive,
            "improved": self.improved,
            **self.details,
        }

    def render(self) -> str:
        arrow = "improved" if self.improved else "did NOT improve"
        return (
            f"{self.method}: ECE {self.ece_before:.4f} -> {self.ece_after:.4f} "
            f"({arrow}), Brier {self.brier_before:.4f} -> {self.brier_after:.4f}, "
            f"AUROC {self.auroc_before:.4f} -> {self.auroc_after:.4f} "
            f"(ranking must be unchanged)"
        )


def choose_method(y: np.ndarray, requested: str = "auto") -> str:
    """Pick isotonic or sigmoid, based on how many positives there are.

    Not a cosmetic choice: isotonic regression with 40 positives will happily
    produce a step function that fits the noise, and the resulting
    "calibrated" probabilities are worse than the raw scores.
    """
    if requested != "auto":
        return requested
    n_positive = int(np.asarray(y).astype(int).sum())
    return "isotonic" if n_positive >= ISOTONIC_MIN_POSITIVES else "sigmoid"


def _fit_calibrator(scores: np.ndarray, y: np.ndarray, method: str):
    """Fit one calibrator. Returns a callable mapping score -> probability."""
    scores = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(y).astype(int).ravel()

    if len(np.unique(y)) < 2:
        # Nothing to learn from one class; the honest map is the identity.
        return lambda values: np.clip(np.asarray(values, dtype=float), 0.0, 1.0)

    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(scores, y)
        return lambda values: np.clip(model.predict(np.asarray(values, dtype=float)), 0.0, 1.0)

    if method in ("sigmoid", "platt"):
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        model.fit(scores.reshape(-1, 1), y)
        return lambda values: model.predict_proba(
            np.asarray(values, dtype=float).reshape(-1, 1)
        )[:, 1]

    raise ValueError(f"unknown calibration method {method!r}; use isotonic or sigmoid")


def cross_fitted_calibration(
    y: np.ndarray,
    oof: np.ndarray,
    fold_of_row: np.ndarray,
    scored_mask: np.ndarray | None = None,
    method: str = "auto",
    n_bins: int = 10,
) -> tuple[np.ndarray, CalibrationResult]:
    """Calibrate OOF predictions without ever fitting on the fold being scored.

    For each fold: fit on the other folds' OOF predictions, apply to this one.
    Returns ``(calibrated, result)`` where ``calibrated`` is aligned to ``y``
    and holds NaN wherever ``oof`` did.

    This is the procedure the G6 gate requires. Fitting a single calibrator on
    all OOF predictions and scoring the same predictions would report a
    near-zero ECE for any model and prove nothing.
    """
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(int)
    oof = np.asarray(oof, dtype=float)
    fold_of_row = np.asarray(fold_of_row)
    if scored_mask is None:
        scored_mask = ~np.isnan(oof)
    scored_mask = np.asarray(scored_mask, dtype=bool)

    chosen = choose_method(y[scored_mask], method)
    calibrated = np.full(len(oof), np.nan, dtype=float)

    folds = sorted(set(np.unique(fold_of_row[scored_mask]).tolist()))
    per_fold_method: dict[int, str] = {}

    for fold in folds:
        target = scored_mask & (fold_of_row == fold)
        source = scored_mask & (fold_of_row != fold)
        if not target.any():
            continue
        if not source.any() or len(np.unique(y[source])) < 2:
            # Cannot calibrate this fold out-of-sample; pass the raw scores
            # through rather than fitting on the fold itself.
            calibrated[target] = oof[target]
            per_fold_method[int(fold)] = "identity (no usable out-of-fold data)"
            continue
        mapping = _fit_calibrator(oof[source], y[source], chosen)
        calibrated[target] = mapping(oof[target])
        per_fold_method[int(fold)] = chosen

    before = oof[scored_mask]
    after = calibrated[scored_mask]
    truth = y[scored_mask]

    ece_before = expected_calibration_error(truth, np.clip(before, 0, 1), n_bins=n_bins)
    ece_after = expected_calibration_error(truth, np.clip(after, 0, 1), n_bins=n_bins)
    brier_before = float(np.mean((np.clip(before, 0, 1) - truth) ** 2))
    brier_after = float(np.mean((np.clip(after, 0, 1) - truth) ** 2))

    two_classes = len(np.unique(truth)) >= 2
    auroc_before = float(roc_auc_score(truth, before)) if two_classes else float("nan")
    auroc_after = float(roc_auc_score(truth, after)) if two_classes else float("nan")

    result = CalibrationResult(
        method=chosen,
        ece_before=ece_before,
        ece_after=ece_after,
        brier_before=brier_before,
        brier_after=brier_after,
        auroc_before=auroc_before,
        auroc_after=auroc_after,
        n=int(scored_mask.sum()),
        n_positive=int(truth.sum()),
        improved=ece_after <= ece_before,
        details={
            "per_fold_method": per_fold_method,
            "cross_fitted": True,
            "note": (
                "each fold was calibrated by a calibrator fitted on the OTHER "
                "folds' out-of-fold predictions, so no prediction was scored by "
                "a calibrator that had seen it"
            ),
        },
    )
    return calibrated, result


def fit_final_calibrator(y: np.ndarray, oof: np.ndarray, method: str = "auto"):
    """Fit the calibrator to ship, on all OOF predictions.

    Correct for *deployment* -- a calibrator applied to genuinely new data is
    out-of-sample by definition. It must never be used to produce the ECE that
    G6 reports; use :func:`cross_fitted_calibration` for that.
    """
    y = np.asarray(y).astype(int)
    oof = np.asarray(oof, dtype=float)
    finite = ~np.isnan(oof)
    return _fit_calibrator(oof[finite], y[finite], choose_method(y[finite], method))


def reliability_table(
    y: np.ndarray, scores: np.ndarray, n_bins: int = 10
) -> list[dict[str, float]]:
    """Per-bin predicted-vs-observed rates, for a reliability diagram.

    Quantile bins, for the same reason the ECE uses them: at 3.5% prevalence
    uniform bins put almost everything in the lowest bucket.
    """
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0:
        return []

    edges = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, n_bins + 1)))
    rows: list[dict[str, float]] = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        last = index == len(edges) - 2
        in_bin = (scores >= low) & (scores <= high if last else scores < high)
        count = int(in_bin.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin": index,
                "lower": float(low),
                "upper": float(high),
                "n": count,
                "mean_predicted": float(scores[in_bin].mean()),
                "observed_rate": float(y[in_bin].mean()),
                "gap": float(scores[in_bin].mean() - y[in_bin].mean()),
            }
        )
    return rows
