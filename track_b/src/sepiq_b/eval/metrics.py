"""Classification metrics, with the context needed to read them honestly.

Two decisions are baked in here.

**AUPRC is always reported next to the positive prevalence.** A PR-AUC of 0.30
is excellent at 3% prevalence and terrible at 50%, because a random classifier
scores exactly the prevalence. Reporting AUPRC without it invites exactly the
misreading the number is prone to, so :class:`MetricResult` carries
``prevalence`` and ``auprc_lift`` (AUPRC / prevalence) and the renderer prints
them together. This also matches the official Track A metric choice (PR-AUC,
SPEC.md section 2).

**Thresholded metrics report the threshold.** F1 "at the best threshold" is not
a number, it is a number plus the threshold that produced it, and a threshold
chosen on the data being scored is optimistically biased. The threshold is
therefore returned, and the CV driver selects it on out-of-fold predictions
only.

Everything is computed from ``(y_true, y_score)`` arrays. Nothing here reads a
DataFrame, so no metric can accidentally see a forbidden column.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

# Metric keys, and whether a larger value is better. Used by the gates so they
# compare in the right direction without hard-coding it per call site.
METRIC_DIRECTION: dict[str, str] = {
    "auroc": "higher",
    "auprc": "higher",
    "auprc_lift": "higher",
    "mcc": "higher",
    "f1": "higher",
    "balanced_accuracy": "higher",
    "ece": "lower",
    "brier": "lower",
    "enrichment_at_1pct": "higher",
    "enrichment_at_5pct": "higher",
}


@dataclass
class MetricResult:
    """One evaluation's metrics plus the context to interpret them."""

    n: int
    n_positive: int
    prevalence: float
    auroc: float
    auprc: float
    auprc_lift: float
    mcc: float
    f1: float
    f1_threshold: float
    balanced_accuracy: float
    brier: float
    ece: float
    enrichment_at_1pct: float
    enrichment_at_5pct: float
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n_positive": self.n_positive,
            "prevalence": self.prevalence,
            "auroc": self.auroc,
            "auprc": self.auprc,
            "auprc_lift": self.auprc_lift,
            "mcc": self.mcc,
            "f1": self.f1,
            "f1_threshold": self.f1_threshold,
            "balanced_accuracy": self.balanced_accuracy,
            "brier": self.brier,
            "ece": self.ece,
            "enrichment_at_1pct": self.enrichment_at_1pct,
            "enrichment_at_5pct": self.enrichment_at_5pct,
            **self.extra,
        }

    def get(self, name: str) -> float:
        value = self.as_dict().get(name)
        if value is None:
            raise KeyError(f"no metric {name!r}; have {sorted(self.as_dict())}")
        return float(value)

    def render(self, tag: str = "") -> str:
        prefix = f"[{tag}] " if tag else ""
        return (
            f"{prefix}n={self.n:,} pos={self.n_positive:,} "
            f"prevalence={self.prevalence:.4f}\n"
            f"{prefix}AUROC={self.auroc:.4f}  "
            f"AUPRC={self.auprc:.4f} (lift x{self.auprc_lift:.2f} over the "
            f"{self.prevalence:.4f} random floor)\n"
            f"{prefix}MCC={self.mcc:.4f}  F1={self.f1:.4f}@thr{self.f1_threshold:.3f}  "
            f"balanced_acc={self.balanced_accuracy:.4f}\n"
            f"{prefix}Brier={self.brier:.4f}  ECE={self.ece:.4f}  "
            f"enrich@1%={self.enrichment_at_1pct:.2f}x "
            f"enrich@5%={self.enrichment_at_5pct:.2f}x"
        )


def _as_arrays(y_true: Any, y_score: Any) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_score {y_score.shape}")
    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains NaN or inf; refusing to score it")
    return y_true, y_score


def best_f1_threshold(y_true: Any, y_score: Any) -> tuple[float, float]:
    """``(f1, threshold)`` at the F1-maximising cut, over EVERY candidate.

    Vectorised, in O(n log n). The obvious implementation -- loop over candidate
    thresholds calling ``f1_score`` -- is O(candidates x n) and was measured at
    ~2 s per call on 20k rows, which made a 1,000-resample bootstrap of any
    metric take minutes (the bootstrap went through ``compute_metrics``, which
    calls this). That is why it is written this way rather than the readable way.

    Method: sort by descending score once, then cumulative sums give the true
    and false positive counts at every possible cut simultaneously. Precision,
    recall and F1 follow elementwise. Only positions where the score actually
    changes are valid cuts (a cut inside a run of tied scores is not
    realisable), so ties are masked out.

    No approximation: every distinct score is considered, so this is exact
    where the previous quantile-capped version was not.
    """
    y_true, y_score = _as_arrays(y_true, y_score)
    n_positive = int(y_true.sum())
    if len(np.unique(y_true)) < 2 or n_positive == 0:
        return 0.0, 0.5

    order = np.argsort(-y_score, kind="stable")
    sorted_scores = y_score[order]
    sorted_labels = y_true[order]

    true_positives = np.cumsum(sorted_labels)
    predicted_positives = np.arange(1, len(sorted_labels) + 1)

    precision = true_positives / predicted_positives
    recall = true_positives / n_positive
    denominator = precision + recall
    f1 = np.where(denominator > 0, 2.0 * precision * recall / np.maximum(denominator, 1e-12), 0.0)

    # A cut is only realisable between two DIFFERENT scores; the last position
    # (predict everything positive) is always realisable.
    realisable = np.empty(len(sorted_scores), dtype=bool)
    realisable[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    realisable[-1] = True
    f1 = np.where(realisable, f1, -1.0)

    best = int(np.argmax(f1))
    return float(max(f1[best], 0.0)), float(sorted_scores[best])


def expected_calibration_error(
    y_true: Any, y_score: Any, n_bins: int = 10, strategy: str = "quantile"
) -> float:
    """Expected calibration error: mean |confidence - accuracy| over bins.

    ``strategy="quantile"`` by default, not ``"uniform"``. With 3% prevalence
    almost every predicted probability lands in the lowest uniform bin, so
    uniform binning reports a near-meaningless ECE dominated by one bucket.
    Quantile binning puts comparable numbers of samples in each bin, which is
    what makes the per-bin accuracy estimate stable.
    """
    y_true, y_score = _as_arrays(y_true, y_score)
    if len(y_true) == 0:
        return 0.0

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_score, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            return float(abs(y_score.mean() - y_true.mean()))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (y_score >= low) & (y_score <= high if high == edges[-1] else y_score < high)
        count = int(in_bin.sum())
        if count == 0:
            continue
        confidence = float(y_score[in_bin].mean())
        accuracy = float(y_true[in_bin].mean())
        total += (count / len(y_true)) * abs(confidence - accuracy)
    return float(total)


def enrichment_at_k(y_true: Any, y_score: Any, fraction: float = 0.01) -> float:
    """Fold enrichment of positives in the top ``fraction`` of ranked scores.

    The most operationally meaningful metric for this task: a wet-lab team
    picks the top N clones to express and test, so "how many more hits than
    random in the top 1%" is the question they actually ask. 1.0 means no
    better than random.
    """
    y_true, y_score = _as_arrays(y_true, y_score)
    prevalence = y_true.mean()
    if prevalence == 0 or len(y_true) == 0:
        return 0.0
    k = max(1, int(round(fraction * len(y_true))))
    top = np.argsort(-y_score, kind="stable")[:k]
    return float(y_true[top].mean() / prevalence)


def compute_metrics(y_true: Any, y_score: Any, n_bins: int = 10) -> MetricResult:
    """Every metric at once, with prevalence attached."""
    y_true, y_score = _as_arrays(y_true, y_score)
    n = int(len(y_true))
    n_positive = int(y_true.sum())
    prevalence = n_positive / n if n else 0.0

    single_class = len(np.unique(y_true)) < 2
    auroc = float("nan") if single_class else float(roc_auc_score(y_true, y_score))
    auprc = float("nan") if single_class else float(average_precision_score(y_true, y_score))
    lift = (auprc / prevalence) if (prevalence > 0 and not single_class) else float("nan")

    f1, threshold = best_f1_threshold(y_true, y_score)
    predicted = (y_score >= threshold).astype(int)
    mcc = 0.0 if single_class else float(matthews_corrcoef(y_true, predicted))
    balanced = 0.5 if single_class else float(balanced_accuracy_score(y_true, predicted))

    # Brier needs probabilities. A score outside [0, 1] (e.g. a raw margin) is
    # min-max rescaled, and the fact is recorded rather than hidden.
    rescaled = y_score
    rescaled_note = None
    if y_score.min() < 0.0 or y_score.max() > 1.0:
        span = y_score.max() - y_score.min()
        rescaled = (y_score - y_score.min()) / span if span > 0 else np.full_like(y_score, 0.5)
        rescaled_note = "scores were min-max rescaled to [0,1] for Brier/ECE"

    brier = float(np.mean((rescaled - y_true) ** 2))
    ece = expected_calibration_error(y_true, rescaled, n_bins=n_bins)

    extra: dict[str, Any] = {}
    if rescaled_note:
        extra["score_rescaled"] = rescaled_note
    if single_class:
        extra["warning"] = "only one class present; AUROC/AUPRC are undefined (NaN)"

    return MetricResult(
        n=n,
        n_positive=n_positive,
        prevalence=prevalence,
        auroc=auroc,
        auprc=auprc,
        auprc_lift=lift,
        mcc=mcc,
        f1=f1,
        f1_threshold=threshold,
        balanced_accuracy=balanced,
        brier=brier,
        ece=ece,
        enrichment_at_1pct=enrichment_at_k(y_true, y_score, 0.01),
        enrichment_at_5pct=enrichment_at_k(y_true, y_score, 0.05),
        extra=extra,
    )


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------


def _single_metric(y_true: np.ndarray, y_score: np.ndarray, metric: str) -> float:
    """One metric, as cheaply as it can be computed.

    The fast paths cover the metrics a bootstrap is actually asked for; anything
    else falls back to the full panel, which is correct but slower.
    """
    if metric == "auroc":
        return float(roc_auc_score(y_true, y_score))
    if metric == "auprc":
        return float(average_precision_score(y_true, y_score))
    if metric == "auprc_lift":
        prevalence = float(y_true.mean())
        if prevalence <= 0:
            return float("nan")
        return float(average_precision_score(y_true, y_score)) / prevalence
    if metric == "f1":
        return best_f1_threshold(y_true, y_score)[0]
    if metric == "enrichment_at_1pct":
        return enrichment_at_k(y_true, y_score, 0.01)
    if metric == "enrichment_at_5pct":
        return enrichment_at_k(y_true, y_score, 0.05)
    return compute_metrics(y_true, y_score).get(metric)


@dataclass
class BootstrapInterval:
    metric: str
    point: float
    low: float
    high: float
    n_resamples: int
    level: float = 0.95

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "point": self.point,
            "ci_low": self.low,
            "ci_high": self.high,
            "n_resamples": self.n_resamples,
            "level": self.level,
        }

    def render(self) -> str:
        return (
            f"{self.metric}={self.point:.4f} "
            f"[{self.low:.4f}, {self.high:.4f}] {self.level:.0%} CI"
        )


def bootstrap_metric(
    y_true: Any,
    y_score: Any,
    metric: str = "auprc",
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    groups: Any = None,
) -> BootstrapInterval:
    """Percentile bootstrap CI for one metric.

    ``groups`` switches to a **cluster bootstrap**: whole clusters are resampled
    instead of individual rows. That is the correct procedure here, because
    rows within a 93%-identity cluster are not independent and a row-level
    bootstrap would report an interval far narrower than the truth. It is also
    what the organisers use for Track A ranking (cluster bootstrap, B = 2,000;
    SPEC.md section 2).
    """
    y_true, y_score = _as_arrays(y_true, y_score)
    rng = np.random.default_rng(seed)

    def evaluate(indices: np.ndarray) -> float:
        labels = y_true[indices]
        if len(np.unique(labels)) < 2:
            return float("nan")
        # Compute ONLY the requested metric. Going through compute_metrics
        # here would recompute the whole panel -- including the threshold
        # search, the calibration error and both enrichments -- once per
        # resample, which made a 1,000-resample interval take minutes.
        return _single_metric(labels, y_score[indices], metric)

    point = evaluate(np.arange(len(y_true)))

    if groups is not None:
        groups = np.asarray(groups)
        unique_groups = np.unique(groups)
        rows_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}

    samples: list[float] = []
    for _ in range(n_resamples):
        if groups is None:
            indices = rng.integers(0, len(y_true), size=len(y_true))
        else:
            drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            indices = np.concatenate([rows_by_group[g] for g in drawn])
        value = evaluate(indices)
        if np.isfinite(value):
            samples.append(value)

    if not samples:
        return BootstrapInterval(metric, point, float("nan"), float("nan"), 0, level)

    alpha = (1.0 - level) / 2.0
    return BootstrapInterval(
        metric=metric,
        point=point,
        low=float(np.quantile(samples, alpha)),
        high=float(np.quantile(samples, 1.0 - alpha)),
        n_resamples=len(samples),
        level=level,
    )


@dataclass
class PairedDelta:
    """A paired bootstrap comparison of two score vectors on the same rows."""

    metric: str
    point_a: float
    point_b: float
    delta: float
    low: float
    high: float
    n_resamples: int
    level: float
    excludes_zero: bool
    fraction_delta_positive: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "point_a": self.point_a,
            "point_b": self.point_b,
            "delta": self.delta,
            "ci_low": self.low,
            "ci_high": self.high,
            "level": self.level,
            "n_resamples": self.n_resamples,
            "excludes_zero": self.excludes_zero,
            "fraction_delta_positive": self.fraction_delta_positive,
        }


def paired_bootstrap_delta(
    y_true: Any,
    score_a: Any,
    score_b: Any,
    metric: str = "auprc",
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    groups: Any = None,
) -> PairedDelta:
    """CI for ``metric(b) - metric(a)`` with BOTH scored on each resample.

    Paired, not two independent intervals: the question "is b better than a"
    is about the difference, and two models evaluated on the same rows have
    highly correlated errors. Comparing two separate intervals for overlap
    throws that correlation away and is far too conservative -- it can call a
    real difference indistinguishable. Resampling once and scoring both
    vectors on the same resampled rows is the correct procedure.

    ``groups`` resamples whole groups (the cluster bootstrap), as
    :func:`bootstrap_metric` does.
    """
    y_true, score_a = _as_arrays(y_true, score_a)
    _, score_b = _as_arrays(y_true, score_b)
    if len(score_b) != len(y_true):
        raise ValueError("score_b has a different length from y_true")
    rng = np.random.default_rng(seed)

    def delta(indices: np.ndarray) -> float:
        labels = y_true[indices]
        if len(np.unique(labels)) < 2:
            return float("nan")
        return _single_metric(labels, score_b[indices], metric) - _single_metric(
            labels, score_a[indices], metric
        )

    all_rows = np.arange(len(y_true))
    point_a = _single_metric(y_true, score_a, metric)
    point_b = _single_metric(y_true, score_b, metric)

    rows_by_group: dict[Any, np.ndarray] = {}
    if groups is not None:
        groups = np.asarray(groups)
        unique_groups = np.unique(groups)
        rows_by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}

    samples: list[float] = []
    for _ in range(n_resamples):
        if groups is None:
            indices = rng.integers(0, len(y_true), size=len(y_true))
        else:
            drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            indices = np.concatenate([rows_by_group[g] for g in drawn])
        value = delta(indices)
        if np.isfinite(value):
            samples.append(value)

    if not samples:
        return PairedDelta(
            metric, point_a, point_b, point_b - point_a, float("nan"), float("nan"),
            0, level, False, float("nan"),
        )

    alpha = (1.0 - level) / 2.0
    low = float(np.quantile(samples, alpha))
    high = float(np.quantile(samples, 1.0 - alpha))
    return PairedDelta(
        metric=metric,
        point_a=float(point_a),
        point_b=float(point_b),
        delta=float(point_b - point_a),
        low=low,
        high=high,
        n_resamples=len(samples),
        level=level,
        excludes_zero=bool(low > 0.0 or high < 0.0),
        fraction_delta_positive=float(np.mean(np.array(samples) > 0.0)),
    )


def rank_average(scores: Sequence[Any], folds: Any = None) -> np.ndarray:
    """Equal-weight mean of percentile ranks, computed within each fold.

    Within fold, because two models' scores are only comparable among rows
    predicted by the same pair of fitted models; ranking across folds would
    mix four different fits' calibrations into one ordering.
    """
    from scipy.stats import rankdata

    arrays = [np.asarray(s, dtype=float) for s in scores]
    if not arrays:
        raise ValueError("rank_average needs at least one score vector")
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("score vectors have different lengths")
    folds = np.zeros(n, dtype=int) if folds is None else np.asarray(folds)

    out = np.zeros(n, dtype=float)
    for fold in np.unique(folds):
        mask = folds == fold
        size = int(mask.sum())
        ranked = [rankdata(a[mask]) / (size + 1.0) for a in arrays]
        out[mask] = np.mean(ranked, axis=0)
    return out


def aggregate_folds(results: list[MetricResult]) -> dict[str, Any]:
    """Mean and std per metric across folds, plus the per-fold values.

    The std matters as much as the mean: a model whose AUPRC is 0.40 +/- 0.25
    across folds has not been shown to work, which is why G5 gates on fold std
    as well as on the mean.
    """
    if not results:
        return {}
    keys = [k for k in METRIC_DIRECTION if k in results[0].as_dict()]
    summary: dict[str, Any] = {"n_folds": len(results)}
    for key in keys:
        values = np.array([r.get(key) for r in results], dtype=float)
        finite = values[np.isfinite(values)]
        summary[key] = {
            "mean": float(finite.mean()) if len(finite) else float("nan"),
            "std": float(finite.std(ddof=0)) if len(finite) else float("nan"),
            "min": float(finite.min()) if len(finite) else float("nan"),
            "max": float(finite.max()) if len(finite) else float("nan"),
            "per_fold": [float(v) for v in values],
        }
    summary["prevalence_per_fold"] = [r.prevalence for r in results]
    return summary
