"""G5 — performance gate.

Passes only if the Stage-1 model beats **the strongest baseline G4 measured**
by a configured margin, *and* its fold-to-fold variance is bounded.

Both halves are load-bearing. A model that beats the baseline on the pooled
out-of-fold vector but swings 0.25 AUPRC between folds has not been shown to
work; it has been shown to get lucky on some clusters. Gating on the mean alone
is how a project talks itself into a result.

The comparison is against the strongest baseline, not the weakest or the
majority class. Beating a constant predictor is not an achievement when
sequence length alone already scores higher.

Primary metric comes from ``SPEC.md``. When the official metric is UNKNOWN the
default is AUPRC -- the right choice for a ~3.5% positive rate, and also the
metric the organisers use for Track A -- and the gate labels it as a default
rather than letting it look sourced.

Everything is reported with a cluster-bootstrap confidence interval, because
rows inside a 93%-identity cluster are not independent and a row-level
interval would be misleadingly narrow.
"""

from __future__ import annotations

import numpy as np

from ..cv import bootstrap_cv_metric, run_cross_validation
from ..eval.metrics import METRIC_DIRECTION
from ..features.matrix import build_feature_matrix
from .base import Gate, GateContext, GateResult, GateStatus, Measurement

#: Metric used when SPEC.md's evaluation metric does not map to one of ours.
FALLBACK_METRIC = "auprc"


def resolve_primary_metric(context: GateContext) -> tuple[str, str]:
    """``(metric, provenance)`` for the metric G5 selects models on.

    The official Track B metric is DockQ, which is a structural measure with no
    counterpart for a per-sequence classifier, so it cannot be used here. That
    is stated in the provenance string rather than silently ignored.
    """
    settings = context.gate_config("g5_performance")
    configured = str(settings.get("default_primary_metric", FALLBACK_METRIC))

    try:
        from .g0_spec import parse_spec_status

        status = parse_spec_status(context.spec_path)
    except Exception:
        return configured, "pipeline.yaml default (SPEC.md unreadable)"

    if status.get("task_mismatch"):
        return (
            configured,
            "pipeline.yaml default; the official Track B metric (DockQ) is "
            "structural and has no counterpart for a per-sequence classifier "
            "(SPEC.md section 2)",
        )
    if status.get("evaluation_metric") in {"UNKNOWN", "UNRESOLVED"}:
        return configured, "pipeline.yaml default; SPEC.md metric is UNKNOWN"
    return configured, "pipeline.yaml default"


class G5PerformanceGate(Gate):
    gate_id = "g5_performance"
    name = "Performance"
    depends_on = ("g4_sanity",)

    def check(self, context: GateContext) -> GateResult:
        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)
        settings = context.gate_config(self.gate_id)

        subset = context.cache.get("supervised_frame")
        y = context.cache.get("y")
        assignment = context.cache.get("folds")
        baselines = context.cache.get("baselines")
        if subset is None or y is None or assignment is None or baselines is None:
            result.status = GateStatus.FAIL
            result.messages.append(
                "G5 needs the folds and baselines that G3 and G4 cache. Run the "
                "gates in order; --only does not run dependencies."
            )
            return result

        schema = context.schema
        config = context.config
        seed = int(config.get("seed", 0))
        y = np.asarray(y).astype(int)
        weights = context.cache.get("sample_weight")

        metric, metric_provenance = resolve_primary_metric(context)
        result.measurements.append(
            self.measure_info("primary_metric", metric, metric_provenance)
        )
        if "default" in metric_provenance:
            result.messages.append(
                f"Primary metric is **{metric}**, chosen as a DEFAULT, not sourced "
                f"from the challenge: {metric_provenance}. It is an internal model-"
                "selection metric only, and no leaderboard position follows from it."
            )

        # -- fit the Stage-1 model ------------------------------------------
        matrix = context.cache.get("feature_matrix")
        if matrix is None:
            matrix = build_feature_matrix(subset, schema=schema, config=config)
            context.cache["feature_matrix"] = matrix

        cv_result = run_cross_validation(
            matrix, y, assignment, "lightgbm", seed=seed, config=config,
            sample_weight=weights,
        )
        context.cache["cv_lightgbm"] = cv_result
        result.details["model_cv"] = cv_result.as_dict()

        score = cv_result.primary(metric)
        fold_std = cv_result.fold_std(metric)

        # -- the margin over the strongest baseline -------------------------
        baseline_name = context.cache.get("strongest_baseline")
        baseline_score = float(baselines[baseline_name][metric])
        margin = score - baseline_score
        required = float(settings.get("min_margin_over_baseline", 0.02))

        higher_is_better = METRIC_DIRECTION.get(metric, "higher") == "higher"
        if not higher_is_better:
            margin = -margin

        result.measurements.append(
            self.measure_info(
                f"model_{metric}", score, f"prevalence {cv_result.overall.prevalence:.4f}"
            )
        )
        result.measurements.append(
            self.measure_info(
                f"baseline_{metric}", baseline_score, f"strongest: {baseline_name}"
            )
        )
        result.measurements.append(
            self.measure_min(
                "margin_over_strongest_baseline",
                margin,
                required,
                GateStatus.FAIL,
                f"model minus {baseline_name}",
            )
        )
        result.measurements.append(
            self.measure_max(
                "fold_std",
                fold_std,
                float(settings.get("max_fold_std", 0.08)),
                GateStatus.FAIL,
                f"{metric} standard deviation across folds",
            )
        )

        # -- the full metric panel -------------------------------------------
        for name in ("auroc", "auprc", "mcc", "f1", "balanced_accuracy"):
            result.measurements.append(
                self.measure_info(f"oof_{name}", cv_result.overall.get(name))
            )
        result.measurements.append(
            self.measure_info(
                "oof_f1_threshold",
                cv_result.overall.f1_threshold,
                "chosen on the pooled OOF vector, not inside a fold",
            )
        )
        result.measurements.append(
            self.measure_info(
                "auprc_lift_over_prevalence",
                cv_result.overall.auprc_lift,
                "AUPRC / prevalence; 1.0 means no better than random",
            )
        )
        result.measurements.append(
            self.measure_info(
                "enrichment_at_1pct",
                cv_result.overall.enrichment_at_1pct,
                "fold enrichment of binders in the top 1% -- the number a wet lab cares about",
            )
        )

        # -- cluster-bootstrap CI --------------------------------------------
        groups = subset[schema.column("cluster")].to_numpy()
        interval = bootstrap_cv_metric(
            cv_result,
            y,
            metric=metric,
            n_resamples=int(settings.get("bootstrap_resamples", 1000)),
            seed=seed,
            groups=groups,
        )
        result.details["bootstrap"] = interval
        result.measurements.append(
            self.measure_info(
                f"{metric}_ci95",
                [round(interval["ci_low"], 4), round(interval["ci_high"], 4)],
                "cluster bootstrap: whole clusters resampled, since rows within "
                "a 93%-identity cluster are not independent",
            )
        )

        # Does the interval clear the baseline? A model whose CI straddles the
        # baseline has not been shown to beat it, even if the point estimate does.
        clears = (
            interval["ci_low"] > baseline_score
            if higher_is_better
            else interval["ci_high"] < baseline_score
        )
        result.measurements.append(
            Measurement(
                "ci_clears_baseline",
                clears,
                True,
                "==",
                GateStatus.PASS if clears else GateStatus.WARN,
                "the bootstrap CI excludes the baseline score",
            )
        )

        # -- per-fold detail --------------------------------------------------
        per_fold = cv_result.summary.get(metric, {}).get("per_fold", [])
        result.measurements.append(
            self.measure_info(
                f"per_fold_{metric}", [round(float(v), 4) for v in per_fold]
            )
        )
        result.measurements.append(
            self.measure_info("n_scored_rows", int(cv_result.scored_mask.sum()))
        )
        result.measurements.append(
            self.measure_info("cv_seconds", round(cv_result.seconds, 1))
        )

        tag = context.data_tag
        result.messages.append(
            f"[{tag}] LightGBM {metric}={score:.4f} "
            f"(95% CI [{interval['ci_low']:.4f}, {interval['ci_high']:.4f}], cluster "
            f"bootstrap, B={interval['n_resamples']}), fold std {fold_std:.4f}, "
            f"vs {baseline_name} {baseline_score:.4f} -> margin {margin:+.4f} "
            f"(required {required:+.4f}). Prevalence {cv_result.overall.prevalence:.4f}, "
            f"so the AUPRC floor is {cv_result.overall.prevalence:.4f} and this is "
            f"{cv_result.overall.auprc_lift:.2f}x it."
        )
        if tag == "MOCK":
            result.messages.append(
                "These are MOCK numbers from a synthetic corpus with a planted "
                "signal. They demonstrate the pipeline runs end to end. They are "
                "NOT evidence about VHH binding, and must never be quoted as a "
                "result."
            )
        if margin < required:
            result.messages.append(
                f"The model does not clear {baseline_name} by the required "
                f"{required} margin. Either the features carry little beyond the "
                "baseline, or the model needs work -- but do NOT lower the margin "
                "to make this pass."
            )

        return result
