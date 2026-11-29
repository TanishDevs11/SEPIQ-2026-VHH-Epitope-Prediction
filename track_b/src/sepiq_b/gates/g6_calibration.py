"""G6 — calibration and robustness gate.

Three questions, none of which G5's headline number answers:

1. **Are the probabilities honest?** Calibration is measured on cross-fitted
   out-of-fold predictions: each fold's calibrator is fitted on the *other*
   folds' predictions. Fitting on the fold being scored would report a
   near-zero ECE for any model, since isotonic regression can fit a fold's
   empirical curve exactly.

2. **Does it work everywhere, or only on average?** Performance is stratified
   by cluster size, sequence length, and mother library (B vs C). A model whose
   AUPRC collapses on singleton clusters is a model that recognises families it
   has already seen, which is the failure mode grouped CV exists to expose and
   which a pooled average hides.

3. **Is the ranking stable?** The same pipeline is refit under three seeds and
   the rank correlation between prediction vectors is measured. Unstable ranks
   mean the model is fitting noise, and the top-k clones a wet lab would pick
   would change run to run -- which is the number that actually matters
   operationally.

A note on the mother-library stratification: library membership is derived from
the sublibrary read-count columns, which are **forbidden as features**. Using
them to *stratify a report* is not leakage -- nothing is fed to a model -- but
the distinction is worth stating, so the derivation lives here in the gate
rather than anywhere near ``features/``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..cv import run_cross_validation
from ..eval.calibration import cross_fitted_calibration, reliability_table
from ..eval.metrics import compute_metrics
from .base import Gate, GateContext, GateResult, GateStatus, Measurement

#: A stratum smaller than this cannot support a meaningful AUPRC, so it is
#: reported but not gated.
MIN_STRATUM_SIZE = 100
MIN_STRATUM_POSITIVES = 10


class G6CalibrationGate(Gate):
    gate_id = "g6_calibration"
    name = "Calibration & robustness"
    depends_on = ("g5_performance",)

    def check(self, context: GateContext) -> GateResult:
        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)
        settings = context.gate_config(self.gate_id)

        subset = context.cache.get("supervised_frame")
        y = context.cache.get("y")
        assignment = context.cache.get("folds")
        cv_result = context.cache.get("cv_lightgbm")
        matrix = context.cache.get("feature_matrix")
        if any(x is None for x in (subset, y, assignment, cv_result, matrix)):
            result.status = GateStatus.FAIL
            result.messages.append(
                "G6 needs the CV result G5 caches. Run the gates in order; "
                "--only does not run dependencies."
            )
            return result

        schema = context.schema
        config = context.config
        y = np.asarray(y).astype(int)

        # -- 1. calibration -------------------------------------------------
        calibrated, calibration = cross_fitted_calibration(
            y, cv_result.oof, assignment.fold_of_row, cv_result.scored_mask
        )
        result.details["calibration"] = calibration.as_dict()
        result.details["reliability_before"] = reliability_table(
            y[cv_result.scored_mask], cv_result.scored_oof
        )
        result.details["reliability_after"] = reliability_table(
            y[cv_result.scored_mask], calibrated[cv_result.scored_mask]
        )

        result.measurements.append(
            self.measure_info("calibration_method", calibration.method)
        )
        result.measurements.append(self.measure_info("ece_before", calibration.ece_before))
        result.measurements.append(
            self.measure_max(
                "ece_after",
                calibration.ece_after,
                float(settings.get("max_ece_after_calibration", 0.10)),
                GateStatus.WARN,
                "cross-fitted: no prediction scored by a calibrator that saw it",
            )
        )
        require_improvement = bool(settings.get("require_ece_improvement", True))
        result.measurements.append(
            Measurement(
                "calibration_improved_ece",
                calibration.improved,
                True,
                "==",
                GateStatus.PASS
                if (calibration.improved or not require_improvement)
                else GateStatus.WARN,
                f"{calibration.ece_before:.4f} -> {calibration.ece_after:.4f}",
            )
        )

        # A monotone calibration map cannot change the ranking -- but that
        # statement only holds WITHIN a fold. Cross-fitted calibration fits a
        # different map per fold, so pooling the calibrated predictions mixes
        # several maps and the pooled ranking legitimately changes (measured on
        # MOCK: pooled AUROC 0.8263 -> 0.7866). Gating on the pooled shift
        # would therefore flag a correct calibrator.
        #
        # So the monotonicity invariant is checked per fold, where it actually
        # applies, and the pooled shift is reported as information with its
        # explanation. The pooled shift is a real caveat for anyone ranking
        # clones on pooled calibrated scores: do that on the UNCALIBRATED
        # scores, and use the calibrated ones only when a probability is needed.
        per_fold_shift = self._per_fold_auroc_shift(
            y, cv_result.oof, calibrated, assignment.fold_of_row, cv_result.scored_mask
        )
        result.details["per_fold_auroc_shift"] = per_fold_shift
        result.measurements.append(
            self.measure_max(
                "max_within_fold_auroc_shift",
                per_fold_shift["max_shift"],
                0.01,
                GateStatus.WARN,
                "a monotone map must not reorder WITHIN a fold",
            )
        )
        pooled_shift = abs(calibration.auroc_after - calibration.auroc_before)
        result.measurements.append(
            self.measure_info(
                "pooled_auroc_shift_from_calibration",
                pooled_shift,
                "expected and benign: cross-fitting uses a different map per "
                "fold, so rank clones on uncalibrated scores",
            )
        )
        result.messages.append(f"Calibration: {calibration.render()}")
        if pooled_shift > 0.01:
            result.messages.append(
                f"Pooled AUROC moved {pooled_shift:.4f} under calibration while "
                f"the worst within-fold shift was {per_fold_shift['max_shift']:.4f}. "
                "That is the expected consequence of cross-fitting (one monotone "
                "map per fold, pooled together), not a broken calibrator. "
                "Practical consequence: rank clones on the UNCALIBRATED scores "
                "and use calibrated values only where a probability is needed."
            )

        # -- 2. robustness by stratum ---------------------------------------
        strata = self._build_strata(subset, schema)
        drops: dict[str, float] = {}
        overall_auprc = cv_result.overall.auprc
        stratum_report: dict[str, dict] = {}

        for name, labels in strata.items():
            per_group: dict[str, dict] = {}
            for group in pd.unique(labels):
                mask = (labels == group).to_numpy() & cv_result.scored_mask
                n = int(mask.sum())
                n_positive = int(y[mask].sum())
                entry: dict = {"n": n, "n_positive": n_positive}
                if n >= MIN_STRATUM_SIZE and n_positive >= MIN_STRATUM_POSITIVES:
                    metrics = compute_metrics(y[mask], cv_result.oof[mask])
                    entry.update(
                        {
                            "auprc": metrics.auprc,
                            "prevalence": metrics.prevalence,
                            "auprc_lift": metrics.auprc_lift,
                            "auroc": metrics.auroc,
                            # The drop is measured in LIFT over the stratum's own
                            # prevalence, not raw AUPRC. A stratum with a lower
                            # base rate has a lower AUPRC ceiling, so comparing
                            # raw AUPRC across strata would flag a difference in
                            # prevalence as a robustness failure.
                            "lift_vs_overall": metrics.auprc_lift
                            / max(cv_result.overall.auprc_lift, 1e-9),
                        }
                    )
                    drops[f"{name}={group}"] = (
                        cv_result.overall.auprc_lift - metrics.auprc_lift
                    ) / max(cv_result.overall.auprc_lift, 1e-9)
                else:
                    entry["skipped"] = (
                        f"stratum too small to score (need n>={MIN_STRATUM_SIZE} "
                        f"and positives>={MIN_STRATUM_POSITIVES})"
                    )
                per_group[str(group)] = entry
            stratum_report[name] = per_group

        result.details["robustness"] = stratum_report
        result.details["overall_auprc"] = overall_auprc

        max_drop = max(drops.values(), default=0.0)
        worst = max(drops, key=lambda k: drops[k]) if drops else "none"
        result.measurements.append(
            self.measure_max(
                "max_relative_auprc_lift_drop",
                max_drop,
                float(settings.get("max_subgroup_auprc_drop", 0.15)),
                GateStatus.WARN,
                f"worst stratum: {worst}; measured in lift over each stratum's "
                "own prevalence",
            )
        )
        result.measurements.append(
            self.measure_info("n_strata_scored", len(drops))
        )
        if max_drop > float(settings.get("max_subgroup_auprc_drop", 0.15)):
            result.messages.append(
                f"Performance drops {max_drop:.1%} (in AUPRC lift) on stratum "
                f"{worst} relative to the pooled result. Check whether that "
                "stratum is a group the model cannot generalise to -- a collapse "
                "on singleton clusters in particular would mean the model "
                "recognises families it has already seen rather than learning "
                "sequence determinants."
            )

        # -- 3. rank stability across seeds ---------------------------------
        seeds = [int(s) for s in config.get("seeds", [config.get("seed", 0)])]
        stability = self._rank_stability(matrix, y, assignment, seeds, config, context)
        result.details["rank_stability"] = stability
        result.measurements.append(
            self.measure_min(
                "min_rank_spearman_across_seeds",
                stability["min_spearman"],
                float(settings.get("min_rank_spearman_across_seeds", 0.90)),
                GateStatus.WARN,
                f"over seeds {seeds}; pairwise minimum",
            )
        )
        result.measurements.append(
            self.measure_info("seed_auprc_values", stability["auprc_per_seed"])
        )
        result.measurements.append(
            self.measure_info(
                "top1pct_overlap_across_seeds",
                stability["min_top1pct_overlap"],
                "fraction of the top 1% of clones shared between seeds -- the "
                "set a wet lab would actually pick",
            )
        )
        result.messages.append(
            f"Rank stability over seeds {seeds}: Spearman "
            f"{stability['min_spearman']:.4f} (min pairwise), top-1% overlap "
            f"{stability['min_top1pct_overlap']:.2%}, AUPRC "
            f"{stability['auprc_per_seed']}."
        )

        if context.data_tag == "MOCK":
            result.messages.append(
                "MOCK data: these calibration and robustness numbers describe a "
                "synthetic corpus and are a pipeline check only."
            )

        context.cache["calibrated_oof"] = calibrated
        context.cache["calibration_result"] = calibration
        return result

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _per_fold_auroc_shift(y, raw, calibrated, fold_of_row, scored_mask) -> dict:
        """Within-fold AUROC before vs after calibration.

        This is where the monotonicity invariant actually applies: inside one
        fold a single monotone map was used, so the ranking -- and therefore
        AUROC -- must be unchanged to numerical precision.
        """
        from sklearn.metrics import roc_auc_score

        y = np.asarray(y).astype(int)
        shifts: dict[str, float] = {}
        for fold in sorted(set(np.unique(fold_of_row[scored_mask]).tolist())):
            mask = scored_mask & (fold_of_row == fold)
            if not mask.any() or len(np.unique(y[mask])) < 2:
                continue
            before = float(roc_auc_score(y[mask], raw[mask]))
            after = float(roc_auc_score(y[mask], calibrated[mask]))
            shifts[str(int(fold))] = round(abs(after - before), 6)
        return {
            "per_fold": shifts,
            "max_shift": max(shifts.values(), default=0.0),
            "note": (
                "within one fold a single monotone map is applied, so AUROC "
                "must be unchanged; the pooled shift is a different quantity"
            ),
        }

    @staticmethod
    def _build_strata(frame: pd.DataFrame, schema) -> dict[str, pd.Series]:
        """Stratification variables for the robustness report.

        None of these is ever a model feature; they slice the *report*. The
        mother-library variable in particular is derived from the sublibrary
        read-count columns, which are forbidden as features -- deriving it here,
        inside the gate, keeps that derivation away from ``features/``.
        """
        strata: dict[str, pd.Series] = {}

        size_column = schema.column("cluster_size")
        if size_column in frame.columns:
            sizes = pd.to_numeric(frame[size_column], errors="coerce").fillna(1)
            strata["cluster_size"] = pd.cut(
                sizes,
                bins=[0, 1, 3, 10, np.inf],
                labels=["singleton", "2-3", "4-10", "11+"],
            ).astype(str)

        sequences = frame[schema.column("sequence")].astype(str)
        lengths = sequences.str.len()
        # Tertiles rather than fixed cut points: VHH lengths are tightly
        # clustered, so absolute bins would leave most strata empty.
        try:
            strata["sequence_length"] = pd.qcut(
                lengths, q=3, labels=["short", "medium", "long"], duplicates="drop"
            ).astype(str)
        except (ValueError, IndexError):
            pass

        library_columns = [c for c in frame.columns if schema.is_sublibrary_column(c)]
        b_columns = [c for c in library_columns if "-B-" in c or c.endswith("-B")]
        c_columns = [c for c in library_columns if "-C-" in c or c.endswith("-C")]
        if b_columns and c_columns:
            b_reads = frame[b_columns].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
            c_reads = frame[c_columns].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
            strata["mother_library"] = np.where(
                (b_reads > 0) & (c_reads > 0),
                "both",
                np.where(b_reads > 0, "B", np.where(c_reads > 0, "C", "neither")),
            )
            strata["mother_library"] = pd.Series(
                strata["mother_library"], index=frame.index
            )

        return strata

    @staticmethod
    def _rank_stability(matrix, y, assignment, seeds, config, context) -> dict:
        """Refit under several seeds and compare the prediction rankings."""
        from scipy.stats import spearmanr

        predictions: dict[int, np.ndarray] = {}
        auprc: dict[int, float] = {}

        for seed in seeds:
            cached = context.cache.get("cv_lightgbm")
            if cached is not None and cached.seed == seed:
                run = cached
            else:
                run = run_cross_validation(
                    matrix,
                    y,
                    assignment,
                    "lightgbm",
                    seed=seed,
                    config=config,
                    sample_weight=context.cache.get("sample_weight"),
                )
            predictions[seed] = run.oof
            auprc[seed] = round(float(run.overall.auprc), 4)

        mask = context.cache["cv_lightgbm"].scored_mask
        correlations: dict[str, float] = {}
        overlaps: dict[str, float] = {}
        k = max(1, int(0.01 * int(mask.sum())))

        seed_list = list(seeds)
        for i, left in enumerate(seed_list):
            for right in seed_list[i + 1 :]:
                a, b = predictions[left][mask], predictions[right][mask]
                correlation = float(spearmanr(a, b).statistic)
                correlations[f"{left}~{right}"] = round(correlation, 4)
                top_a = set(np.argsort(-a, kind="stable")[:k].tolist())
                top_b = set(np.argsort(-b, kind="stable")[:k].tolist())
                overlaps[f"{left}~{right}"] = round(len(top_a & top_b) / k, 4)

        return {
            "seeds": seed_list,
            "pairwise_spearman": correlations,
            "min_spearman": min(correlations.values(), default=1.0),
            "pairwise_top1pct_overlap": overlaps,
            "min_top1pct_overlap": min(overlaps.values(), default=1.0),
            "auprc_per_seed": auprc,
            "top_k": k,
        }
