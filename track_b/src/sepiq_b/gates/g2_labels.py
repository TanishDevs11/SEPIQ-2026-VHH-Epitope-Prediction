"""G2 — label-consistency and leakage gate.

The gate that decides whether the modelling can be trusted at all. Four parts:

1. **Label re-derivation.** Re-derives ``Label`` from the two IE-score columns
   and reports the agreement rate. A high rate *proves* the leakage hypothesis
   (the label is a deterministic function of those columns, so they can never
   be features); a low rate means our transcription of the card's rules is
   wrong and ``configs/schema.yaml: label_rules`` is what gets fixed.
2. **``Binary Label`` invariant.** It must be non-null exactly where
   ``Label in {Yes, Not}``.
3. **Forbidden-feature enforcement, verified end to end.** Builds a small
   feature matrix through the enforced path, confirms no forbidden name got in,
   and confirms the injection guard actually fires. A guard that is never
   exercised is a guard that has already rotted.
4. **The read-count leakage probe.** Trains a tiny model on ``Total`` alone and
   another on sequence-derived features, and reports both. This is
   informational by design: if read count predicts the label, that is a fact
   about the assay, and it must still never be used as a feature. Reporting it
   is what converts "we think Total leaks" into a measured number.

Also reports the class balance and how much of the corpus the default training
policy discards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..labels import LabelRules, check_label_agreement
from .base import Gate, GateContext, GateResult, GateStatus, Measurement


class G2LabelLeakageGate(Gate):
    gate_id = "g2_labels"
    name = "Label consistency & leakage"
    depends_on = ("g1_schema",)

    def check(self, context: GateContext) -> GateResult:
        schema = context.schema
        frame: pd.DataFrame = context.dataset.frame
        settings = context.gate_config(self.gate_id)

        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)

        # -- 1. label re-derivation ----------------------------------------
        rules = LabelRules.from_schema(schema)
        agreement = check_label_agreement(frame, schema=schema, rules=rules)
        result.details["label_agreement"] = agreement.as_dict()
        result.details["label_rules"] = {
            "not_target_ie_min": rules.not_target_ie_min,
            "noise_background_ie_max": rules.noise_background_ie_max,
            "yes_background_target_delta_min": rules.yes_background_target_delta_min,
            "yes_target_ie_max": rules.yes_target_ie_max,
            "zero_background_is_positive": rules.zero_background_is_positive,
        }

        warn_below = float(settings.get("label_agreement_warn_below", 0.999))
        fail_below = float(settings.get("label_agreement_fail_below", 0.99))
        rate = agreement.agreement_rate

        agreement_status = GateStatus.PASS
        if rate < fail_below:
            agreement_status = GateStatus.FAIL
        elif rate < warn_below:
            agreement_status = GateStatus.WARN

        result.measurements.append(
            Measurement(
                "label_agreement_rate",
                rate,
                warn_below,
                ">=",
                agreement_status,
                f"FAIL below {fail_below}; re-derived from the two IE-scores",
            )
        )
        result.measurements.append(
            self.measure_info("n_comparable_rows", agreement.n_comparable)
        )
        result.measurements.append(
            Measurement(
                "n_unresolvable_labels",
                agreement.n_unresolvable,
                0,
                "==",
                GateStatus.WARN if agreement.n_unresolvable else GateStatus.PASS,
                "a missing IE-score makes the rules unevaluable",
            )
        )

        if rate >= warn_below:
            result.messages.append(
                f"Label is reproducible from the IE-scores at {rate:.4%} agreement. "
                "This CONFIRMS the leakage hypothesis: 'Background IE-score' and "
                "'Target IE-score' are the target in disguise and must never be "
                "model features. Enforcement: configs/schema.yaml:"
                "forbidden_features + features/matrix.py."
            )
        else:
            result.messages.append(
                f"Label agreement is only {rate:.4%}. The most likely cause is a "
                "wrong threshold in configs/schema.yaml:label_rules, not bad data. "
                f"Disagreement breakdown (provided -> re-derived): "
                f"{agreement.mismatch_counts}. Try flipping "
                "zero_background_is_positive first; it decides which branch a "
                "background IE-score of exactly 0.0 takes."
            )

        # -- 2. Binary Label invariant -------------------------------------
        result.measurements.append(
            Measurement(
                "n_binary_label_violations",
                agreement.n_binary_label_violations,
                0,
                "==",
                GateStatus.PASS if agreement.binary_label_consistent else GateStatus.FAIL,
                "must be non-null exactly where Label is Yes or Not",
            )
        )
        if not agreement.binary_label_consistent:
            result.messages.append(
                f"'Binary Label' is populated inconsistently on "
                f"{agreement.n_binary_label_violations:,} row(s). The card says it "
                "is assigned for Yes/Not only, with other labels 'treated as "
                "pending and not assigned a value'."
            )

        # -- 3. forbidden-feature enforcement, verified --------------------
        enforcement = self._verify_enforcement(context)
        result.details["forbidden_feature_enforcement"] = enforcement
        result.measurements.append(
            Measurement(
                "forbidden_features_blocked",
                enforcement["injection_was_refused"],
                True,
                "==",
                GateStatus.PASS if enforcement["injection_was_refused"] else GateStatus.FAIL,
                "a deliberately injected forbidden column must be refused",
            )
        )
        result.measurements.append(
            Measurement(
                "n_forbidden_names_in_feature_matrix",
                enforcement["n_forbidden_in_matrix"],
                0,
                "==",
                GateStatus.PASS if enforcement["n_forbidden_in_matrix"] == 0 else GateStatus.FAIL,
                "features are built from Sequence alone",
            )
        )
        result.measurements.append(
            self.measure_info(
                "n_forbidden_columns_detected", enforcement["n_forbidden_columns"]
            )
        )
        if not enforcement["injection_was_refused"]:
            result.messages.append(
                "The forbidden-feature guard did NOT fire on an injected column. "
                "Every downstream metric is suspect until this is fixed; see "
                "features/matrix.py::assert_no_forbidden_features."
            )

        # -- 4. read-count leakage probe -----------------------------------
        probe = self._leakage_probe(context, settings)
        result.details["leakage_probe"] = probe
        if probe.get("skipped"):
            result.measurements.append(
                Measurement(
                    "total_only_auroc",
                    float("nan"),
                    None,
                    "",
                    GateStatus.SKIPPED,
                    probe.get("reason", "probe skipped"),
                )
            )
        else:
            warn_above = float(settings.get("total_only_auroc_warn_above", 0.60))
            total_auroc = probe["total_only_auroc"]
            leaks = total_auroc > warn_above
            result.measurements.append(
                Measurement(
                    "total_only_auroc",
                    total_auroc,
                    warn_above,
                    "<=",
                    GateStatus.WARN if leaks else GateStatus.PASS,
                    "informational: read count must stay forbidden either way",
                )
            )
            result.measurements.append(
                self.measure_info("sequence_only_auroc", probe["sequence_only_auroc"])
            )
            if leaks:
                result.messages.append(
                    f"Read count alone reaches AUROC {total_auroc:.3f} on this "
                    f"corpus (vs {probe['sequence_only_auroc']:.3f} for "
                    "sequence-derived features). That is expected -- the label "
                    "comes from enrichment -- and is exactly why 'Total', the "
                    "sublibrary counts and '#ONU ID' (which is ordered by "
                    "descending read count) are forbidden as features. This is a "
                    "WARN, not a FAIL: the fact is informational, the enforcement "
                    "is what matters."
                )

        # -- class balance and the training-set policy ---------------------
        label_column = schema.column("label")
        counts = frame[label_column].value_counts()
        total_rows = int(len(frame))
        n_binder = int(counts.get(schema.label("binder"), 0))
        n_non_binder = int(counts.get(schema.label("non_binder"), 0))
        n_noise = int(counts.get(schema.label("noise"), 0))
        n_non_sig = int(counts.get(schema.label("non_significant"), 0))
        n_supervised = n_binder + n_non_binder

        result.measurements.append(
            self.measure_info(
                "supervised_positive_rate",
                n_binder / n_supervised if n_supervised else 0.0,
                "Yes / (Yes + Not) -- the prevalence every AUPRC must be read against",
            )
        )
        result.measurements.append(
            self.measure_info(
                "fraction_excluded_from_training",
                (n_noise + n_non_sig) / total_rows if total_rows else 0.0,
                "noise + non-sig., excluded by default",
            )
        )
        result.measurements.append(
            Measurement(
                "n_supervised_rows",
                n_supervised,
                100,
                ">=",
                GateStatus.PASS if n_supervised >= 100 else GateStatus.FAIL,
                "Yes + Not; too few makes grouped CV meaningless",
            )
        )

        include_soft = bool(
            context.config.get("training", {}).get(
                "include_non_sig_as_soft_negatives", False
            )
        )
        result.messages.append(
            f"Training policy: {'Yes/Not + non-sig. soft negatives' if include_soft else 'Yes/Not only'}. "
            f"{(n_noise + n_non_sig) / max(total_rows, 1):.1%} of rows are excluded "
            f"({n_noise:,} noise + {n_non_sig:,} non-sig.). The card assigns "
            "'Binary Label' to Yes/Not only and calls the rest 'pending', so "
            "treating them as negatives would be a modelling assumption dressed "
            "as a data fact. The soft-negative experiment exists behind "
            "training.include_non_sig_as_soft_negatives and is off by default. "
            "noise rows are never included: they are clones enriched in the "
            "negative controls, i.e. assay artifacts."
        )

        context.cache["label_agreement"] = agreement
        return result

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _verify_enforcement(context: GateContext) -> dict:
        """Build features through the enforced path and try to break it."""
        from ..features.matrix import (
            ForbiddenFeatureError,
            assert_no_forbidden_features,
            build_feature_matrix,
            forbidden_columns_for,
        )

        frame = context.dataset.frame
        schema = context.schema
        sample = frame.head(200)

        forbidden = forbidden_columns_for(frame.columns, schema)
        matrix = build_feature_matrix(
            sample, schema=schema, config=context.config, blocks=["aac", "physchem"]
        )
        n_in_matrix = len(set(matrix.names) & set(forbidden))

        # Deliberately inject one and require the refusal.
        injection_refused = False
        try:
            assert_no_forbidden_features(
                list(matrix.names) + [schema.column("target_ie")], frame.columns, schema
            )
        except ForbiddenFeatureError:
            injection_refused = True

        return {
            "n_forbidden_columns": len(forbidden),
            "forbidden_columns": forbidden,
            "n_forbidden_in_matrix": n_in_matrix,
            "injection_was_refused": injection_refused,
            "n_features_built": int(matrix.shape[1]),
        }

    @staticmethod
    def _leakage_probe(context: GateContext, settings: dict) -> dict:
        """Read-count-only vs sequence-only, on a subsample.

        Both use the same cheap model and the same rows, so the comparison is
        apples to apples. A single stratified holdout is enough: this is an
        informational probe, not a performance claim, and spending a full
        grouped CV on it would slow every gate run for no added rigour.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split

        from ..features.matrix import build_feature_matrix
        from ..splits import label_to_binary

        schema = context.schema
        frame = context.dataset.frame
        total_column = schema.column("total_reads")
        if total_column not in frame.columns:
            return {"skipped": True, "reason": f"no {total_column!r} column"}

        subset, y, _ = label_to_binary(frame, schema=schema)
        if len(np.unique(y)) < 2 or len(subset) < 50:
            return {"skipped": True, "reason": "too few labelled rows for a probe"}

        max_rows = int(settings.get("leakage_probe_max_rows", 200_000))
        if len(subset) > max_rows:
            rng = np.random.default_rng(int(context.config.get("seed", 0)))
            keep = rng.choice(len(subset), size=max_rows, replace=False)
            subset = subset.iloc[keep].reset_index(drop=True)
            y = y[keep]

        seed = int(context.config.get("seed", 0))
        train_idx, test_idx = train_test_split(
            np.arange(len(subset)), test_size=0.3, random_state=seed, stratify=y
        )

        def score(X: np.ndarray) -> float:
            model = LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=seed
            )
            model.fit(X[train_idx], y[train_idx])
            predicted = model.predict_proba(X[test_idx])[:, 1]
            return float(roc_auc_score(y[test_idx], predicted))

        # log1p because read counts are lognormal over several orders of
        # magnitude; a raw count would make the logistic fit almost flat.
        total = np.log1p(
            pd.to_numeric(subset[total_column], errors="coerce").fillna(0).to_numpy()
        ).reshape(-1, 1)
        total_auroc = score(total)

        sequence_matrix = build_feature_matrix(
            subset, schema=schema, config=context.config, blocks=["aac", "physchem"]
        )
        sequence_auroc = score(sequence_matrix.dense())

        return {
            "skipped": False,
            "n_rows_probed": int(len(subset)),
            "total_only_auroc": total_auroc,
            "sequence_only_auroc": sequence_auroc,
            "note": (
                "Total is log1p-transformed. Both probes use the same rows and "
                "the same model, so the comparison is apples to apples. Neither "
                "number authorises using Total as a feature."
            ),
        }
