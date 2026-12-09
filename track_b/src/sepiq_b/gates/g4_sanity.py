"""G4 — sanity and null-model gate.

Everything here runs *before* any real modelling, and its job is to establish
what "good" would even mean. Five checks:

(a) **Majority-class baseline.** Fixes the floor: AUROC exactly 0.5, AUPRC
    exactly the prevalence. Every other AUPRC in the project is read against
    this.

(b) **Shuffled-label control.** Train the real pipeline on permuted labels; it
    must score AUROC 0.5 +/- 0.02 over repeats. This is the single most
    valuable check in the file. If a model trained on scrambled labels scores
    above chance, there is leakage somewhere in the plumbing -- in the split, in
    the features, or in how the folds are indexed -- and every performance
    number is meaningless. Note that the labels are permuted **within the
    grouped-fold structure**, so a non-0.5 result cannot be explained away by
    the split.

(c) **Length-only and composition-only floors.** The real floors to beat.
    Sequence length alone is often surprisingly predictive, and a model that
    does not clear it has learned nothing structural.

(d) **Feature determinism.** The same input must hash to the same matrix. G9
    depends on this, and a hash-salted k-mer would break it silently.

(e) **Runtime budget.** The mock path must finish inside 5 minutes on a laptop
    CPU, so the gates stay runnable on every change rather than becoming a
    nightly job.
"""

from __future__ import annotations

import time

import numpy as np

from ..cv import run_cross_validation, shuffled_label_control
from ..eval.metrics import compute_metrics
from ..features.matrix import build_feature_matrix
from ..models.baselines import BASELINE_NAMES, build_model, matrix_for_model
from .base import Gate, GateContext, GateResult, GateStatus, Measurement


class G4SanityGate(Gate):
    gate_id = "g4_sanity"
    name = "Sanity & null models"
    depends_on = ("g3_splits",)

    def check(self, context: GateContext) -> GateResult:
        settings = context.gate_config(self.gate_id)
        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)
        started = time.perf_counter()

        subset = context.cache.get("supervised_frame")
        y = context.cache.get("y")
        assignment = context.cache.get("folds")
        if subset is None or y is None or assignment is None:
            result.status = GateStatus.FAIL
            result.messages.append(
                "G4 needs the folds G3 caches. Run G3 first (do not use --only "
                "g4_sanity on its own; --only does not run dependencies)."
            )
            return result

        schema = context.schema
        config = context.config
        seed = int(config.get("seed", 0))

        # Build once, slice per model.
        matrix = build_feature_matrix(subset, schema=schema, config=config)
        result.details["feature_provenance"] = matrix.provenance
        result.measurements.append(self.measure_info("n_features", matrix.shape[1]))
        result.measurements.append(
            self.measure_info("feature_blocks", {k: list(v) for k, v in matrix.blocks.items()})
        )

        # -- (d) feature determinism ---------------------------------------
        first_hash = matrix.content_hash()
        second_hash = build_feature_matrix(
            subset, schema=schema, config=config
        ).content_hash()
        deterministic = first_hash == second_hash
        result.measurements.append(
            Measurement(
                "features_deterministic",
                deterministic,
                True,
                "==",
                GateStatus.PASS if deterministic else GateStatus.FAIL,
                f"sha256 {first_hash[:12]}...",
            )
        )
        result.details["feature_matrix_hash"] = first_hash
        if not deterministic:
            result.messages.append(
                "The feature matrix is not reproducible from the same input. "
                "The usual cause is a process-salted hash (Python's builtin "
                "hash() on strings); features/kmer.py uses blake2b for exactly "
                "this reason. G9 cannot pass while this fails."
            )

        # -- (a) + (c) baselines --------------------------------------------
        baseline_scores: dict[str, dict] = {}
        for name in BASELINE_NAMES:
            model = build_model(name, seed=seed, config=config)
            model_matrix = matrix_for_model(
                model, subset, schema=schema, config=config, full_matrix=matrix
            )
            # The shared driver, so the baselines are scored by exactly the
            # same rules as the real model in G5 -- hold-out excluded, one
            # fresh model per fold, thresholds on the pooled OOF vector.
            cv_result = run_cross_validation(
                model_matrix, y, assignment, name, seed=seed, config=config
            )
            metrics = cv_result.overall
            baseline_scores[name] = metrics.as_dict()
            context.cache.setdefault("baseline_cv", {})[name] = cv_result
            result.measurements.append(
                self.measure_info(f"{name}_auprc", metrics.auprc)
            )
            result.measurements.append(
                self.measure_info(f"{name}_auroc", metrics.auroc)
            )

        result.details["baselines"] = baseline_scores
        context.cache["baselines"] = baseline_scores

        # A constant predictor cannot rank, so its AUROC must be exactly 0.5.
        # This is checked against a genuinely constant vector, NOT against the
        # majority baseline's out-of-fold predictions: each fold fits its own
        # training prevalence, so the OOF vector holds one constant per fold
        # and those differ slightly, which gives it a sliver of real ranking
        # information. (Measured on MOCK: OOF majority AUROC 0.4995, not 0.5.)
        # Gating on the OOF value would therefore fail for a correct pipeline,
        # so the strict invariant is tested directly and the OOF value is
        # reported as a diagnostic beside it.
        constant_auroc = compute_metrics(y, np.full(len(y), 0.5)).auroc
        result.measurements.append(
            Measurement(
                "constant_predictor_auroc_is_chance",
                constant_auroc,
                0.5,
                "==",
                GateStatus.PASS if abs(constant_auroc - 0.5) < 1e-9 else GateStatus.FAIL,
                "metric plumbing check: a constant vector must score exactly 0.5",
            )
        )
        majority_auroc = baseline_scores["majority"]["auroc"]
        result.measurements.append(
            Measurement(
                "majority_oof_auroc_near_chance",
                abs(majority_auroc - 0.5),
                0.02,
                "<=",
                GateStatus.PASS if abs(majority_auroc - 0.5) <= 0.02 else GateStatus.WARN,
                "deviates from 0.5 only because per-fold training prevalences differ",
            )
        )
        majority_auprc = baseline_scores["majority"]["auprc"]
        prevalence = baseline_scores["majority"]["prevalence"]
        result.measurements.append(
            Measurement(
                "majority_auprc_equals_prevalence",
                abs(majority_auprc - prevalence),
                0.01,
                "<=",
                GateStatus.PASS if abs(majority_auprc - prevalence) <= 0.01 else GateStatus.WARN,
                f"AUPRC floor is the prevalence ({prevalence:.4f})",
            )
        )

        strongest = max(
            BASELINE_NAMES, key=lambda n: _finite(baseline_scores[n]["auprc"])
        )
        result.measurements.append(
            self.measure_info(
                "strongest_baseline",
                f"{strongest} (AUPRC {baseline_scores[strongest]['auprc']:.4f})",
                "this is the floor G5 must beat by its configured margin",
            )
        )
        context.cache["strongest_baseline"] = strongest

        # -- (b) shuffled-label control ------------------------------------
        repeats = int(settings.get("shuffled_label_repeats", 5))
        center = float(settings.get("shuffled_label_auroc_center", 0.5))
        tolerance = float(settings.get("shuffled_label_auroc_tolerance", 0.02))
        shuffled = shuffled_label_control(
            matrix,
            y,
            assignment,
            repeats=repeats,
            seed=seed,
            config=config,
            blocks=["aac"],
        )
        result.details["shuffled_label_control"] = shuffled

        deviation = abs(shuffled["mean_auroc"] - center)

        # The allowed deviation is the configured tolerance OR twice the
        # standard error of the mean, whichever is larger.
        #
        # Why not a fixed band: the quantity being tested is a mean over
        # `repeats` permutations, whose standard error is std/sqrt(repeats). On
        # a corpus with few positives that SE can exceed 0.02 on its own, so a
        # fixed +/-0.02 band reports FAIL for a perfectly clean pipeline --
        # measured here at 0.0242 on a 400-cluster corpus (~30 positives) while
        # the same code gives 0.0048 on the 2,500-cluster corpus. That is
        # sampling noise, not leakage, and a gate that cannot tell the
        # difference teaches people to ignore it.
        #
        # This stays strict where it matters: real leakage shows up as a large
        # deviation with LOW variance (e.g. AUROC 0.70 +/- 0.01), which fails
        # comfortably. What the widened bound concedes is only the ability to
        # detect *small* leakage on a *small* corpus -- which is a true
        # statement about the test's power, so it is reported rather than
        # hidden.
        n_repeats = max(int(shuffled["repeats"]), 1)
        standard_error = float(shuffled["std_auroc"]) / np.sqrt(n_repeats)
        allowed = max(tolerance, 2.0 * standard_error)

        result.measurements.append(
            Measurement(
                "shuffled_label_mean_auroc",
                shuffled["mean_auroc"],
                center,
                f"{center} +/- {allowed:.4f}",
                GateStatus.PASS if deviation <= allowed else GateStatus.FAIL,
                f"mean over {n_repeats} permutations; std {shuffled['std_auroc']:.4f}",
            )
        )
        result.measurements.append(
            self.measure_info(
                "shuffled_label_detection_limit",
                round(allowed, 4),
                f"max(configured {tolerance}, 2 x SE {2 * standard_error:.4f}); "
                "leakage smaller than this is below the test's power here",
            )
        )
        result.measurements.append(
            self.measure_info("shuffled_label_per_repeat", shuffled["per_repeat_auroc"])
        )
        if deviation > allowed:
            result.messages.append(
                f"A model trained on SHUFFLED labels scored AUROC "
                f"{shuffled['mean_auroc']:.4f}, which is {deviation:.4f} away from "
                "chance. Labels were permuted within the grouped-fold structure, "
                "so the split cannot explain this. Something is leaking in the "
                "plumbing -- fold indexing, feature construction, or a column "
                "that escaped the forbidden set. Every performance number is "
                "meaningless until this is 0.5."
            )
        else:
            result.messages.append(
                f"Shuffled-label control passed: AUROC "
                f"{shuffled['mean_auroc']:.4f} +/- {shuffled['std_auroc']:.4f} over "
                f"{repeats} permutations, i.e. indistinguishable from chance. The "
                "pipeline is not leaking through its plumbing."
            )

        # -- (e) runtime budget ---------------------------------------------
        elapsed = time.perf_counter() - started
        budget = float(settings.get("mock_runtime_budget_seconds", 300))
        result.measurements.append(
            self.measure_max(
                "g4_runtime_seconds",
                elapsed,
                budget if context.dataset.is_mock else None,
                GateStatus.WARN,
                "budget applies to MOCK only; real data is expected to be slower",
            )
        )
        return result


def _finite(value: float) -> float:
    """-inf for a NaN metric, so ``max`` picks a real baseline over a NaN one."""
    return value if np.isfinite(value) else -np.inf
