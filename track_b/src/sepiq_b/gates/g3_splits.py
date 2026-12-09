"""G3 — split-integrity gate.

Builds the cluster-grouped folds that every later stage uses, and proves they
are leak-free before anything is trained on them. The folds are cached on the
gate context, so G4-G6 reuse the exact assignment G3 validated rather than
recomputing it -- two gates disagreeing about which rows are in which fold
would be a silent correctness bug.

Three families of assertion, in descending strength:

* **Exact**: zero clusters and zero sequences spanning folds. These are
  properties grouping is supposed to guarantee, so the expected value is
  exactly 0 and anything else is a bug, not a tolerance to widen.
* **Distributional**: every fold's positive rate within tolerance of the
  global rate, and no fold missing a class.
* **Approximate**: the max-identity proxy between validation and training
  sequences. Reported with its caveat, and a breach is a WARN rather than a
  FAIL because the proxy is coarse by construction.

If the real files turn out to ship an organiser-provided split, that takes
priority over ours and the gate says so.
"""

from __future__ import annotations

import numpy as np

from ..splits import (
    GROUPING_LINKAGE,
    GROUPING_RELEASED,
    check_split_integrity,
    estimate_max_identity_proxy,
    find_organizer_split,
    label_to_binary,
    make_grouped_folds,
    near_duplicate_audit,
)
from .base import Gate, GateContext, GateResult, GateStatus, Measurement


class G3SplitGate(Gate):
    gate_id = "g3_splits"
    name = "Split integrity"
    depends_on = ("g2_labels",)

    def check(self, context: GateContext) -> GateResult:
        schema = context.schema
        frame = context.dataset.frame
        settings = context.gate_config(self.gate_id)
        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)

        # -- organiser-provided split takes priority -----------------------
        organizer_column = find_organizer_split(frame)
        result.measurements.append(
            Measurement(
                "organizer_split_column",
                organizer_column or "none found",
                None,
                "",
                GateStatus.WARN if organizer_column else GateStatus.PASS,
                "an organiser split would take priority over ours",
            )
        )
        if organizer_column:
            result.messages.append(
                f"The data carries a split column {organizer_column!r}. An "
                "organiser-provided split takes priority over our own; use it "
                "and document it rather than regenerating folds. The grouped "
                "folds below were still built, for comparison only."
            )

        include_soft = bool(
            context.config.get("training", {}).get(
                "include_non_sig_as_soft_negatives", False
            )
        )
        subset, y, weights = label_to_binary(
            frame, schema=schema, include_non_sig=include_soft
        )

        if len(np.unique(y)) < 2:
            result.status = GateStatus.FAIL
            result.messages.append(
                "The supervised subset has only one class, so no stratified "
                "grouped split exists. Check G1's label counts."
            )
            return result

        try:
            assignment = make_grouped_folds(
                subset, y, schema=schema, config=context.config
            )
        except ValueError as exc:
            result.status = GateStatus.FAIL
            result.messages.append(str(exc))
            return result

        report = check_split_integrity(subset, y, assignment, schema=schema)
        result.details["split_integrity"] = report.as_dict()

        # Which grouping produced these folds. Reported as a first-class
        # measurement because two runs with the same seed and different
        # groupings produce incomparable metrics and must not look alike.
        grouping = assignment.grouping
        result.details["grouping"] = {
            "grouping": grouping,
            "group_column": assignment.group_column,
            "identity_threshold": assignment.identity_threshold,
            "n_groups": report.n_groups,
            "n_single_row_groups": report.n_singleton_groups,
        }
        result.measurements.append(
            Measurement(
                "grouping",
                grouping,
                GROUPING_LINKAGE,
                "==",
                GateStatus.PASS if grouping == GROUPING_LINKAGE else GateStatus.WARN,
                "linkage is leak-free by construction; released_cluster is not",
            )
        )
        if grouping == GROUPING_RELEASED:
            result.messages.append(
                "Grouping is the released `Cluster` column. That column comes "
                "from greedy centroid clustering, which is not transitive, so "
                "two sequences in different clusters can still be >=93% "
                "identical and land in different folds. The near-duplicate "
                "audit below measures how often that happens. "
                "`cv.grouping: linkage` removes it by construction."
            )
        if report.n_singleton_groups:
            if grouping == GROUPING_LINKAGE:
                result.messages.append(
                    f"{report.n_singleton_groups:,} of {report.n_groups:,} linkage "
                    "groups hold a single row: that row has no neighbour at or "
                    f"above {assignment.identity_threshold:.0%} identity anywhere in "
                    "the labelled corpus. These are the rows a model must "
                    "genuinely generalise to, not recall."
                )
            else:
                result.messages.append(
                    f"{report.n_singleton_groups:,} labelled row(s) have no cluster id "
                    "and were each given their own singleton group "
                    f"({schema.singleton_group_prefix}<row index>). They are NOT dropped and NOT "
                    "pooled: pooling them would both force them into one fold and "
                    "assert they are 93%-identical to each other, which nothing in "
                    "the data says."
                )

        # -- exact ----------------------------------------------------------
        result.measurements.append(
            self.measure_max(
                "shared_clusters_across_folds",
                report.shared_clusters,
                int(settings.get("max_shared_clusters", 0)),
                GateStatus.FAIL,
                "grouping must make this exactly 0",
            )
        )
        result.measurements.append(
            self.measure_max(
                "shared_sequences_across_folds",
                report.shared_sequences,
                int(settings.get("max_shared_sequences", 0)),
                GateStatus.FAIL,
            )
        )
        if report.shared_clusters:
            result.messages.append(
                f"{report.shared_clusters:,} cluster(s) appear in more than one "
                "fold. Near-identical sequences are on both sides of the "
                "train/validation line, so every metric downstream would be "
                "inflated. This is a bug in the splitter, not a threshold to "
                "relax."
            )

        # -- distributional --------------------------------------------------
        result.measurements.append(self.measure_info("n_splits", report.n_splits))
        result.measurements.append(self.measure_info("n_clusters", report.n_groups))
        # A group bigger than 1/n_splits of the data cannot fit inside a fold.
        # `make_grouped_folds` already refuses that, so this records how much
        # headroom is left -- the number to watch if the threshold is lowered.
        group_counts = np.unique(assignment.group_of_row, return_counts=True)[1]
        result.measurements.append(
            self.measure_max(
                "largest_group_fraction_of_rows",
                round(float(group_counts.max()) / float(report.n_rows), 6),
                round(1.0 / report.n_splits, 6),
                GateStatus.FAIL,
                "a group larger than one fold cannot be placed; single linkage "
                "chaining is how this breaks",
            )
        )
        # Rows that arrived with no cluster each became their own group rather
        # than being dropped or pooled into one NaN "cluster". Reported so the
        # substitution is visible in the gate record, not just in the code.
        result.measurements.append(
            self.measure_info(
                "n_singleton_groups",
                report.n_singleton_groups,
                "unclustered rows given their own group id; never dropped",
            )
        )
        result.measurements.append(self.measure_info("n_rows", report.n_rows))
        result.measurements.append(
            self.measure_info("global_positive_rate", report.global_positive_rate)
        )
        result.measurements.append(
            self.measure_max(
                "max_fold_positive_rate_deviation",
                report.max_class_ratio_deviation,
                float(settings.get("class_ratio_tolerance", 0.02)),
                GateStatus.FAIL,
                "absolute deviation from the global positive rate",
            )
        )
        result.measurements.append(
            Measurement(
                "folds_missing_a_class",
                report.empty_class_folds,
                [],
                "==",
                GateStatus.FAIL if report.empty_class_folds else GateStatus.PASS,
                "a fold with one class cannot be scored",
            )
        )
        result.measurements.append(
            self.measure_info("fold_sizes", report.fold_sizes)
        )
        result.measurements.append(
            self.measure_info(
                "holdout_fold",
                assignment.holdout_fold,
                "frozen; excluded from CV so it stays a hold-out",
            )
        )

        smallest_fold_positives = min(
            int((y[assignment.fold_of_row == fold]).sum())
            for fold in range(assignment.n_splits)
        )
        result.measurements.append(
            self.measure_min(
                "min_positives_per_fold",
                smallest_fold_positives,
                10,
                GateStatus.WARN,
                "fewer than ~10 makes a fold's AUPRC very noisy",
            )
        )

        # -- approximate identity -------------------------------------------
        proxy_settings = {
            "sample_size": int(settings.get("identity_proxy_sample_size", 2000)),
            "warn_above": float(settings.get("identity_proxy_warn_above", 0.93)),
        }
        # One representative modelling fold rather than all of them: the proxy
        # is O(sample^2) in sketch comparisons and every fold is drawn by the
        # same splitter, so one is representative and five is five times the cost.
        probe_fold = next(
            (fold for fold, _, _ in assignment.cv_folds()), assignment.holdout_fold
        )
        proxy = estimate_max_identity_proxy(
            subset,
            assignment,
            probe_fold,
            schema=schema,
            sample_size=proxy_settings["sample_size"],
            seed=int(context.config.get("seed", 0)),
        )
        result.details["identity_proxy"] = proxy

        if proxy.get("n_valid_sampled", 0) == 0:
            result.measurements.append(
                Measurement(
                    "max_identity_proxy",
                    float("nan"),
                    None,
                    "",
                    GateStatus.SKIPPED,
                    "fold had no sampleable rows",
                )
            )
        else:
            breached = proxy["max"] > proxy_settings["warn_above"]
            result.measurements.append(
                Measurement(
                    "max_identity_proxy",
                    proxy["max"],
                    proxy_settings["warn_above"],
                    "<=",
                    GateStatus.WARN if breached else GateStatus.PASS,
                    f"{proxy['proxy_method']}; a PROXY, not an alignment",
                )
            )
            result.measurements.append(
                self.measure_info("identity_proxy_p99", proxy["p99"])
            )
            result.measurements.append(
                self.measure_info("identity_proxy_median", proxy["median"])
            )
            result.messages.append(
                f"Max train/validation similarity proxy on fold {probe_fold}: "
                f"{proxy['max']:.3f} (median {proxy['median']:.3f}, p99 "
                f"{proxy['p99']:.3f}) over {proxy['n_valid_sampled']:,} sampled "
                f"validation sequences. Method: {proxy['proxy_method']}. "
                "Read it with the caveat that k-mer Jaccard UNDER-reports true "
                "sequence identity, so a high value is strong evidence of a "
                "near-duplicate while a low value is weaker evidence of its "
                "absence. The absolute level is also inflated by the shared VHH "
                "framework, which every clone has in common regardless of "
                "relatedness -- compare the max against the median, not against 0."
            )
            if breached:
                if grouping == GROUPING_LINKAGE:
                    result.messages.append(
                        f"The proxy exceeds the threshold ({proxy['max']:.3f}), "
                        "but under linkage grouping that is a statement about "
                        "the proxy, not about the split: k-mer Jaccard is "
                        "inflated by the VHH framework every clone shares, and "
                        "the single-linkage closure makes a true >=93% pair "
                        "across folds impossible. Believe the exact audit "
                        "below, which is the same relation the split was built "
                        "from. If the exact audit is 0 and the proxy is high, "
                        "the proxy is wrong."
                    )
                else:
                    result.messages.append(
                        f"The proxy exceeds the 93% clustering threshold "
                        f"({proxy['max']:.3f}). Grouping guarantees no *cluster* "
                        "spans folds, but two distinct clusters can still be "
                        "similar; set `cv.grouping: linkage` so the groups are "
                        "the transitive closure of the >=93% relation."
                    )

        # -- exact near-duplicate audit --------------------------------------
        # The MinHash proxy above is coarse in BOTH directions: on the real
        # corpus it reported a max of 1.000 where the exact Jaccard is 0.962.
        # At ~19k supervised rows the exact computation is affordable, and the
        # question it answers -- "does this validation row have a
        # near-identical TRAINING neighbour?" -- is the one that decides how
        # to read every performance number, so it is measured rather than
        # estimated.
        audit = near_duplicate_audit(
            subset,
            assignment,
            schema=schema,
            identity_threshold=float(settings.get("identity_proxy_warn_above", 0.93)),
        )
        result.details["near_duplicate_audit"] = audit
        if audit.get("computed"):
            fraction = audit["fraction_with_near_identical_training_neighbour"]
            threshold = float(settings.get("max_fraction_near_identical_neighbours", 0.05))
            result.measurements.append(
                Measurement(
                    "fraction_validation_rows_with_near_identical_training_neighbour",
                    fraction,
                    threshold,
                    "<=",
                    GateStatus.WARN if fraction > threshold else GateStatus.PASS,
                    f"true identity >= {audit['identity_threshold']}, exact (not the proxy)",
                )
            )
            result.measurements.append(
                self.measure_info("nearest_neighbour_identity_median", audit["identity_median"])
            )
            result.measurements.append(
                self.measure_info("nearest_neighbour_identity_max", audit["identity_max"])
            )
            if fraction > threshold:
                result.messages.append(
                    f"**{fraction:.1%} of validation rows have a TRAINING neighbour at "
                    f">={audit['identity_threshold']:.0%} true identity** "
                    f"({audit['n_with_near_identical_training_neighbour']:,} of "
                    f"{audit['n_validation_rows_scored']:,}; median nearest-neighbour "
                    f"identity {audit['identity_median']:.3f}, max "
                    f"{audit['identity_max']:.3f}). Zero shared clusters is still "
                    "true -- and still not enough. USEARCH clusters greedily "
                    "around centroids, so two sequences can each be under 93% "
                    "identical to their own centroid while being far more than "
                    "93% identical to EACH OTHER, which puts near-duplicates in "
                    "different clusters and therefore in different folds. "
                    "Consequence: a large part of any score here is "
                    "nearest-neighbour recall, not learned sequence "
                    "determinants. Every metric downstream must be read with "
                    "this caveat. The fix is `cv.grouping: linkage` "
                    "(single-linkage components at >=93%), which makes this "
                    "number zero by construction -- not to relax this "
                    "measurement."
                )
        if (
            audit.get("computed")
            and grouping == GROUPING_LINKAGE
            and audit["fraction_with_near_identical_training_neighbour"] > 0.0
        ):
            # Single linkage is the transitive closure of the >=93% relation,
            # so a validation row with a >=93% training neighbour is impossible.
            # If one appears, the split and the audit disagree about identity
            # and one of them is wrong -- which is a correctness bug, not a
            # tolerance.
            result.status = GateStatus.FAIL
            result.messages.append(
                "A validation row has a training neighbour at or above the "
                "linkage threshold, which single-linkage grouping makes "
                "impossible. The splitter and the audit are using different "
                "identity definitions, or the group ids were computed on "
                "different rows. Do not proceed."
            )

        # Cache for G4-G6 so they reuse exactly the assignment validated here.
        context.cache["supervised_frame"] = subset
        context.cache["y"] = y
        context.cache["sample_weight"] = weights
        context.cache["folds"] = assignment
        return result
