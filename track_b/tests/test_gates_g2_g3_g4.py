"""Tests for G2 (labels/leakage), G3 (splits) and G4 (sanity/null models).

These three gates share a context because G3 caches the folds G4 reuses, so
they are tested together against one session-scoped run rather than three
separate ones -- which also exercises the caching contract itself.

Each gate additionally gets corruption tests: a gate that only passes on good
data proves nothing.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from sepiq_b import load_schema

from sepiq_b.gates.base import GateContext, GateStatus
from sepiq_b.gates.g2_labels import G2LabelLeakageGate
from sepiq_b.gates.g3_splits import G3SplitGate
from sepiq_b.gates.g4_sanity import G4SanityGate
from sepiq_b.io import Dataset, frame_hash

# Physical column names, resolved from configs/schema.yaml at import time.
#
# Tests must not hard-code a CSV header. The dataset card and the shipped
# files disagree about spelling (`Sequence` vs `sequence`, `Cluster size` vs
# `Cluster_size`, ...), so a hard-coded literal silently asserts the wrong
# thing as soon as the other spelling appears -- which is what happened when
# the real headers were read on 2026-12-09. Resolved at module scope rather
# than via a fixture so that `@pytest.mark.parametrize` can use them too.
_COLUMN = load_schema().column
ID = _COLUMN("id")
SEQ = _COLUMN("sequence")
TOTAL = _COLUMN("total_reads")
LABEL = _COLUMN("label")
BINARY_LABEL = _COLUMN("binary_label")
CLUSTER = _COLUMN("cluster")
CLUSTER_NUMBER = _COLUMN("cluster_number")
CLUSTER_SIZE = _COLUMN("cluster_size")
BACKGROUND_IE = _COLUMN("background_ie")
TARGET_IE = _COLUMN("target_ie")


def _context(frame, schema, config):
    dataset = Dataset(
        frame=frame, source="mock", data_hash=frame_hash(frame), schema=schema
    )
    return GateContext(source="mock", schema=schema, config=config, dataset=dataset)


@pytest.fixture(scope="module")
def pipeline_run(mock_frame, schema, config):
    """G2 -> G3 -> G4 against one shared context, as the runner does."""
    context = _context(mock_frame, schema, config)
    g2 = G2LabelLeakageGate().run(context)
    g3 = G3SplitGate().run(context)
    g4 = G4SanityGate().run(context)
    return {"context": context, "g2": g2, "g3": g3, "g4": g4}


def _measurement(result, name):
    return next(m for m in result.measurements if m.name == name)


def _has(result, name):
    return any(m.name == name for m in result.measurements)


# ---------------------------------------------------------------------------
# G2
# ---------------------------------------------------------------------------


def test_g2_confirms_the_leakage_hypothesis(pipeline_run):
    """The point of re-deriving the label: a ~100% agreement rate PROVES the
    IE-scores are the target in disguise."""
    result = pipeline_run["g2"]
    assert _measurement(result, "label_agreement_rate").value == pytest.approx(1.0)
    assert any("CONFIRMS the leakage hypothesis" in m for m in result.messages)


def test_g2_verifies_the_forbidden_feature_guard_actually_fires(pipeline_run):
    """A guard that is never exercised is a guard that has already rotted, so
    G2 injects a forbidden column and requires the refusal."""
    result = pipeline_run["g2"]
    assert _measurement(result, "forbidden_features_blocked").value is True
    assert _measurement(result, "n_forbidden_names_in_feature_matrix").value == 0


def test_g2_detects_the_read_count_correlation(pipeline_run):
    """The mock plants it deliberately; a probe that missed it would be
    worthless on real data."""
    result = pipeline_run["g2"]
    total_auroc = _measurement(result, "total_only_auroc").value
    assert total_auroc > 0.6
    assert any("forbidden as features" in m for m in result.messages)


def test_g2_read_count_leakage_is_a_warn_not_a_fail(pipeline_run):
    """It is a fact about the assay, not a defect in the pipeline: the
    enforcement is what matters, and that passed."""
    result = pipeline_run["g2"]
    assert _measurement(result, "total_only_auroc").status is GateStatus.WARN
    assert result.status is GateStatus.WARN


def test_g2_reports_the_excluded_fraction(pipeline_run):
    result = pipeline_run["g2"]
    excluded = _measurement(result, "fraction_excluded_from_training").value
    assert 0.4 < excluded < 0.7
    assert any("soft-negative" in m.lower() for m in result.messages)


def test_g2_fails_on_badly_inconsistent_labels(mock_frame, schema, config):
    """Corrupt a quarter of the labels: agreement must fall below the fail
    threshold and the message must point at the config, not the data."""
    corrupted = mock_frame.copy()
    corrupted[LABEL] = corrupted[LABEL].astype(object)
    n_bad = int(0.25 * len(corrupted))
    corrupted.loc[corrupted.index[:n_bad], LABEL] = "noise"
    result = G2LabelLeakageGate().run(_context(corrupted, schema, config))
    assert result.status is GateStatus.FAIL
    assert _measurement(result, "label_agreement_rate").value < 0.99
    assert any("schema.yaml:label_rules" in m for m in result.messages)


def test_g2_fails_on_a_broken_binary_label(mock_frame, schema, config):
    corrupted = mock_frame.copy()
    corrupted[BINARY_LABEL] = corrupted[BINARY_LABEL].astype("object")
    corrupted.loc[corrupted.index[:40], BINARY_LABEL] = None
    result = G2LabelLeakageGate().run(_context(corrupted, schema, config))
    assert result.status is GateStatus.FAIL
    assert _measurement(result, "n_binary_label_violations").value > 0


def test_g2_skips_the_probe_without_a_read_count_column(mock_frame, schema, config):
    """A missing optional column must degrade gracefully, not crash the gate."""
    result = G2LabelLeakageGate().run(
        _context(mock_frame.drop(columns=[TOTAL]), schema, config)
    )
    assert _measurement(result, "total_only_auroc").status is GateStatus.SKIPPED


def test_g2_details_contain_no_sequences(pipeline_run, mock_frame):
    blob = str(pipeline_run["g2"].as_dict())
    for sequence in mock_frame[SEQ].head(10):
        assert sequence not in blob


# ---------------------------------------------------------------------------
# G3
# ---------------------------------------------------------------------------


def test_g3_proves_zero_leakage_across_folds(pipeline_run):
    result = pipeline_run["g3"]
    assert _measurement(result, "shared_clusters_across_folds").value == 0
    assert _measurement(result, "shared_sequences_across_folds").value == 0


def test_g3_keeps_fold_class_ratios_balanced(pipeline_run, config):
    result = pipeline_run["g3"]
    tolerance = float(config["gates"]["g3_splits"]["class_ratio_tolerance"])
    assert _measurement(result, "max_fold_positive_rate_deviation").value <= tolerance
    assert _measurement(result, "folds_missing_a_class").value == []


def test_g3_caches_the_folds_for_later_gates(pipeline_run):
    """The caching contract: G4-G6 must reuse the exact assignment G3
    validated, not recompute one."""
    cache = pipeline_run["context"].cache
    assert "folds" in cache and "y" in cache and "supervised_frame" in cache
    assignment = cache["folds"]
    assert len(assignment.fold_of_row) == len(cache["supervised_frame"])


def test_g3_excludes_the_holdout_from_cv(pipeline_run):
    assignment = pipeline_run["context"].cache["folds"]
    scored = {fold for fold, _, _ in assignment.cv_folds()}
    assert assignment.holdout_fold not in scored


def test_g3_reports_the_identity_proxy_with_its_caveat(pipeline_run):
    result = pipeline_run["g3"]
    assert _has(result, "max_identity_proxy")
    assert any("UNDER-reports" in m for m in result.messages)
    assert any("shared VHH framework" in m for m in result.messages)


def test_g3_identity_proxy_is_labelled_a_proxy(pipeline_run):
    assert pipeline_run["g3"].details["identity_proxy"]["is_proxy"] is True


def test_g3_detects_an_organizer_split_and_defers_to_it(mock_frame, schema, config):
    with_split = mock_frame.copy()
    with_split["split"] = "train"
    result = G3SplitGate().run(_context(with_split, schema, config))
    assert _measurement(result, "organizer_split_column").value == "split"
    assert any("takes priority" in m for m in result.messages)


def test_g3_fails_when_a_grouped_split_is_impossible(mock_frame, schema, config):
    """One cluster cannot be split into five folds; the gate must say so
    rather than producing degenerate folds."""
    single_cluster = mock_frame.copy()
    single_cluster[CLUSTER] = "Cluster_000000"
    # Pinned to the released grouping: the condition under test is "the
    # cluster column offers one group". Linkage grouping derives groups from
    # the sequences, so it would not be degenerate here.
    released = copy.deepcopy(config)
    released["cv"]["grouping"] = "released_cluster"
    result = G3SplitGate().run(_context(single_cluster, schema, released))
    assert result.status is GateStatus.FAIL


def test_g3_fails_with_only_one_class(mock_frame, schema, config):
    one_class = mock_frame[mock_frame[LABEL] != "Yes"].copy()
    result = G3SplitGate().run(_context(one_class, schema, config))
    assert result.status is GateStatus.FAIL
    assert any("only one class" in m for m in result.messages)


# ---------------------------------------------------------------------------
# G4
# ---------------------------------------------------------------------------


def test_g4_shuffled_label_control_lands_at_chance(pipeline_run, config):
    """The single most valuable check in the suite. Above-chance performance
    on permuted labels means the plumbing leaks and every metric is void.

    Compared against the gate's own *detection limit*, not the raw configured
    tolerance: the limit is max(configured, 2 x standard error of the mean),
    because on a small test corpus (~30 positives) the SE alone exceeds 0.02
    and a fixed band would fail a clean pipeline.
    """
    result = pipeline_run["g4"]
    measured = _measurement(result, "shuffled_label_mean_auroc").value
    limit = _measurement(result, "shuffled_label_detection_limit").value
    configured = float(config["gates"]["g4_sanity"]["shuffled_label_auroc_tolerance"])
    assert limit >= configured, "the limit must never be tighter than configured"
    assert abs(measured - 0.5) <= limit
    assert _measurement(result, "shuffled_label_mean_auroc").status is GateStatus.PASS
    assert any("not leaking through its plumbing" in m for m in result.messages)


def test_g4_shuffled_control_would_catch_real_leakage(pipeline_run):
    """Guard against the widened bound becoming vacuous.

    Real leakage looks like a large deviation with LOW variance. Simulate that
    and confirm it would exceed the detection limit the gate computed.
    """
    result = pipeline_run["g4"]
    limit = _measurement(result, "shuffled_label_detection_limit").value
    leaky_auroc = 0.70
    assert abs(leaky_auroc - 0.5) > limit, (
        "the detection limit has grown so wide that obvious leakage would pass; "
        "reduce variance by using more permutations or a larger corpus"
    )


def test_g4_shuffles_within_the_fold_structure(pipeline_run):
    """So a non-chance result could not be blamed on the split."""
    note = pipeline_run["g4"].details["shuffled_label_control"]["note"]
    assert "grouped-fold structure" in note


def test_g4_constant_predictor_invariant_is_exact(pipeline_run):
    result = pipeline_run["g4"]
    assert _measurement(result, "constant_predictor_auroc_is_chance").value == pytest.approx(0.5)


def test_g4_majority_oof_auroc_is_near_not_exactly_chance(pipeline_run):
    """Documents the subtlety: each fold fits its own training prevalence, so
    the OOF vector holds several constants and carries a sliver of ranking
    information. Gating on exact 0.5 here would fail a correct pipeline."""
    result = pipeline_run["g4"]
    deviation = _measurement(result, "majority_oof_auroc_near_chance").value
    assert 0.0 < deviation <= 0.02


def test_g4_majority_auprc_equals_the_prevalence(pipeline_run):
    result = pipeline_run["g4"]
    assert _measurement(result, "majority_auprc_equals_prevalence").value <= 0.01


def test_g4_computes_all_three_baselines(pipeline_run):
    baselines = pipeline_run["g4"].details["baselines"]
    assert set(baselines) == {"majority", "length_only", "logistic_aac"}
    for scores in baselines.values():
        assert np.isfinite(scores["auprc"])


def test_g4_names_the_strongest_baseline_for_g5(pipeline_run):
    """G5's margin is measured against this, so it has to be recorded."""
    assert pipeline_run["context"].cache["strongest_baseline"] in {
        "majority",
        "length_only",
        "logistic_aac",
    }
    assert _has(pipeline_run["g4"], "strongest_baseline")


def test_g4_confirms_feature_determinism(pipeline_run):
    result = pipeline_run["g4"]
    assert _measurement(result, "features_deterministic").value is True
    assert len(result.details["feature_matrix_hash"]) == 64


def test_g4_stays_inside_the_runtime_budget(pipeline_run, config):
    result = pipeline_run["g4"]
    budget = float(config["gates"]["g4_sanity"]["mock_runtime_budget_seconds"])
    assert _measurement(result, "g4_runtime_seconds").value < budget


def test_g4_fails_without_g3s_cached_folds(mock_frame, schema, config):
    """--only g4_sanity does not run dependencies, and the gate must say so
    rather than silently inventing its own split."""
    result = G4SanityGate().run(_context(mock_frame, schema, config))
    assert result.status is GateStatus.FAIL
    assert any("needs the folds G3 caches" in m for m in result.messages)


def test_g4_passes_overall_on_clean_mock_data(pipeline_run):
    assert pipeline_run["g4"].status is GateStatus.PASS, [
        m.as_dict()
        for m in pipeline_run["g4"].measurements
        if m.status is not GateStatus.PASS
    ]
