"""The ESM-2 experiment script's checkpoint and its split-out control.

The script checkpoints each variant and each control permutation so a stopped
run resumes. Two things have to hold for that to be safe: a resumed number
must come from the same setup (the fingerprint), and the per-permutation
control must be *exactly* the registered G4 control, not an approximation of
it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import run_esm2_experiment as exp
from sepiq_b.cv import shuffled_label_control
from sepiq_b.features.matrix import build_feature_matrix
from sepiq_b.splits import label_to_binary, make_grouped_folds


def _fingerprint(**overrides):
    base = dict(
        data_tag="MOCK",
        seed=1,
        n_rows=10,
        n_scored=8,
        embedding_sha256="abc",
        revision="rev",
        baseline_auprc=0.5,
        bootstrap=100,
    )
    base.update(overrides)
    return exp.run_fingerprint(**base)


def test_fingerprint_carries_the_registered_protocol_constants():
    fp = _fingerprint()
    assert fp["min_delta_auprc"] == 0.033
    assert fp["paired_ci_level"] == pytest.approx(0.9875)
    assert fp["control_repeats"] == 5
    assert fp["variants"] == ["E1", "E2", "E3", "E4"]


def test_run_order_covers_exactly_the_registered_variants():
    assert sorted(exp.RUN_ORDER) == sorted(v["id"] for v in exp.VARIANTS)
    # E4 consumes E1's scores, so E1 must run first.
    assert exp.RUN_ORDER.index("E1") < exp.RUN_ORDER.index("E4")


def test_missing_checkpoint_starts_empty(tmp_path):
    state = exp.load_checkpoint(tmp_path / "p.json", _fingerprint())
    assert state["variants"] == {} and state["controls"] == {}
    assert state["controls_partial"] == {}


def test_checkpoint_round_trips(tmp_path):
    path = tmp_path / "p.json"
    fp = _fingerprint()
    state = exp.load_checkpoint(path, fp)
    state["variants"]["E1"] = {"overall": {"auprc": 0.6}}
    state["controls_partial"]["E1"] = {"auroc": [0.5, 0.49], "seconds": [1, 1], "peak_rss_mb": [9, 9]}
    exp.save_checkpoint(path, state)
    assert not path.with_suffix(".json.tmp").exists()
    again = exp.load_checkpoint(path, fp)
    assert again["variants"]["E1"]["overall"]["auprc"] == 0.6
    assert again["controls_partial"]["E1"]["auroc"] == [0.5, 0.49]


@pytest.mark.parametrize(
    "change", [{"seed": 2}, {"embedding_sha256": "other"}, {"bootstrap": 999}, {"baseline_auprc": 0.51}]
)
def test_a_checkpoint_from_another_setup_is_refused(tmp_path, change):
    path = tmp_path / "p.json"
    exp.save_checkpoint(path, exp.load_checkpoint(path, _fingerprint()))
    with pytest.raises(exp.CheckpointMismatch, match=next(iter(change))):
        exp.load_checkpoint(path, _fingerprint(**change))
    # --fresh discards it instead
    assert exp.load_checkpoint(path, _fingerprint(**change), fresh=True)["variants"] == {}


def test_summarise_control_applies_the_two_sided_rule():
    ok = exp.summarise_control([0.50, 0.51, 0.49, 0.50, 0.50], 0.02, "m", "n")
    assert ok["passed"] and ok["repeats"] == 5
    high = exp.summarise_control([0.60] * 5, 0.02, "m", "n")
    low = exp.summarise_control([0.40] * 5, 0.02, "m", "n")
    assert not high["passed"] and not low["passed"]


def test_per_permutation_control_is_bit_identical_to_the_g4_control(mock_frame, schema, config):
    subset, y, _ = label_to_binary(mock_frame, schema=schema)
    assignment = make_grouped_folds(subset, y, schema=schema, config=config)
    matrix = build_feature_matrix(subset, schema=schema, config=config)
    seed = 7
    reference = shuffled_label_control(
        matrix, y, assignment, repeats=3, seed=seed, config=config,
        model_name="logistic_aac", blocks=["aac"],
    )
    split_out = [
        exp.control_permutation(
            matrix, y, assignment, "logistic_aac", ["aac"], seed, config, repeat
        )
        for repeat in range(3)
    ]
    assert split_out == reference["per_repeat_auroc"]
    summary = exp.summarise_control(split_out, 0.02, "logistic_aac", "")
    assert summary["mean_auroc"] == reference["mean_auroc"]
    assert summary["std_auroc"] == reference["std_auroc"]


def test_checkpoint_holds_no_row_level_vectors(tmp_path):
    """Aggregate only: nothing in it may be as long as a per-row vector."""
    path = tmp_path / "p.json"
    state = exp.load_checkpoint(path, _fingerprint())
    state["variants"]["E1"] = {
        "overall": {"auprc": 0.6},
        "per_fold_delta_auprc": [0.1, 0.2, 0.0, -0.1],
    }
    exp.save_checkpoint(path, state)

    def longest(node):
        if isinstance(node, list):
            return max([len(node)] + [longest(v) for v in node])
        if isinstance(node, dict):
            return max([0] + [longest(v) for v in node.values()])
        return 0

    assert longest(json.loads(path.read_text(encoding="utf-8"))) <= 10
