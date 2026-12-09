"""Tests for the label re-derivation rules.

These are the highest-value unit tests in the repository. The label rules are
transcribed from a web page into a config file, and the real data is gated, so
a transcription error would go unnoticed until it silently corrupted every
downstream result. Each rule gets a hand-written case at and around its
threshold, so a changed number in ``configs/schema.yaml`` breaks a test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepiq_b.labels import (
    NEG_INF_SENTINEL,
    LabelRules,
    check_label_agreement,
    derive_binary_label,
    derive_labels,
)


@pytest.fixture(scope="module")
def rules():
    return LabelRules.from_schema()


def _one(background: float, target: float, rules: LabelRules) -> str:
    out = derive_labels(pd.Series([background]), pd.Series([target]), rules=rules)
    return out.iloc[0]


# ---------------------------------------------------------------------------
# One case per rule, at the threshold
# ---------------------------------------------------------------------------


def test_rule1_high_target_ie_is_not_a_binder(rules):
    """Target IE >= 1.3 -> Not. A high IE-score means NO enrichment."""
    assert _one(0.0, rules.not_target_ie_min, rules) == "Not"
    assert _one(0.0, rules.not_target_ie_min + 5.0, rules) == "Not"


def test_rule1_outranks_rule2(rules):
    """Precedence matters: rule 1 fires even when the noise floor is breached.

    A clone with Target IE 2.0 and Background IE -5.0 satisfies BOTH rule 1
    (Not) and rule 2 (noise). The card lists rule 1 first, so the answer is
    Not. Getting this backwards would silently reclassify a chunk of the
    corpus, so it is tested explicitly.
    """
    assert _one(-5.0, 2.0, rules) == "Not"


def test_rule2_very_negative_background_is_noise(rules):
    """Background IE <= -3 -> noise (enriched in the negative controls)."""
    assert _one(rules.noise_background_ie_max, 0.0, rules) == "noise"
    assert _one(-10.0, 0.0, rules) == "noise"


def test_rule2_accepts_the_minus_500_sentinel(rules):
    """-500 substitutes for negative infinity per the card, and must be noise."""
    assert _one(NEG_INF_SENTINEL, 0.0, rules) == "noise"


def test_rule3_negative_background_with_large_gap_is_a_binder(rules):
    """Background negative and (Background - Target) > 2 -> Yes."""
    background = -1.0
    target = background - rules.yes_background_target_delta_min - 0.5
    assert _one(background, target, rules) == "Yes"


def test_rule3_is_strictly_greater_than(rules):
    """A gap of exactly 2 is NOT a binder; the card says '> 2'."""
    background = -1.0
    exactly_at_threshold = background - rules.yes_background_target_delta_min
    assert _one(background, exactly_at_threshold, rules) == "non-sig."


def test_rule4_negative_background_with_small_gap_is_non_significant(rules):
    assert _one(-1.0, -1.5, rules) == "non-sig."


def test_rule5_positive_background_with_low_target_is_a_binder(rules):
    """Background positive and Target IE <= -1.3 -> Yes."""
    assert _one(1.0, rules.yes_target_ie_max, rules) == "Yes"
    assert _one(1.0, rules.yes_target_ie_max - 3.0, rules) == "Yes"


def test_rule6_default_is_non_significant(rules):
    assert _one(1.0, 0.0, rules) == "non-sig."
    assert _one(0.5, -1.0, rules) == "non-sig."


def test_zero_background_follows_the_configured_branch(rules):
    """Background exactly 0.0 is ambiguous in the card; schema.yaml decides.

    With ``zero_background_is_positive: true`` a background of 0.0 takes the
    rule-5/6 branch. This test pins the configured behaviour so flipping the
    flag is a deliberate, visible change rather than an accident.
    """
    expected = "Yes" if rules.zero_background_is_positive else "non-sig."
    assert _one(0.0, rules.yes_target_ie_max - 1.0, rules) == expected


# ---------------------------------------------------------------------------
# Missing data
# ---------------------------------------------------------------------------


def test_missing_ie_scores_yield_na_not_a_guess(rules):
    """A NaN makes every comparison False; falling through to the default
    would invent a label. The function must return NA instead."""
    out = derive_labels(
        pd.Series([np.nan, 1.0, np.nan]), pd.Series([0.0, np.nan, np.nan]), rules=rules
    )
    assert out.isna().all()


def test_index_is_preserved(rules):
    background = pd.Series([0.0, -1.0], index=[17, 42])
    target = pd.Series([0.0, -5.0], index=[17, 42])
    out = derive_labels(background, target, rules=rules)
    assert list(out.index) == [17, 42]


# ---------------------------------------------------------------------------
# Binary Label
# ---------------------------------------------------------------------------


def test_binary_label_only_assigned_for_yes_and_not():
    """The card: other labels are "treated as pending and are not assigned a
    value". noise/non-sig. must be NA, not 0."""
    labels = pd.Series(["Yes", "Not", "noise", "non-sig."])
    binary = derive_binary_label(labels)
    assert binary.tolist()[:2] == [1, 0]
    assert binary.isna().tolist() == [False, False, True, True]


# ---------------------------------------------------------------------------
# Agreement, on the mock corpus
# ---------------------------------------------------------------------------


def test_mock_corpus_labels_are_self_consistent(mock_frame):
    """The mock derives its labels through this same function, so agreement
    must be exactly 1.0. Anything less means the generator's IE-score sampling
    drifted away from the rules."""
    report = check_label_agreement(mock_frame)
    assert report.agreement_rate == 1.0
    assert report.mismatch_counts == {}
    assert report.n_unresolvable == 0


def test_binary_label_invariant_holds_on_mock(mock_frame):
    report = check_label_agreement(mock_frame)
    assert report.binary_label_consistent
    assert report.n_binary_label_violations == 0


def test_agreement_report_detects_a_corrupted_label(mock_frame, schema):
    """A deliberately corrupted Label column must drive the rate below 1.0
    and be attributed to the right transition."""
    corrupted = mock_frame.copy()
    label_column = schema.column("label")
    corrupted.loc[corrupted.index[:50], label_column] = "noise"
    report = check_label_agreement(corrupted)
    assert report.agreement_rate < 1.0
    assert any(key.startswith("noise -> ") for key in report.mismatch_counts)


def test_agreement_report_contains_no_sequences(mock_frame):
    """The report is written into a tracked file, so it must carry aggregate
    counts only -- never a sequence (licence rule)."""
    report = check_label_agreement(mock_frame)
    blob = str(report.as_dict())
    assert "QVQLQESGGG" not in blob
