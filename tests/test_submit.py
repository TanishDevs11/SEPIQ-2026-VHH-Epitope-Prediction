"""Tests for the submission schema and its assertion suite.

These tests validate structural properties of the CSV (columns, coverage,
duplicates, probability range) against the PROVISIONAL column schema
defined in src/submit.py and the RESOLVED residue numbering (G2b, 2026-08-16)
in src/her2_numbering.py. They intentionally do not assume anything about
the real challenge file format/columns, which remains unpublished.
"""

import numpy as np
import pandas as pd

from src.her2_numbering import get_residue_ids
from src.submit import build_null_submission, load_targets, validate_submission


def _results_dict(results):
    return {name: ok for name, ok, _ in results}


def test_null_submission_passes_all_checks():
    df = build_null_submission()
    results = validate_submission(df)
    statuses = _results_dict(results)
    assert all(statuses.values()), results


def test_corrupted_missing_residue_fails_coverage():
    df = build_null_submission()
    target = load_targets()[0]
    residue = get_residue_ids()[0]
    corrupted = df[~((df["vhh_id"] == target) & (df["residue_index"] == residue))]

    statuses = _results_dict(validate_submission(corrupted))
    assert statuses["residue_coverage"] is False
    assert statuses["required_columns"] is True


def test_corrupted_out_of_range_residue_fails_coverage():
    df = build_null_submission()
    corrupted = df.copy()
    corrupted.loc[0, "residue_index"] = max(get_residue_ids()) + 1000

    statuses = _results_dict(validate_submission(corrupted))
    assert statuses["residue_coverage"] is False


def test_corrupted_prob_above_one_fails_range_check():
    df = build_null_submission()
    corrupted = df.copy()
    corrupted.loc[0, "epitope_prob"] = 1.5

    statuses = _results_dict(validate_submission(corrupted))
    assert statuses["epitope_prob_range"] is False


def test_corrupted_nan_prob_fails_range_check():
    df = build_null_submission()
    corrupted = df.copy()
    corrupted.loc[0, "epitope_prob"] = np.nan

    statuses = _results_dict(validate_submission(corrupted))
    assert statuses["epitope_prob_range"] is False


def test_corrupted_missing_target_fails_targets_present():
    df = build_null_submission()
    target_to_drop = load_targets()[0]
    corrupted = df[df["vhh_id"] != target_to_drop]

    statuses = _results_dict(validate_submission(corrupted))
    assert statuses["targets_present"] is False


def test_corrupted_duplicate_row_fails_duplicate_check():
    df = build_null_submission()
    corrupted = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    statuses = _results_dict(validate_submission(corrupted))
    assert statuses["no_duplicate_rows"] is False


def test_corrupted_unexpected_target_fails_targets_present():
    df = build_null_submission()
    extra_row = pd.DataFrame(
        [{"vhh_id": "NOT_A_TARGET", "residue_index": get_residue_ids()[0], "epitope_prob": 0.5}]
    )
    corrupted = pd.concat([df, extra_row], ignore_index=True)

    statuses = _results_dict(validate_submission(corrupted))
    assert statuses["targets_present"] is False
