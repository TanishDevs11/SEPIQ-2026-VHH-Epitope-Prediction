"""Re-derive `Label` from the IE-scores, and compare with the provided column.

Why this module exists at all, given the dataset ships a `Label` column:

1. **It is the leakage proof.** If `Label` really is a deterministic function
   of `Background IE-score` and `Target IE-score`, then those two columns are
   the target in disguise and must never be features. Re-deriving the label and
   measuring ~100% agreement is what turns that from an assumption into a
   measurement. The G2 gate does exactly this.
2. **It validates the transcription.** The rules below come from the public
   dataset card, which we read but could have mis-transcribed, and the real
   files are gated. A low agreement rate means *our config is wrong*, and the
   fix is `configs/schema.yaml: label_rules`, not a looser gate.
3. **It makes the mock generator honest.** `scripts/make_mock_data.py` derives
   its labels through this same function, so the mock corpus obeys the real
   label logic rather than an approximation of it.

Rule precedence (card order; see SPEC.md section 3):

    1. Target IE >= 1.3                                -> "Not"
    2. Background IE <= -3                             -> "noise"
    3. Background negative and (Background - Target) > 2 -> "Yes"
    4. Background negative, otherwise                  -> "non-sig."
    5. Background positive and Target IE <= -1.3       -> "Yes"
    6. otherwise                                       -> "non-sig."

Order matters: a clone with Target IE 2.0 and Background IE -5.0 is `Not` by
rule 1, never `noise` by rule 2.

A lower IE-score means a *higher* likelihood of binding (the score is the
base-10 log of a chi-square p-value on the change in abundance ratio), which
is why the binder branches test for small/negative values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import SchemaConfig, load_schema

# Sentinel the card says replaces negative infinity in the IE-score columns.
NEG_INF_SENTINEL = -500.0


@dataclass(frozen=True)
class LabelRules:
    """The four thresholds plus the zero-handling choice, from schema.yaml."""

    not_target_ie_min: float
    noise_background_ie_max: float
    yes_background_target_delta_min: float
    yes_target_ie_max: float
    zero_background_is_positive: bool

    @classmethod
    def from_schema(cls, schema: SchemaConfig | None = None) -> "LabelRules":
        schema = schema or load_schema()
        raw = schema.label_rules
        return cls(
            not_target_ie_min=float(raw["not_target_ie_min"]),
            noise_background_ie_max=float(raw["noise_background_ie_max"]),
            yes_background_target_delta_min=float(raw["yes_background_target_delta_min"]),
            yes_target_ie_max=float(raw["yes_target_ie_max"]),
            zero_background_is_positive=bool(raw["zero_background_is_positive"]),
        )


def derive_labels(
    background_ie: "pd.Series | np.ndarray",
    target_ie: "pd.Series | np.ndarray",
    rules: LabelRules | None = None,
    labels: dict[str, str] | None = None,
) -> pd.Series:
    """Vectorised re-derivation of `Label` from the two aggregated IE-scores.

    Parameters
    ----------
    background_ie, target_ie:
        The aggregated `Background IE-score` and `Target IE-score` columns.
    rules:
        Thresholds; defaults to ``configs/schema.yaml``.
    labels:
        Label strings keyed ``binder``/``non_binder``/``noise``/
        ``non_significant``; defaults to ``configs/schema.yaml``.

    Returns
    -------
    pandas.Series of dtype object, aligned to the input index. A row with a
    missing IE-score yields ``pd.NA``: the rules cannot be evaluated without
    both values, and inventing a label would be worse than admitting that.

    Implemented with ``np.select`` rather than ``DataFrame.apply`` because this
    has to run over 1.8M rows; apply would take minutes, this takes
    milliseconds.
    """
    rules = rules or LabelRules.from_schema()
    schema = load_schema()
    names = labels or {
        "binder": schema.label("binder"),
        "non_binder": schema.label("non_binder"),
        "noise": schema.label("noise"),
        "non_significant": schema.label("non_significant"),
    }

    background = pd.to_numeric(pd.Series(background_ie).reset_index(drop=True), errors="coerce")
    target = pd.to_numeric(pd.Series(target_ie).reset_index(drop=True), errors="coerce")

    bg = background.to_numpy(dtype=float)
    tg = target.to_numpy(dtype=float)

    # `negative` is the rule-3/4 branch condition. Where the card says
    # "negative" vs "positive" it does not say which side 0.0 belongs to;
    # schema.yaml makes that explicit rather than leaving it to a `<` typo.
    if rules.zero_background_is_positive:
        background_negative = bg < 0.0
    else:
        background_negative = bg <= 0.0

    # Conditions in card order. np.select takes the FIRST true condition, so
    # this array literally encodes the precedence documented above.
    conditions = [
        tg >= rules.not_target_ie_min,                                    # 1
        bg <= rules.noise_background_ie_max,                              # 2
        background_negative & ((bg - tg) > rules.yes_background_target_delta_min),  # 3
        background_negative,                                              # 4
        (~background_negative) & (tg <= rules.yes_target_ie_max),         # 5
    ]
    choices = [
        names["non_binder"],
        names["noise"],
        names["binder"],
        names["non_significant"],
        names["binder"],
    ]

    derived = np.select(conditions, choices, default=names["non_significant"])
    result = pd.Series(derived, dtype=object)

    # A NaN in either column makes every comparison False, which would
    # silently fall through to the default. Mark those rows unknown instead.
    unresolvable = background.isna() | target.isna()
    result[unresolvable.to_numpy()] = pd.NA

    result.index = pd.Series(background_ie).index
    return result


def derive_binary_label(label: "pd.Series", schema: SchemaConfig | None = None) -> pd.Series:
    """`Binary Label` as the card defines it: 1 for Yes, 0 for Not, else NA.

    The card: "`1` indicates a binder and `0` indicates a non-binder. Other
    labels are treated as pending and are not assigned a value." So `noise` and
    `non-sig.` get ``pd.NA``, not 0 -- treating them as negatives would be a
    modelling choice disguised as a data fact. That choice exists, but it lives
    behind ``training.include_non_sig_as_soft_negatives`` and is off by default.
    """
    schema = schema or load_schema()
    binder = schema.label("binder")
    non_binder = schema.label("non_binder")
    mapped = pd.Series(label).map({binder: 1, non_binder: 0})
    return mapped.astype("Int64")


@dataclass
class AgreementReport:
    """Result of confronting our re-derivation with the shipped column."""

    n_rows: int
    n_comparable: int
    n_agree: int
    agreement_rate: float
    mismatch_counts: dict[str, int]
    binary_label_consistent: bool
    n_binary_label_violations: int
    n_unresolvable: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_comparable": self.n_comparable,
            "n_agree": self.n_agree,
            "agreement_rate": self.agreement_rate,
            "mismatch_counts": self.mismatch_counts,
            "binary_label_consistent": self.binary_label_consistent,
            "n_binary_label_violations": self.n_binary_label_violations,
            "n_unresolvable": self.n_unresolvable,
        }


def check_label_agreement(
    frame: pd.DataFrame,
    schema: SchemaConfig | None = None,
    rules: LabelRules | None = None,
) -> AgreementReport:
    """Re-derive `Label` for ``frame`` and report how well it matches.

    Also checks the card's `Binary Label` invariant: it must be non-null
    exactly where ``Label in {Yes, Not}``. A violation either way (a null where
    one is required, or a value where none should exist) counts.

    Returns aggregate counts only -- no sequences, no row-level detail -- so
    the result is safe to write into a tracked report.
    """
    schema = schema or load_schema()
    rules = rules or LabelRules.from_schema(schema)

    label_col = schema.column("label")
    bg_col = schema.column("background_ie")
    tg_col = schema.column("target_ie")

    derived = derive_labels(frame[bg_col], frame[tg_col], rules=rules)
    provided = frame[label_col].astype(object)

    comparable = derived.notna() & provided.notna()
    agree = comparable & (derived == provided)

    # Which (provided -> derived) transitions account for the disagreement?
    # This is the diagnostic that tells you WHICH threshold is wrong.
    mismatch_counts: dict[str, int] = {}
    mismatched = comparable & ~agree
    if mismatched.any():
        pairs = (
            provided[mismatched].astype(str) + " -> " + derived[mismatched].astype(str)
        )
        mismatch_counts = {str(k): int(v) for k, v in pairs.value_counts().items()}

    n_comparable = int(comparable.sum())
    n_agree = int(agree.sum())
    rate = (n_agree / n_comparable) if n_comparable else 0.0

    # Binary Label invariant.
    n_binary_violations = 0
    binary_col = schema.column("binary_label")
    if binary_col in frame.columns:
        should_have = provided.isin(schema.training_labels)
        has = frame[binary_col].notna()
        n_binary_violations = int((should_have != has).sum())

    return AgreementReport(
        n_rows=int(len(frame)),
        n_comparable=n_comparable,
        n_agree=n_agree,
        agreement_rate=rate,
        mismatch_counts=mismatch_counts,
        binary_label_consistent=n_binary_violations == 0,
        n_binary_label_violations=n_binary_violations,
        n_unresolvable=int(derived.isna().sum()),
    )
