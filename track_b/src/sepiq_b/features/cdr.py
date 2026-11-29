"""CDR1-3 extraction and CDR-derived features.

CDRs are where the biology is. A VHH's framework is largely shared across the
repertoire, so framework residues are near-constant columns that tell a model
almost nothing, while CDR3 in particular carries most of the paratope. Giving
the model CDR-local composition and length separately from whole-sequence
composition is therefore not redundancy -- it is the difference between "this
sequence is 8% arginine" and "this sequence's CDR3 is 30% arginine".

Two backends, tried in order:

1. **ANARCI / abnumber** (preferred). Proper HMM-based IMGT numbering, already
   a pinned dependency of Track A (``../src/anarci_runner.py``). Correct on
   unusual sequences -- long CDR3s, framework insertions, the camelid FR2
   hallmark substitutions -- where a regex is not.
2. **Anchor heuristic** (fallback, always available). Documented below, unit
   tested, and *reported* in the output so a downstream reader knows which
   backend produced a given row rather than assuming IMGT.

The fallback is a fallback, not an equivalent. It is deliberately conservative:
when an anchor is missing it returns ``None`` for that CDR instead of guessing a
span, and the caller sees a NaN feature rather than a plausible-looking wrong
one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np

from .aa_composition import AROMATIC, HYDROPATHY, NEGATIVE, POSITIVE, _clean

# ---------------------------------------------------------------------------
# Anchor heuristic
# ---------------------------------------------------------------------------
#
# The conserved landmarks of a VH/VHH domain, in order:
#
#   FR1 ... C(22) ... CDR1 ... W(36) ... FR2 ... CDR2 ... FR3 ... C(92) ...
#   CDR3 ... WG.G FR4
#
# The two cysteines form the canonical intradomain disulphide and are the most
# reliable landmarks in the domain. The heuristic uses:
#
#   CDR1: between the first framework cysteine and the next tryptophan.
#   CDR2: a fixed offset after that tryptophan (FR2 is length-conserved),
#         ending before the FR3 motif.
#   CDR3: between the second cysteine and the FR4 "WG.G" motif.
#
# CDR3 is the one that matters most and is also the most reliably anchored,
# because both of its landmarks are strongly conserved.

# FR4 begins with a near-invariant W-G-x-G.
FR4_PATTERN = re.compile(r"WG[A-Z]G")
# The FR3 start, following CDR2. 'RF' / 'RL' / 'KF' + TIS-like stretch.
FR3_PATTERN = re.compile(r"[RK][FLV][TA][IVF][STA]")

# Residues between the FR2 tryptophan and the start of CDR2 in IMGT-like
# numbering. FR2 is length-conserved, which is what makes a fixed offset
# tolerable here.
FR2_OFFSET = 14
MAX_CDR2_LENGTH = 12

CDR_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"cdr{i}_{suffix}"
    for i in (1, 2, 3)
    for suffix in (
        "length",
        "mean_hydropathy",
        "fraction_positive",
        "fraction_negative",
        "fraction_aromatic",
        "net_charge",
    )
) + (
    "cdr_total_length",
    "cdr3_fraction_of_sequence",
    "cdr3_has_cysteine",
    "cdr_annotation_succeeded",
)


@dataclass
class CDRAnnotation:
    """One sequence's CDRs plus which backend produced them."""

    cdr1: str | None
    cdr2: str | None
    cdr3: str | None
    method: str
    #: True when every CDR was resolved. A partial annotation is still useful
    #: (CDR3 alone carries most of the signal) but must be distinguishable.
    complete: bool

    @property
    def any_found(self) -> bool:
        return any(c for c in (self.cdr1, self.cdr2, self.cdr3))


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def anarci_available() -> bool:
    """Whether a real numbering backend can be imported.

    Checked once and cached. Import failure is the common case on a fresh
    machine (ANARCI needs HMMER), and it must never be fatal.
    """
    try:  # abnumber is the friendlier wrapper, so prefer it
        import abnumber  # noqa: F401

        return True
    except Exception:
        pass
    try:
        from anarci import run_anarci  # noqa: F401

        return True
    except Exception:
        return False


def preferred_backend_name() -> str:
    """The backend :func:`annotate` will *try* first.

    Deliberately named "preferred", not "the backend": abnumber can import
    cleanly and still reject individual sequences, in which case annotation
    falls through to the heuristic per sequence. Reporting the preferred
    backend as though it were the one used would be a false provenance claim,
    so :func:`cdr_features` derives the *effective* backend from the actual
    per-sequence method counts instead.
    """
    return "abnumber/ANARCI (IMGT)" if anarci_available() else "anchor heuristic"


# ---------------------------------------------------------------------------
# Heuristic annotation
# ---------------------------------------------------------------------------


def annotate_heuristic(sequence: str) -> CDRAnnotation:
    """Anchor-based CDR extraction. Always available, never raises.

    Returns ``None`` for any CDR whose anchors are missing rather than
    guessing. A NaN feature is honest; a plausible wrong span is not.
    """
    cleaned = _clean(str(sequence))
    cdr1 = cdr2 = cdr3 = None

    if len(cleaned) >= 20:
        # -- CDR3: second cysteine -> FR4 "WG.G" ---------------------------
        fr4 = None
        for match in FR4_PATTERN.finditer(cleaned):
            # Take the last FR4-like match: a CDR3 can itself contain WG.G,
            # and FR4 is at the C-terminus.
            fr4 = match
        last_cysteine = cleaned.rfind("C", 0, fr4.start() if fr4 else len(cleaned))
        if fr4 is not None and last_cysteine != -1 and fr4.start() > last_cysteine + 1:
            candidate = cleaned[last_cysteine + 1 : fr4.start()]
            # A VHH CDR3 is ~3-35 aa. Outside that, the anchors found
            # something else and silence beats a wrong answer.
            if 1 <= len(candidate) <= 40:
                cdr3 = candidate

        # -- CDR1: first cysteine -> next tryptophan -----------------------
        first_cysteine = cleaned.find("C")
        if first_cysteine != -1:
            tryptophan = cleaned.find("W", first_cysteine + 1)
            if tryptophan != -1 and tryptophan > first_cysteine + 1:
                candidate = cleaned[first_cysteine + 1 : tryptophan]
                if 3 <= len(candidate) <= 20:
                    cdr1 = candidate

                # -- CDR2: fixed FR2 offset -> FR3 motif -------------------
                cdr2_start = tryptophan + FR2_OFFSET
                fr3 = FR3_PATTERN.search(cleaned, cdr2_start)
                cdr2_end = fr3.start() if fr3 else cdr2_start + MAX_CDR2_LENGTH
                if cdr2_start < cdr2_end <= len(cleaned):
                    candidate = cleaned[cdr2_start:cdr2_end]
                    if 3 <= len(candidate) <= MAX_CDR2_LENGTH + 4:
                        cdr2 = candidate

    return CDRAnnotation(
        cdr1=cdr1,
        cdr2=cdr2,
        cdr3=cdr3,
        method="heuristic",
        complete=all(c is not None for c in (cdr1, cdr2, cdr3)),
    )


def annotate_anarci(sequence: str) -> CDRAnnotation | None:
    """IMGT annotation via abnumber/ANARCI. ``None`` if unavailable or failing.

    Returning ``None`` on failure (rather than raising) lets :func:`annotate`
    fall through to the heuristic per sequence: real repertoires contain
    sequences ANARCI rejects, and one bad clone must not stop a 1.8M-row run.
    """
    try:
        from abnumber import Chain

        chain = Chain(str(sequence), scheme="imgt")
        return CDRAnnotation(
            cdr1=chain.cdr1_seq or None,
            cdr2=chain.cdr2_seq or None,
            cdr3=chain.cdr3_seq or None,
            method="abnumber-imgt",
            complete=bool(chain.cdr1_seq and chain.cdr2_seq and chain.cdr3_seq),
        )
    except Exception:
        return None


def annotate(sequence: str, prefer_anarci: bool = True) -> CDRAnnotation:
    """Annotate one sequence, preferring a real numbering backend."""
    if prefer_anarci and anarci_available():
        annotation = annotate_anarci(sequence)
        if annotation is not None and annotation.any_found:
            return annotation
    return annotate_heuristic(sequence)


def annotate_many(
    sequences: Iterable[str], prefer_anarci: bool = True
) -> list[CDRAnnotation]:
    return [annotate(s, prefer_anarci=prefer_anarci) for s in sequences]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def _region_stats(cdr: str | None) -> tuple[float, ...]:
    """Six scalars for one CDR. All NaN when the CDR was not resolved.

    NaN rather than 0.0 is deliberate: a CDR of length 0 and a CDR that could
    not be found are different facts, and LightGBM handles NaN natively by
    learning a default direction, so the distinction survives into the model.
    """
    if not cdr:
        return (np.nan,) * 6
    length = len(cdr)
    hydropathy = float(np.mean([HYDROPATHY[c] for c in cdr]))
    n_positive = sum(1 for c in cdr if c in POSITIVE)
    n_negative = sum(1 for c in cdr if c in NEGATIVE)
    return (
        float(length),
        hydropathy,
        n_positive / length,
        n_negative / length,
        sum(1 for c in cdr if c in AROMATIC) / length,
        float(n_positive - n_negative),
    )


def cdr_features(
    sequences: Iterable[str], prefer_anarci: bool = True
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    """CDR-derived feature matrix.

    Returns ``(matrix, names, provenance)``. ``provenance`` records which
    backend was used and how often annotation succeeded, so the gate report can
    state it rather than leaving a reader to assume IMGT numbering was involved.
    """
    sequences = list(sequences)
    matrix = np.full((len(sequences), len(CDR_FEATURE_NAMES)), np.nan, dtype=np.float32)

    method_counts: dict[str, int] = {}
    n_complete = 0
    n_cdr3 = 0

    for row, raw in enumerate(sequences):
        annotation = annotate(str(raw), prefer_anarci=prefer_anarci)
        method_counts[annotation.method] = method_counts.get(annotation.method, 0) + 1
        n_complete += int(annotation.complete)
        n_cdr3 += int(bool(annotation.cdr3))

        values: list[float] = []
        for cdr in (annotation.cdr1, annotation.cdr2, annotation.cdr3):
            values.extend(_region_stats(cdr))

        total_length = sum(len(c) for c in (annotation.cdr1, annotation.cdr2, annotation.cdr3) if c)
        sequence_length = len(_clean(str(raw)))
        values.append(float(total_length) if total_length else np.nan)
        values.append(
            len(annotation.cdr3) / sequence_length
            if annotation.cdr3 and sequence_length
            else np.nan
        )
        # An extra cysteine in CDR3 implies a non-canonical disulphide, a real
        # structural feature of many camelid VHHs.
        values.append(float("C" in annotation.cdr3) if annotation.cdr3 else np.nan)
        values.append(float(annotation.complete))

        matrix[row] = values

    n = max(len(sequences), 1)
    # The effective backend is whatever actually annotated the rows, which is
    # not necessarily the preferred one: abnumber can import fine and still
    # reject sequences, falling through to the heuristic. Reporting the
    # preferred backend here would be a false provenance claim.
    effective = (
        max(method_counts, key=lambda k: method_counts[k]) if method_counts else "none"
    )
    provenance = {
        "preferred_backend": preferred_backend_name(),
        "effective_backend": effective,
        "anarci_available": float(anarci_available()),
        "n_sequences": float(len(sequences)),
        "fraction_complete_annotation": n_complete / n,
        "fraction_cdr3_found": n_cdr3 / n,
        "method_counts": {k: float(v) for k, v in method_counts.items()},
    }
    if anarci_available() and effective == "heuristic":
        provenance["note"] = (
            "a numbering backend was importable but rejected these sequences, "
            "so the anchor heuristic produced every annotation; CDR spans are "
            "NOT IMGT-numbered"
        )
    return matrix, list(CDR_FEATURE_NAMES), provenance
