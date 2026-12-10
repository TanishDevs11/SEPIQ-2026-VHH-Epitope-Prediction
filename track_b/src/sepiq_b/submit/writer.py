"""The Track B submission writer: a hard-failing stub, on purpose.

This pipeline produces **per-sequence binder probabilities**. The official
Track B deliverable is **atomic complex structures** (PDB models) scored by
CAPRI with DockQ (``SPEC.md`` sections 1, 2 and 4). No transformation turns
the first into the second, so there is nothing honest for this module to
write. It exists so that the refusal is a code path with a reason, not an
absence someone might later fill with a guess (CLAUDE.md rule 4).

:func:`refusal_reasons` reads ``SPEC.md`` -- the section-9 status block and
the section-10 submission contract -- and lists every reason a file may not be
emitted. :func:`write_submission` raises :class:`SubmissionRefused` with those
reasons. Even with an empty list it still refuses, because no emitter for any
container is implemented: building one is a deliberate future step, taken only
when the contract is resolved *and* the pipeline produces the contract's
artifact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .validator import ContractError, load_contract

#: What this pipeline actually produces. Compared against the contract's
#: ``artifact`` field; a mismatch means no file can satisfy the contract.
PIPELINE_ARTIFACT = "per_sequence_probability"


class SubmissionRefused(RuntimeError):
    """The writer will not emit a file claiming to be a Track B entry."""


def refusal_reasons(spec_path: Path) -> list[str]:
    from ..gates.g0_spec import parse_spec_status

    reasons: list[str] = []
    try:
        status = parse_spec_status(spec_path)
    except (FileNotFoundError, ValueError) as exc:
        return [f"SPEC.md status block unreadable: {exc}"]
    try:
        contract = load_contract(spec_path)
    except ContractError as exc:
        return [str(exc)]

    unresolved = contract.unresolved_fields()
    if unresolved:
        reasons.append(
            "submission contract has UNKNOWN fields (" + ", ".join(unresolved) + "); "
            "the format would have to be guessed"
        )
    if status.get("task_mismatch"):
        reasons.append(
            "SPEC.md task_mismatch is true: the released corpus supports sequence -> binder, "
            "the official deliverable is sequence -> atomic complex"
        )
    if contract.artifact != PIPELINE_ARTIFACT:
        reasons.append(
            f"the contract's artifact is {contract.artifact!r}; this pipeline produces "
            f"{PIPELINE_ARTIFACT!r}, which cannot satisfy it"
        )
    return reasons


def write_submission(predictions: Any, out_dir: Path, spec_path: Path) -> Path:
    """Always raises. See the module docstring."""
    reasons = refusal_reasons(spec_path)
    if not reasons:
        reasons = [
            "no submission emitter is implemented for this contract; build one "
            "deliberately rather than letting this stub guess"
        ]
    raise SubmissionRefused(
        "Refusing to write a Track B submission:\n  - " + "\n  - ".join(reasons)
    )
