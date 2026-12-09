"""Tests for G0, the spec and access gate.

G0 is the gate that enforces "do not invent the task spec". The tests that
matter most are the ones proving it FAILS on an unresolved spec -- because a
G0 that passes on UNKNOWNs would let the pipeline build a submission writer on
a guess, which is the exact failure mode the gate exists to prevent.

Every test writes its own SPEC.md into a tmp directory. The real SPEC.md is
checked separately, once, at the bottom.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sepiq_b import TRACK_B_ROOT
from sepiq_b.gates.base import GateContext, GateStatus
from sepiq_b.gates.g0_spec import G0SpecGate, parse_spec_status

SPEC_TEMPLATE = """# Spec

## 9. Machine-readable status block

```yaml
{body}
```
"""

RESOLVED_BODY = """task_definition: FOUND
evaluation_metric: FOUND
submission_format: FOUND_PARTIAL
track_b_deadline: FOUND
task_mismatch: false
"""


def _spec(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "SPEC.md"
    path.write_text(SPEC_TEMPLATE.format(body=body), encoding="utf-8")
    return path


def _run(tmp_path: Path, body: str, schema, config, source: str = "mock"):
    context = GateContext(
        source=source, schema=schema, config=config, spec_path=_spec(tmp_path, body)
    )
    return G0SpecGate().run(context)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_parses_the_status_block(tmp_path):
    parsed = parse_spec_status(_spec(tmp_path, RESOLVED_BODY))
    assert parsed["task_definition"] == "FOUND"
    assert parsed["task_mismatch"] is False


def test_missing_spec_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_spec_status(tmp_path / "absent.md")


def test_spec_without_a_status_block_raises(tmp_path):
    """An unparseable spec must not be mistaken for a resolved one."""
    path = tmp_path / "SPEC.md"
    path.write_text("# Spec\n\nno yaml fence here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no parseable"):
        parse_spec_status(path)


def test_gate_fails_rather_than_crashing_on_a_broken_spec(tmp_path, schema, config):
    path = tmp_path / "SPEC.md"
    path.write_text("# Spec\n", encoding="utf-8")
    context = GateContext(source="mock", schema=schema, config=config, spec_path=path)
    result = G0SpecGate().run(context)
    assert result.status is GateStatus.FAIL
    assert any("no parseable" in m for m in result.messages)


# ---------------------------------------------------------------------------
# The core rule: UNKNOWN in a required field must FAIL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["task_definition", "evaluation_metric", "submission_format"]
)
def test_unknown_required_field_fails_the_gate(tmp_path, schema, config, field):
    body = RESOLVED_BODY.replace(f"{field}: FOUND_PARTIAL", f"{field}: UNKNOWN").replace(
        f"{field}: FOUND", f"{field}: UNKNOWN"
    )
    result = _run(tmp_path, body, schema, config)
    assert result.status is GateStatus.FAIL
    assert any("unresolved" in m.lower() for m in result.messages)
    assert any("do not build the submission writer on a guess" in m.lower() for m in result.messages)


def test_found_partial_counts_as_resolved(tmp_path, schema, config):
    """FOUND_PARTIAL means we have the container but not every detail; that is
    enough to proceed, and is the real state of Track B's submission format."""
    result = _run(tmp_path, RESOLVED_BODY, schema, config)
    assert result.status is not GateStatus.FAIL


def test_a_missing_required_field_is_treated_as_unknown(tmp_path, schema, config):
    """Silence is not resolution: omitting a field must not pass the gate."""
    result = _run(tmp_path, "task_definition: FOUND\n", schema, config)
    assert result.status is GateStatus.FAIL


def test_unknown_vocabulary_fails(tmp_path, schema, config):
    """A typo like `FOUND_MAYBE` must be rejected, not silently treated as
    resolved or unresolved."""
    body = RESOLVED_BODY.replace("task_definition: FOUND", "task_definition: PROBABLY")
    result = _run(tmp_path, body, schema, config)
    assert result.status is GateStatus.FAIL
    assert any("vocabulary" in m for m in result.messages)


# ---------------------------------------------------------------------------
# Task mismatch and deadlines
# ---------------------------------------------------------------------------


def test_task_mismatch_warns_loudly(tmp_path, schema, config):
    body = RESOLVED_BODY.replace("task_mismatch: false", "task_mismatch: true")
    result = _run(tmp_path, body, schema, config)
    assert result.status is GateStatus.WARN
    assert any("TASK MISMATCH" in m for m in result.messages)


def test_no_mismatch_message_when_the_flag_is_false(tmp_path, schema, config):
    result = _run(tmp_path, RESOLVED_BODY, schema, config)
    assert not any("TASK MISMATCH" in m for m in result.messages)


def test_closed_deadline_warns_but_does_not_fail(tmp_path, schema, config):
    """A closed window is a fact to report, not a defect in the pipeline."""
    body = RESOLVED_BODY.replace("track_b_deadline: FOUND", "track_b_deadline: CLOSED")
    result = _run(tmp_path, body, schema, config)
    assert result.status is GateStatus.WARN
    assert any("CLOSED" in m for m in result.messages)


def test_unconfirmed_registration_is_reported_not_assumed(tmp_path, schema, config):
    body = RESOLVED_BODY + "capri_registration: NOT_CONFIRMED\n"
    result = _run(tmp_path, body, schema, config)
    assert any("NOT CONFIRMED" in m for m in result.messages)


# ---------------------------------------------------------------------------
# Access
# ---------------------------------------------------------------------------


def test_gate_needs_no_data(tmp_path, schema, config):
    """G0 must run before any data is loaded -- it is what tells you whether
    loading real data is possible at all."""
    assert G0SpecGate.needs_data is False
    result = _run(tmp_path, RESOLVED_BODY, schema, config)
    assert result.status is not GateStatus.FAIL


def test_token_presence_is_reported_without_the_value(tmp_path, schema, config):
    result = _run(tmp_path, RESOLVED_BODY, schema, config)
    names = {m.name for m in result.measurements}
    assert "hf_token_present" in names
    token_measurement = next(m for m in result.measurements if m.name == "hf_token_present")
    assert isinstance(token_measurement.value, bool), "the token value must never be recorded"


def test_access_probe_reports_listable_and_downloadable_separately():
    """Listing is allowed on a gated repo before approval, so a successful
    listing must not be read as download rights."""
    outcome = G0SpecGate._probe_access("sepiq-2026/SEPIQ-2026-training-data-Track-B", False)
    assert set(outcome) >= {"listable", "downloadable", "n_files", "note"}
    # Without a token, download must never be reported as available.
    assert outcome["downloadable"] is False


def test_hf_source_without_approval_is_blocked_not_failed(tmp_path, schema, config, monkeypatch):
    """'Awaiting review' is a status, not a defect. BLOCKED keeps it
    distinguishable from a real failure."""
    monkeypatch.setattr(
        G0SpecGate,
        "_probe_access",
        staticmethod(
            lambda *_: {
                "dataset_id": "x",
                "listable": True,
                "downloadable": False,
                "n_files": 5,
                "files": [],
                "note": "gated",
            }
        ),
    )
    result = _run(tmp_path, RESOLVED_BODY, schema, config, source="hf")
    assert result.status is GateStatus.BLOCKED
    assert any("not approved yet" in m for m in result.messages)


def test_mock_source_is_never_blocked_by_access(tmp_path, schema, config, monkeypatch):
    monkeypatch.setattr(
        G0SpecGate,
        "_probe_access",
        staticmethod(
            lambda *_: {
                "dataset_id": "x",
                "listable": False,
                "downloadable": False,
                "n_files": 0,
                "files": [],
                "note": "offline",
            }
        ),
    )
    result = _run(tmp_path, RESOLVED_BODY, schema, config, source="mock")
    assert result.status is not GateStatus.BLOCKED


# ---------------------------------------------------------------------------
# The repository's own SPEC.md
# ---------------------------------------------------------------------------


def test_real_spec_parses_and_records_the_known_findings():
    """Pins what G0 research actually established, so a later edit that
    quietly downgrades a sourced fact to UNKNOWN breaks a test."""
    status = parse_spec_status(TRACK_B_ROOT / "SPEC.md")
    assert status["task_definition"] == "FOUND"
    assert status["evaluation_metric"] == "FOUND"
    assert status["submission_format"] == "FOUND_PARTIAL"
    assert status["task_mismatch"] is True
    assert status["track_b_deadline"] == "CLOSED"
    assert status["capri_registration"] == "NOT_CONFIRMED"


def test_real_spec_marks_unresolved_items_honestly():
    status = parse_spec_status(TRACK_B_ROOT / "SPEC.md")
    assert status["submission_file_naming"] == "UNKNOWN"
    assert status["citation_wording"] == "UNKNOWN"
    # Resolved on 2026-12-09 from the Space's Community tab: the organiser
    # postponement was Track A's and was already applied (15 Sep -> 31 Oct
    # 2026 23:59 UTC). It is FOUND, not UNRESOLVED -- and the two fields above
    # are still genuinely UNKNOWN, which is what this test is really guarding.
    assert status["deadline_extension"] == "FOUND"
    assert status["track_b_published_deadline"] == "UNKNOWN"
