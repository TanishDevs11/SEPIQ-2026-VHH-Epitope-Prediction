"""Tests for the gate framework itself.

The framework's two jobs are to roll a gate's measurements up into one honest
status, and to stop a later stage inheriting authority from gates that were run
on different data. Both are tested here, because a bug in either would make
every individual gate's correctness irrelevant.
"""

from __future__ import annotations

import json

import pytest

from sepiq_b.gates.base import (
    Gate,
    GateContext,
    GateResult,
    GateStatus,
    Measurement,
    StaleGateError,
    load_gate_results,
    render_markdown,
    require_fresh_gates,
    write_gate_reports,
)


# ---------------------------------------------------------------------------
# Status roll-up
# ---------------------------------------------------------------------------


class _StubGate(Gate):
    gate_id = "g_stub"
    name = "Stub"
    needs_data = False

    def __init__(self, measurements):
        self._measurements = measurements

    def check(self, context):
        return GateResult(
            gate_id=self.gate_id,
            name=self.name,
            status=GateStatus.PASS,
            measurements=self._measurements,
        )


@pytest.fixture
def context(schema, config):
    return GateContext(source="mock", schema=schema, config=config)


def test_all_passing_measurements_give_pass(context):
    gate = _StubGate([Measurement("a", 1, 2, "<=", GateStatus.PASS)])
    assert gate.run(context).status is GateStatus.PASS


def test_one_warning_measurement_downgrades_the_gate(context):
    gate = _StubGate(
        [
            Measurement("a", 1, 2, "<=", GateStatus.PASS),
            Measurement("b", 9, 2, "<=", GateStatus.WARN),
        ]
    )
    assert gate.run(context).status is GateStatus.WARN


def test_one_failing_measurement_fails_the_gate(context):
    """A FAIL must win over a WARN; the gate's status is its worst finding."""
    gate = _StubGate(
        [
            Measurement("a", 9, 2, "<=", GateStatus.WARN),
            Measurement("b", 9, 2, "<=", GateStatus.FAIL),
        ]
    )
    assert gate.run(context).status is GateStatus.FAIL


def test_a_gate_set_terminal_status_is_not_upgraded(context):
    """A gate that declares BLOCKED must stay BLOCKED even with clean
    measurements -- otherwise 'cannot run yet' would read as 'all good'."""

    class _Blocked(_StubGate):
        def check(self, ctx):
            result = super().check(ctx)
            result.status = GateStatus.BLOCKED
            return result

    gate = _Blocked([Measurement("a", 1, 2, "<=", GateStatus.PASS)])
    assert gate.run(context).status is GateStatus.BLOCKED


def test_run_records_timing_and_provenance(context):
    gate = _StubGate([])
    result = gate.run(context)
    assert result.duration_seconds >= 0.0
    assert result.data_source == "mock"


def test_measure_helpers_compare_in_the_right_direction():
    assert Gate.measure_max("x", 1.0, 2.0).status is GateStatus.PASS
    assert Gate.measure_max("x", 3.0, 2.0).status is GateStatus.FAIL
    assert Gate.measure_min("x", 3.0, 2.0).status is GateStatus.PASS
    assert Gate.measure_min("x", 1.0, 2.0).status is GateStatus.FAIL
    # A None threshold means "report, do not judge".
    assert Gate.measure_max("x", 1e9, None).status is GateStatus.PASS


def test_warn_counts_as_pass_but_fail_does_not():
    assert GateStatus.WARN.counts_as_pass
    assert GateStatus.PASS.counts_as_pass
    assert not GateStatus.FAIL.counts_as_pass
    assert not GateStatus.BLOCKED.counts_as_pass
    assert GateStatus.FAIL.is_blocking
    assert not GateStatus.WARN.is_blocking


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _result(gate_id="g_x", status=GateStatus.PASS, data_hash="abc123", tag="MOCK"):
    return GateResult(
        gate_id=gate_id,
        name="Example",
        status=status,
        measurements=[Measurement("metric", 0.5, 0.4, ">=", status)],
        data_hash=data_hash,
        data_tag=tag,
        data_source="mock",
    )


def test_reports_are_written_and_reloadable(tmp_path):
    json_path = tmp_path / "gates.json"
    md_path = tmp_path / "gates.md"
    write_gate_reports([_result()], json_path, md_path)
    assert json_path.exists() and md_path.exists()
    reloaded = load_gate_results(json_path)
    assert reloaded["g_x"]["status"] == "PASS"


def test_json_report_survives_numpy_values(tmp_path):
    """Gates measure numpy scalars constantly; json.dump cannot serialise them,
    and a crash mid-write would leave a truncated report."""
    import numpy as np

    result = _result()
    result.measurements.append(Measurement("np_float", np.float64(0.25), np.int64(1)))
    result.details["array"] = np.arange(3)
    json_path = tmp_path / "gates.json"
    write_gate_reports([result], json_path, tmp_path / "gates.md")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["gates"][0]["details"]["array"] == [0, 1, 2]


def test_mock_reports_carry_a_prominent_mock_warning(tmp_path):
    """CLAUDE.md rule 5: a MOCK number must be labelled MOCK everywhere."""
    markdown = render_markdown([_result(tag="MOCK")])
    assert "SYNTHETIC" in markdown
    assert "MOCK" in markdown


def test_real_reports_do_not_claim_to_be_mock():
    markdown = render_markdown([_result(tag="REAL")])
    assert "SYNTHETIC" not in markdown


def test_markdown_shows_the_threshold_beside_the_value():
    """A reader must be able to see WHY a gate passed, not just that it did."""
    markdown = render_markdown([_result()])
    assert "0.5" in markdown and "0.4" in markdown


def test_load_gate_results_tolerates_a_missing_file(tmp_path):
    assert load_gate_results(tmp_path / "nope.json") == {}


# ---------------------------------------------------------------------------
# Freshness -- the mechanism that stops MOCK authorising a real run
# ---------------------------------------------------------------------------


def test_fresh_pass_on_matching_data_is_accepted(tmp_path):
    json_path = tmp_path / "gates.json"
    write_gate_reports([_result(data_hash="hash-A")], json_path, tmp_path / "g.md")
    require_fresh_gates(["g_x"], "hash-A", json_path)  # must not raise


def test_pass_recorded_against_other_data_is_rejected(tmp_path):
    """The important case: gates passed on MOCK must not authorise a real run."""
    json_path = tmp_path / "gates.json"
    write_gate_reports([_result(data_hash="mock-hash")], json_path, tmp_path / "g.md")
    with pytest.raises(StaleGateError, match="current data is"):
        require_fresh_gates(["g_x"], "real-hash", json_path)


def test_never_run_gate_is_rejected(tmp_path):
    json_path = tmp_path / "gates.json"
    write_gate_reports([_result()], json_path, tmp_path / "g.md")
    with pytest.raises(StaleGateError, match="never run"):
        require_fresh_gates(["g_absent"], "abc123", json_path)


def test_failed_gate_is_rejected(tmp_path):
    json_path = tmp_path / "gates.json"
    write_gate_reports(
        [_result(status=GateStatus.FAIL, data_hash="h")], json_path, tmp_path / "g.md"
    )
    with pytest.raises(StaleGateError, match="status FAIL"):
        require_fresh_gates(["g_x"], "h", json_path)


def test_warned_gate_is_accepted(tmp_path):
    """WARN is an advisory, not a defect, so it must not block dependents --
    otherwise every informational finding would halt the pipeline."""
    json_path = tmp_path / "gates.json"
    write_gate_reports(
        [_result(status=GateStatus.WARN, data_hash="h")], json_path, tmp_path / "g.md"
    )
    require_fresh_gates(["g_x"], "h", json_path)


def test_error_message_names_every_problem(tmp_path):
    json_path = tmp_path / "gates.json"
    write_gate_reports(
        [_result(gate_id="g_a", status=GateStatus.FAIL, data_hash="h")],
        json_path,
        tmp_path / "g.md",
    )
    with pytest.raises(StaleGateError) as excinfo:
        require_fresh_gates(["g_a", "g_b"], "h", json_path)
    message = str(excinfo.value)
    assert "g_a" in message and "g_b" in message
    assert "run_gates.py" in message
