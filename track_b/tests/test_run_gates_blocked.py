"""The runner's terminal states: FAIL halts, BLOCKED does not.

Stub gates stand in for the real sequence so this exercises only the runner's
control flow. The point of BLOCKED: G7 cannot pass while the submission
contract has UNKNOWN fields, and if that halted the run, G8 and G9 would
silently stop producing their hygiene and reproducibility evidence.
"""

from __future__ import annotations

import json

import pytest

import run_gates
from sepiq_b.gates.base import Gate, GateResult, GateStatus


def _stub(gate_id: str, status: GateStatus) -> type[Gate]:
    class _Stub(Gate):
        needs_data = False

        def check(self, context):
            return GateResult(gate_id=gate_id, name=gate_id, status=status)

    _Stub.gate_id = gate_id
    _Stub.name = gate_id
    return _Stub


def _run(monkeypatch, tmp_path, statuses):
    sequence = tuple(_stub(f"g{i}", s) for i, s in enumerate(statuses))
    monkeypatch.setattr(run_gates, "GATE_SEQUENCE", sequence)
    out = tmp_path / "gates.json"
    code = run_gates.main(["--json-out", str(out), "--md-out", str(tmp_path / "gates.md")])
    ran = [g["gate_id"] for g in json.loads(out.read_text(encoding="utf-8"))["gates"]]
    return code, ran


def test_blocked_does_not_halt_later_gates(monkeypatch, tmp_path):
    code, ran = _run(monkeypatch, tmp_path, [GateStatus.PASS, GateStatus.BLOCKED, GateStatus.PASS, GateStatus.WARN])
    assert ran == ["g0", "g1", "g2", "g3"]
    assert code == 2  # BLOCKED, nothing failed: reported, not a pass


def test_fail_still_halts(monkeypatch, tmp_path):
    code, ran = _run(monkeypatch, tmp_path, [GateStatus.PASS, GateStatus.FAIL, GateStatus.PASS])
    assert ran == ["g0", "g1"]
    assert code == 1


def test_fail_after_blocked_still_halts_and_wins_the_exit_code(monkeypatch, tmp_path):
    code, ran = _run(monkeypatch, tmp_path, [GateStatus.BLOCKED, GateStatus.FAIL, GateStatus.PASS])
    assert ran == ["g0", "g1"]
    assert code == 1


@pytest.mark.parametrize("status", [GateStatus.BLOCKED, GateStatus.FAIL])
def test_blocked_and_fail_never_count_as_pass(status):
    assert not status.counts_as_pass


def test_registry_has_all_ten_gates_in_order():
    from sepiq_b.gates import GATE_SEQUENCE

    assert [cls.gate_id for cls in GATE_SEQUENCE] == [
        "g0_spec",
        "g1_schema",
        "g2_labels",
        "g3_splits",
        "g4_sanity",
        "g5_performance",
        "g6_calibration",
        "g7_submission",
        "g8_hygiene",
        "g9_reproducibility",
    ]
