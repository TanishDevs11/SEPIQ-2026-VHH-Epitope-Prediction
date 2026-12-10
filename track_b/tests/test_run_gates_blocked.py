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


def _run(monkeypatch, tmp_path, statuses, ids=None, extra_args=()):
    ids = ids or [f"g{i}" for i in range(len(statuses))]
    sequence = tuple(_stub(gate_id, s) for gate_id, s in zip(ids, statuses))
    monkeypatch.setattr(run_gates, "GATE_SEQUENCE", sequence)
    out = tmp_path / "gates.json"
    code = run_gates.main(["--json-out", str(out), "--md-out", str(tmp_path / "gates.md"), *extra_args])
    ran = [g["gate_id"] for g in json.loads(out.read_text(encoding="utf-8"))["gates"]]
    return code, ran


def _recorded(tmp_path):
    payload = json.loads((tmp_path / "gates.json").read_text(encoding="utf-8"))
    return {g["gate_id"]: g["status"] for g in payload["gates"]}


def test_blocked_does_not_halt_later_gates(monkeypatch, tmp_path):
    code, ran = _run(monkeypatch, tmp_path, [GateStatus.PASS, GateStatus.BLOCKED, GateStatus.PASS, GateStatus.WARN])
    assert ran == ["g0", "g1", "g2", "g3"]
    assert code == 2  # an UNacknowledged block: a new block exits non-zero


# -- exit-code policy: option (b) with an acknowledged list -----------------

ACK = ["g0_spec", "g7_submission", "g8_hygiene"]


def test_acknowledged_block_exits_zero_but_is_still_reported_blocked(monkeypatch, tmp_path):
    assert "g7_submission" in run_gates.ACKNOWLEDGED_BLOCKED
    code, ran = _run(monkeypatch, tmp_path, [GateStatus.PASS, GateStatus.BLOCKED, GateStatus.PASS], ids=ACK)
    assert code == 0
    assert ran == ACK
    assert _recorded(tmp_path)["g7_submission"] == "BLOCKED"  # never rewritten as a pass


def test_strict_blocked_restores_exit_2(monkeypatch, tmp_path):
    code, _ = _run(
        monkeypatch, tmp_path, [GateStatus.PASS, GateStatus.BLOCKED, GateStatus.PASS], ids=ACK,
        extra_args=["--strict-blocked"],
    )
    assert code == 2


def test_a_new_block_alongside_the_acknowledged_one_exits_2(monkeypatch, tmp_path):
    """G0 blocked (e.g. HF access refused) must not hide behind G7's acknowledgement."""
    code, _ = _run(monkeypatch, tmp_path, [GateStatus.BLOCKED, GateStatus.BLOCKED, GateStatus.PASS], ids=ACK)
    assert code == 2


def test_fail_beats_an_acknowledged_block(monkeypatch, tmp_path):
    code, ran = _run(monkeypatch, tmp_path, [GateStatus.PASS, GateStatus.BLOCKED, GateStatus.FAIL], ids=ACK)
    assert code == 1 and ran == ACK


def test_every_acknowledged_block_has_a_reason_and_names_a_real_gate():
    from sepiq_b.gates import GATES_BY_ID

    for gate_id, reason in run_gates.ACKNOWLEDGED_BLOCKED.items():
        assert gate_id in GATES_BY_ID
        assert len(reason) > 40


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
