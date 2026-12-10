"""``scripts/update_readme_gates.py``: counts, MOCK refusal, idempotence.

Uses a tiny hand-made gates.json fixture (aggregate values only, nothing from
the real corpus) and a temporary README, so the real README is never touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import update_readme_gates as urg

IMPLEMENTED = ["g0_spec", "g1_schema", "g2_labels", "g3_splits", "g4_sanity", "g5_performance", "g6_calibration"]


def _gate(gate_id: str, status: str, tag: str = "REAL") -> dict:
    return {
        "gate_id": gate_id,
        "name": gate_id,
        "status": status,
        "data_tag": tag,
        "measurements": [{"name": "m", "value": 1, "status": status}],
    }


def _write_json(path: Path, statuses: dict[str, str], tag: str = "REAL") -> Path:
    data = {
        "generated_utc": "2026-01-02T03:04:05Z",
        "data_tag": tag,
        "gates": [_gate(gid, st, tag) for gid, st in statuses.items()],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _write_readme(path: Path) -> tuple[bytes, bytes]:
    before = "# Title\r\n\r\nintro — keep me ✓\r\n\r\n"
    after = "\r\n\r\ntrailing text\r\nno final newline"
    body = before + urg.START_MARKER + "\r\nold stuff\r\n" + urg.END_MARKER + after
    path.write_bytes(body.encode("utf-8"))
    return before.encode("utf-8"), after.encode("utf-8")


STATUSES = {
    "g0_spec": "WARN",
    "g1_schema": "WARN",
    "g2_labels": "PASS",
    "g3_splits": "FAIL",
    "g4_sanity": "PASS",
    "g5_performance": "WARN",
    "g6_calibration": "PASS",
}


def test_count_logic(tmp_path):
    data = urg.load_gates_json(_write_json(tmp_path / "g.json", STATUSES))
    rows, counts = urg.build_rows(data, IMPLEMENTED)
    assert counts == urg.Counts(
        planned=10, implemented=7, completed=6, passed=3, warned=3,
        blocked=0, failed=1, not_run=0, remaining=3,
    )
    states = {r.label: r.state for r in rows}
    assert states["G3"] == urg.FAILED
    assert states["G0"] == states["G2"] == urg.COMPLETED
    assert [lbl for lbl, s in states.items() if s == urg.REMAINING] == ["G7", "G8", "G9"]


def test_blocked_is_its_own_state_not_completed_not_failed(tmp_path):
    statuses = dict(STATUSES, g7_submission="BLOCKED", g8_hygiene="PASS", g9_reproducibility="WARN")
    implemented = IMPLEMENTED + ["g7_submission", "g8_hygiene", "g9_reproducibility"]
    data = urg.load_gates_json(_write_json(tmp_path / "g.json", statuses))
    rows, counts = urg.build_rows(data, implemented)
    assert counts.blocked == 1 and counts.remaining == 0 and counts.implemented == 10
    assert counts.completed == 8 and counts.failed == 1
    assert next(r for r in rows if r.label == "G7").state == urg.BLOCKED
    block = urg.render_block(data, rows, counts)
    assert "1 BLOCKED" in block and "Blocked" in block
    assert "█" * 8 + "▒" + "░" in block


def test_implemented_but_missing_from_run_is_not_completed(tmp_path):
    partial = {k: v for k, v in STATUSES.items() if k != "g6_calibration"}
    data = urg.load_gates_json(_write_json(tmp_path / "g.json", partial))
    rows, counts = urg.build_rows(data, IMPLEMENTED)
    assert counts.not_run == 1 and counts.completed == 5
    assert next(r for r in rows if r.label == "G6").state == urg.NOT_RUN


def test_unregistered_planned_gate_counts_as_remaining(tmp_path):
    data = urg.load_gates_json(_write_json(tmp_path / "g.json", STATUSES))
    _, counts = urg.build_rows(data, IMPLEMENTED[:-1])
    assert counts.implemented == 6 and counts.remaining == 4


@pytest.mark.parametrize("where", ["top", "gate"])
def test_refuses_mock(tmp_path, where):
    path = _write_json(tmp_path / "g.json", STATUSES, tag="REAL")
    data = json.loads(path.read_text(encoding="utf-8"))
    if where == "top":
        data["data_tag"] = "MOCK"
    else:
        data["gates"][2]["data_tag"] = "MOCK"
    path.write_text(json.dumps(data), encoding="utf-8")
    readme = tmp_path / "README.md"
    _write_readme(readme)
    original = readme.read_bytes()
    with pytest.raises(urg.RefuseError, match="MOCK"):
        urg.update(readme, path, IMPLEMENTED)
    assert readme.read_bytes() == original
    assert urg.main(["--readme", str(readme), "--gates-json", str(path)]) == 2
    assert readme.read_bytes() == original


def test_idempotent_and_outside_bytes_preserved(tmp_path):
    gates_json = _write_json(tmp_path / "g.json", STATUSES)
    readme = tmp_path / "README.md"
    before, after = _write_readme(readme)

    changed, _ = urg.update(readme, gates_json, IMPLEMENTED)
    first = readme.read_bytes()
    assert changed
    assert first.startswith(before) and first.endswith(after)
    assert b"old stuff" not in first
    assert b"Gates: 7 of 10 implemented" in first
    assert "\n".encode() not in first.replace(b"\r\n", b"")  # line endings kept CRLF

    changed_again, _ = urg.update(readme, gates_json, IMPLEMENTED)
    assert not changed_again
    assert readme.read_bytes() == first


def test_missing_markers_refused(tmp_path):
    gates_json = _write_json(tmp_path / "g.json", STATUSES)
    readme = tmp_path / "README.md"
    readme.write_text("no markers here\n", encoding="utf-8")
    with pytest.raises(urg.RefuseError, match="exactly one"):
        urg.update(readme, gates_json, IMPLEMENTED)


def test_planned_gates_cover_registry():
    """Every registered gate must have a planned row, or the table would drop it."""
    planned = {p.gate_id for p in urg.PLANNED_GATES}
    assert set(urg.implemented_gate_ids()) <= planned
