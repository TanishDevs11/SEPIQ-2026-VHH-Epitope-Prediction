"""G7 -- the submission gate reads SPEC.md; it is not hard-coded to BLOCKED.

The central test: a fake SPEC.md with every contract field filled in and no
task mismatch turns G7 into a real PASS for a matching file and a real FAIL
for a non-matching one, with no code change. Both containers (CSV and PDB)
are exercised. Everything is synthetic and lives in tmp_path.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from sepiq_b import TRACK_B_ROOT
from sepiq_b.gates.base import GateContext, GateStatus
from sepiq_b.gates.g7_submission import G7SubmissionGate
from sepiq_b.submit.validator import ContractError, load_contract, validate_submission
from sepiq_b.submit.writer import SubmissionRefused, refusal_reasons, write_submission

REAL_SPEC = TRACK_B_ROOT / "SPEC.md"

CSV_CONTRACT = """\
artifact: per_sequence_probability
container: csv
filename_pattern: 'track_b_[a-z]+\\.csv'
target_ids: ["ONU11", "ONU13", "ONU23"]
csv:
  columns: ["clone_id", "probability"]
  id_column: clone_id
  expected_rows: 3
  value_columns:
    probability: {dtype: float, min: 0.0, max: 1.0}
"""

PDB_CONTRACT = """\
artifact: per_sequence_probability
container: pdb
filename_pattern: 'T\\d{3}\\.pdb'
target_ids: ["381", "382"]
pdb:
  header_target_pattern: '^HEADER\\s+CAPRI_(?P<target>\\d+)'
  min_models: 1
  max_models: 3
  require_ter: true
"""


def _spec(tmp_path: Path, contract: str, mismatch: bool = False, name: str = "SPEC.md") -> Path:
    text = (
        "# fake spec\n\n## 9. Machine-readable status block\n\n```yaml\n"
        "task_definition: FOUND\nevaluation_metric: FOUND\nsubmission_format: FOUND\n"
        f"task_mismatch: {'true' if mismatch else 'false'}\n```\n\n"
        "## 10. Machine-readable submission contract\n\n```yaml\n" + contract + "```\n"
    )
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _context(spec: Path, submission_dir: Path, schema, config, allow_guess: bool = False) -> GateContext:
    cfg = copy.deepcopy(config)
    cfg["gates"]["g7_submission"]["submission_dir"] = str(submission_dir)
    cfg["gates"]["g7_submission"]["allow_guessed_format"] = allow_guess
    return GateContext(source="mock", schema=schema, config=cfg, spec_path=spec)


def _csv(path: Path, rows: list[tuple[str, str]], header: str = "clone_id,probability") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "".join(f"{a},{b}\n" for a, b in rows), encoding="utf-8")
    return path


def _atom(serial: int, x: float = 1.0) -> str:
    return f"ATOM  {serial:5d}  CA  ALA A{serial:4d}    {x:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00  0.00           C"


def _pdb(path: Path, target: str, n_models: int = 2, *, drop_end=False, unbalanced=False, bad_xyz=False) -> Path:
    lines = [f"HEADER    CAPRI_{target}"]
    for i in range(1, n_models + 1):
        lines.append(f"MODEL     {i:4d}")
        lines.append(_atom(1, float("nan") if bad_xyz and i == 1 else 1.0))
        lines.append("TER")
        if not (unbalanced and i == n_models):
            lines.append("ENDMDL")
    if not drop_end:
        lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


GOOD_ROWS = [("ONU11", "0.1"), ("ONU13", "0.9"), ("ONU23", "0.5")]


# ---------------------------------------------------------------------------
# The real spec: BLOCKED, with both reasons, and the writer refuses
# ---------------------------------------------------------------------------


def test_real_spec_is_blocked_not_failed(tmp_path, schema, config):
    result = G7SubmissionGate().run(_context(REAL_SPEC, tmp_path / "sub", schema, config))
    assert result.status is GateStatus.BLOCKED
    message = " ".join(result.messages)
    assert "filename_pattern" in message and "atomic_complex_structure" in message
    assert not result.status.counts_as_pass and not result.status.is_blocking


def test_real_spec_writer_refuses(tmp_path):
    reasons = refusal_reasons(REAL_SPEC)
    assert any("UNKNOWN" in r for r in reasons)
    assert any("task_mismatch" in r for r in reasons)
    with pytest.raises(SubmissionRefused):
        write_submission([0.5], tmp_path, REAL_SPEC)
    assert not any(tmp_path.iterdir())


def test_real_contract_unresolved_fields_are_the_unknown_ones():
    contract = load_contract(REAL_SPEC)
    assert contract.container == "pdb"
    assert set(contract.unresolved_fields()) == {"filename_pattern", "pdb.header_target_pattern"}


# ---------------------------------------------------------------------------
# A filled-in spec flips the gate to real PASS / FAIL (CSV)
# ---------------------------------------------------------------------------


def test_filled_spec_and_matching_csv_passes(tmp_path, schema, config):
    spec = _spec(tmp_path, CSV_CONTRACT)
    sub = tmp_path / "sub"
    _csv(sub / "track_b_entry.csv", GOOD_ROWS)
    result = G7SubmissionGate().run(_context(spec, sub, schema, config))
    assert result.status is GateStatus.PASS, result.messages


@pytest.mark.parametrize(
    "name, rows, header, failed_check",
    [
        ("track_b_entry.csv", GOOD_ROWS[:2], None, "target_ids.set_equality"),
        ("track_b_entry.csv", GOOD_ROWS + [("ONU11", "0.2")], None, "target_ids.no_duplicates"),
        ("track_b_entry.csv", [("ONU11", "nan"), *GOOD_ROWS[1:]], None, "csv.probability.no_nan_inf"),
        ("track_b_entry.csv", [("ONU11", "inf"), *GOOD_ROWS[1:]], None, "csv.probability.no_nan_inf"),
        ("track_b_entry.csv", [("ONU11", "1.5"), *GOOD_ROWS[1:]], None, "csv.probability.range"),
        ("track_b_entry.csv", [("ONU11", "high"), *GOOD_ROWS[1:]], None, "csv.probability.type_float"),
        ("track_b_entry.csv", GOOD_ROWS, "id,probability", "csv.columns_exact"),
        ("Entry.csv", GOOD_ROWS, None, "filename_pattern"),
    ],
)
def test_filled_spec_and_non_matching_csv_fails(tmp_path, schema, config, name, rows, header, failed_check):
    spec = _spec(tmp_path, CSV_CONTRACT)
    sub = tmp_path / "sub"
    _csv(sub / name, rows, header or "clone_id,probability")
    result = G7SubmissionGate().run(_context(spec, sub, schema, config))
    assert result.status is GateStatus.FAIL
    failed = {f["check"] for f in result.details["findings"] if not f["ok"]}
    assert failed_check in failed


def test_filled_spec_but_no_file_fails(tmp_path, schema, config):
    spec = _spec(tmp_path, CSV_CONTRACT)
    result = G7SubmissionGate().run(_context(spec, tmp_path / "empty", schema, config))
    assert result.status is GateStatus.FAIL


# ---------------------------------------------------------------------------
# ... and for the CAPRI-shaped PDB container
# ---------------------------------------------------------------------------


def test_filled_spec_and_matching_pdb_passes(tmp_path, schema, config):
    spec = _spec(tmp_path, PDB_CONTRACT)
    sub = tmp_path / "sub"
    _pdb(sub / "T381.pdb", "381")
    _pdb(sub / "T382.pdb", "382", n_models=3)
    result = G7SubmissionGate().run(_context(spec, sub, schema, config))
    assert result.status is GateStatus.PASS, result.messages


@pytest.mark.parametrize(
    "kwargs, failed_check",
    [
        ({"n_models": 4}, "pdb.model_count"),
        ({"drop_end": True}, "pdb.ends_with_END"),
        ({"unbalanced": True}, "pdb.model_endmdl_balanced"),
        ({"bad_xyz": True}, "pdb.coordinates_finite"),
    ],
)
def test_filled_spec_and_non_matching_pdb_fails(tmp_path, schema, config, kwargs, failed_check):
    spec = _spec(tmp_path, PDB_CONTRACT)
    sub = tmp_path / "sub"
    _pdb(sub / "T381.pdb", "381", **kwargs)
    _pdb(sub / "T382.pdb", "382")
    result = G7SubmissionGate().run(_context(spec, sub, schema, config))
    assert result.status is GateStatus.FAIL
    assert failed_check in {f["check"] for f in result.details["findings"] if not f["ok"]}


def test_pdb_wrong_target_set_fails(tmp_path, schema, config):
    spec = _spec(tmp_path, PDB_CONTRACT)
    sub = tmp_path / "sub"
    _pdb(sub / "T381.pdb", "381")
    _pdb(sub / "T999.pdb", "999")
    result = G7SubmissionGate().run(_context(spec, sub, schema, config))
    assert result.status is GateStatus.FAIL
    assert "target_ids.set_equality" in {f["check"] for f in result.details["findings"] if not f["ok"]}


# ---------------------------------------------------------------------------
# Blocking rules
# ---------------------------------------------------------------------------


def test_filled_format_but_task_mismatch_stays_blocked(tmp_path, schema, config):
    """A sequence-level classifier cannot satisfy G7 even with a known format."""
    spec = _spec(tmp_path, CSV_CONTRACT.replace("per_sequence_probability", "atomic_complex_structure"))
    result = G7SubmissionGate().run(_context(spec, tmp_path / "sub", schema, config))
    assert result.status is GateStatus.BLOCKED
    spec2 = _spec(tmp_path, CSV_CONTRACT, mismatch=True, name="SPEC2.md")
    assert G7SubmissionGate().run(_context(spec2, tmp_path / "sub", schema, config)).status is GateStatus.BLOCKED


def test_one_unknown_field_blocks(tmp_path, schema, config):
    spec = _spec(tmp_path, CSV_CONTRACT.replace("expected_rows: 3", "expected_rows: UNKNOWN"))
    result = G7SubmissionGate().run(_context(spec, tmp_path / "sub", schema, config))
    assert result.status is GateStatus.BLOCKED
    assert "csv.expected_rows" in load_contract(spec).unresolved_fields()


def test_a_file_present_while_blocked_fails(tmp_path, schema, config):
    """While blocked, a file in the submission directory can only be a guess."""
    sub = tmp_path / "sub"
    _csv(sub / "guess.csv", GOOD_ROWS)
    result = G7SubmissionGate().run(_context(REAL_SPEC, sub, schema, config))
    assert result.status is GateStatus.FAIL


def test_allowing_a_guessed_format_fails(tmp_path, schema, config):
    spec = _spec(tmp_path, CSV_CONTRACT)
    sub = tmp_path / "sub"
    _csv(sub / "track_b_entry.csv", GOOD_ROWS)
    result = G7SubmissionGate().run(_context(spec, sub, schema, config, allow_guess=True))
    assert result.status is GateStatus.FAIL


def test_validator_refuses_an_unresolved_contract(tmp_path):
    contract = load_contract(REAL_SPEC)
    with pytest.raises(ContractError):
        validate_submission([tmp_path / "x.pdb"], contract)


def test_missing_contract_block_fails_the_gate(tmp_path, schema, config):
    spec = tmp_path / "SPEC.md"
    spec.write_text("## 9. Machine-readable status block\n```yaml\ntask_mismatch: false\n```\n", encoding="utf-8")
    assert G7SubmissionGate().run(_context(spec, tmp_path, schema, config)).status is GateStatus.FAIL


def test_writer_refuses_even_with_a_resolved_matching_contract(tmp_path):
    """No emitter is implemented; the stub never writes."""
    spec = _spec(tmp_path, CSV_CONTRACT)
    assert refusal_reasons(spec) == []
    with pytest.raises(SubmissionRefused, match="no submission emitter"):
        write_submission([0.5], tmp_path / "out", spec)
    assert not (tmp_path / "out").exists()
