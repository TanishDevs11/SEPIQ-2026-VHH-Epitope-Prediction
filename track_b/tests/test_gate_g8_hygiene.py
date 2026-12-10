"""G8 -- the hygiene gate, and the hygiene rules it added.

The new rules (OAuth token shapes, sequence-shaped runs, effective ignore
rules, data paths in history) are exercised in throwaway git repositories
under tmp_path. Token and sequence strings are assembled at runtime so this
file contains nothing the scanner would flag in the real repository.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sepiq_b.gates.base import GateContext, GateStatus
from sepiq_b.gates.g8_hygiene import G8HygieneGate
from sepiq_b.hygiene import (
    MIN_SEQUENCE_RUN,
    REQUIRED_GITIGNORE_ENTRIES,
    check_gitignore_effective,
    check_track_a_untouched,
    full_repo_scan,
    history_data_paths,
    scan_sequence_runs,
    scan_token_text,
)


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / "track_b").mkdir()
    (tmp_path / ".gitignore").write_text("\n".join(REQUIRED_GITIGNORE_ENTRIES) + "\n", encoding="utf-8")
    (tmp_path / "track_b" / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _sequence_run(n: int = MIN_SEQUENCE_RUN) -> str:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    return "".join(alphabet[i % len(alphabet)] for i in range(n))


# ---------------------------------------------------------------------------
# Token shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefix", ["hf" + "_oauth_", "oauth" + "-"])
def test_oauth_token_shapes_are_detected(prefix):
    assert scan_token_text("t = '" + prefix + "Ab1" * 8 + "'") is not None


def test_short_oauth_mentions_are_not_flagged():
    assert scan_token_text("use an oauth-token here; see hf_oauth docs") is None


# ---------------------------------------------------------------------------
# Sequence-shaped runs
# ---------------------------------------------------------------------------


def test_sequence_run_in_a_report_is_flagged_even_if_allowlisted(tmp_path):
    report = tmp_path / "track_b" / "reports" / "r.md"
    report.parent.mkdir(parents=True)
    report.write_text("clone " + _sequence_run() + "\n", encoding="utf-8")
    allow = {"track_b/reports/r.md": "trying to exempt a report"}
    result, runs = scan_sequence_runs([report], tmp_path, allow)
    assert not result.ok and len(runs) == 1
    assert _sequence_run() not in " ".join(str(v) for v in result.violations)


def test_allowlisted_fixture_is_exempt_but_its_runs_are_returned(tmp_path):
    fixture = tmp_path / "track_b" / "tests" / "fx.py"
    fixture.parent.mkdir(parents=True)
    fixture.write_text(f"SEQ = '{_sequence_run(40)}'\n", encoding="utf-8")
    result, runs = scan_sequence_runs([fixture], tmp_path, {"track_b/tests/fx.py": "synthetic"})
    assert result.ok
    assert runs == [_sequence_run(40)]


def test_unlisted_file_with_a_sequence_is_flagged(tmp_path):
    module = tmp_path / "track_b" / "m.py"
    module.parent.mkdir(parents=True)
    module.write_text(f"S = '{_sequence_run()}'\n", encoding="utf-8")
    assert not scan_sequence_runs([module], tmp_path, {})[0].ok


def test_short_upper_case_text_is_not_a_sequence(tmp_path):
    module = tmp_path / "track_b" / "m.py"
    module.parent.mkdir(parents=True)
    module.write_text("CONSTANT_NAME = 'ACDEFGHIKLMNPQRSTVWY'\n", encoding="utf-8")
    assert scan_sequence_runs([module], tmp_path, {})[0].ok


# ---------------------------------------------------------------------------
# .gitignore effectiveness and history
# ---------------------------------------------------------------------------


def test_gitignore_effective_in_a_clean_repo(git_repo):
    assert check_gitignore_effective(git_repo).ok


def test_negation_rule_makes_gitignore_ineffective(git_repo):
    """The entry is still *present* (check_gitignore passes) but a later
    negation of the directory un-ignores it. (Negating a single file inside an
    excluded directory has no effect in git, so that is not a risk.)"""
    with (git_repo / ".gitignore").open("a", encoding="utf-8") as fh:
        fh.write("!track_b/data/\n")
    result = check_gitignore_effective(git_repo)
    assert any(v.kind == "gitignore-ineffective" for v in result.violations)


def test_force_added_file_in_ignored_dir_is_caught(git_repo):
    target = git_repo / "track_b" / "data" / "x.txt"
    target.parent.mkdir(parents=True)
    target.write_text("x\n", encoding="utf-8")
    _git(git_repo, "add", "-f", "track_b/data/x.txt")
    result = check_gitignore_effective(git_repo)
    assert any(v.kind == "tracked-in-ignored-dir" for v in result.violations)


def test_deleted_data_file_is_still_found_in_history(git_repo):
    data = git_repo / "track_b" / "rows.csv"
    data.write_text("a\n1\n", encoding="utf-8")
    _git(git_repo, "add", "-f", "track_b/rows.csv")
    _git(git_repo, "commit", "-q", "-m", "oops")
    _git(git_repo, "rm", "-q", "track_b/rows.csv")
    _git(git_repo, "commit", "-q", "-m", "remove")
    assert history_data_paths(git_repo) == ["track_b/rows.csv"]
    assert not full_repo_scan(git_repo, "HEAD").ok


def test_track_a_check_against_a_baseline_sees_later_changes(git_repo):
    baseline = _git(git_repo, "rev-parse", "HEAD").strip()
    (git_repo / "track_a.py").write_text("changed\n", encoding="utf-8")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-q", "-m", "touch track A")
    assert not check_track_a_untouched(git_repo, baseline).ok
    # ...while diffing against the current tip proves nothing:
    assert check_track_a_untouched(git_repo, "HEAD").ok


# ---------------------------------------------------------------------------
# The gate, on this repository
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def g8_result(schema, config):
    return G8HygieneGate().run(GateContext(source="mock", schema=schema, config=config))


def test_this_repository_passes_g8(g8_result):
    assert g8_result.status in (GateStatus.PASS, GateStatus.WARN), [
        (m.name, m.value) for m in g8_result.measurements if m.status is GateStatus.FAIL
    ]


def test_g8_states_the_track_a_check_scope(g8_result):
    assert any("passes trivially" in m and "baseline" in m for m in g8_result.messages)


def test_g8_reports_one_measurement_per_rule(g8_result):
    names = {m.name for m in g8_result.measurements}
    for expected in (
        "tracked_data_extension_files",
        "tracked_files_over_5mb",
        "token_shaped_strings",
        "data_paths_ever_committed",
        "gitignore_missing_entries",
        "gitignore_ineffective_or_bypassed",
        "sequence_runs_in_reports",
        "sequence_runs_outside_allowlist",
        "dataset_sequences_in_tracked_files",
        "readme_notice_problems",
        "track_a_files_changed_since_baseline",
    ):
        assert expected in names


def test_g8_needs_no_data():
    assert G8HygieneGate.needs_data is False
