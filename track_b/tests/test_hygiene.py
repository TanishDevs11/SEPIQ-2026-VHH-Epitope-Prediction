"""Tests for the licence-protection scanner.

Every violation is built synthetically in a tmp directory. Nothing here reads
or writes anything in the real repository, and no real token is used -- the
token test constructs a string of the right *shape* from parts, so this test
file itself does not contain a token-shaped literal that the scanner would
flag when it scans the repo.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sepiq_b.hygiene import (
    FORBIDDEN_SUFFIXES,
    MAX_TRACKED_BYTES,
    REQUIRED_GITIGNORE_ENTRIES,
    check_gitignore,
    check_readme_notice,
    scan_paths,
    scan_token_text,
)


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    (tmp_path / "track_b").mkdir()
    return tmp_path


# ---------------------------------------------------------------------------
# A clean tree passes
# ---------------------------------------------------------------------------


def test_clean_python_file_passes(fake_repo):
    target = fake_repo / "track_b" / "module.py"
    target.write_text("x = 1\n", encoding="utf-8")
    assert scan_paths([target], fake_repo).ok


def test_missing_file_is_skipped_not_an_error(fake_repo):
    """A staged deletion names a path that no longer exists; that is normal."""
    assert scan_paths([fake_repo / "track_b" / "gone.py"], fake_repo).ok


# ---------------------------------------------------------------------------
# Size
# ---------------------------------------------------------------------------


def test_large_file_under_track_b_is_refused(fake_repo):
    target = fake_repo / "track_b" / "big.bin"
    target.write_bytes(b"\0" * (MAX_TRACKED_BYTES + 1))
    result = scan_paths([target], fake_repo)
    assert not result.ok
    assert any(v.kind == "large-file" for v in result.violations)


def test_large_file_outside_track_b_is_not_our_business(fake_repo):
    """Track A owns its own files; this guard is scoped to track_b/."""
    target = fake_repo / "big.bin"
    target.write_bytes(b"\0" * (MAX_TRACKED_BYTES + 1))
    assert scan_paths([target], fake_repo).ok


# ---------------------------------------------------------------------------
# Data extensions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", FORBIDDEN_SUFFIXES)
def test_every_data_extension_is_refused_under_track_b(fake_repo, suffix):
    target = fake_repo / "track_b" / f"rows{suffix}"
    target.write_text("a,b\n1,2\n", encoding="utf-8")
    result = scan_paths([target], fake_repo)
    assert not result.ok, f"{suffix} was allowed through"
    assert any(v.kind == "data-extension" for v in result.violations)


def test_small_data_file_is_still_refused(fake_repo):
    """Size and extension are independent rules: a 10-byte CSV of real clones
    is still a redistributed subset of a gated dataset."""
    target = fake_repo / "track_b" / "tiny.csv"
    target.write_text("x\n1\n", encoding="utf-8")
    result = scan_paths([target], fake_repo)
    assert any(v.kind == "data-extension" for v in result.violations)


def test_nested_data_file_is_refused(fake_repo):
    nested = fake_repo / "track_b" / "reports" / "figures"
    nested.mkdir(parents=True)
    target = nested / "oof.parquet"
    target.write_text("x", encoding="utf-8")
    assert not scan_paths([target], fake_repo).ok


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


def _token_shaped() -> str:
    """Build a token-shaped string from parts.

    Assembled at runtime so this source file contains no literal that the
    scanner would match when it scans the repository itself.
    """
    return "hf" + "_" + ("Aa1" * 8)


def test_token_shape_is_detected_in_text():
    assert scan_token_text(f"token = '{_token_shaped()}'") is not None


def test_ordinary_text_is_not_flagged():
    assert scan_token_text("export HF_TOKEN=hf_xxx  # placeholder") is None
    assert scan_token_text("see huggingface_hub docs") is None


def test_token_in_a_committed_file_is_refused(fake_repo):
    target = fake_repo / "track_b" / "settings.py"
    target.write_text(f'TOKEN = "{_token_shaped()}"\n', encoding="utf-8")
    result = scan_paths([target], fake_repo)
    assert not result.ok
    assert any(v.kind == "token-shape" for v in result.violations)


def test_violation_message_never_echoes_the_token(fake_repo):
    """Reporting the matched text would copy the secret into CI logs."""
    token = _token_shaped()
    target = fake_repo / "track_b" / "settings.py"
    target.write_text(f'TOKEN = "{token}"\n', encoding="utf-8")
    result = scan_paths([target], fake_repo)
    rendered = " ".join(str(v) for v in result.violations)
    assert token not in rendered
    assert "offset" in rendered


def test_token_outside_track_b_is_still_refused(fake_repo):
    """A leaked token anywhere is a leaked token; this rule is repo-wide,
    unlike the size and extension rules."""
    target = fake_repo / "notes.md"
    target.write_text(_token_shaped(), encoding="utf-8")
    assert not scan_paths([target], fake_repo).ok


# ---------------------------------------------------------------------------
# .gitignore and README
# ---------------------------------------------------------------------------


def test_missing_gitignore_entries_are_reported(fake_repo):
    (fake_repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    result = check_gitignore(fake_repo)
    assert not result.ok
    assert len(result.violations) == len(REQUIRED_GITIGNORE_ENTRIES)


def test_complete_gitignore_passes(fake_repo):
    (fake_repo / ".gitignore").write_text(
        "\n".join(REQUIRED_GITIGNORE_ENTRIES) + "\n", encoding="utf-8"
    )
    assert check_gitignore(fake_repo).ok


def test_readme_without_the_notice_is_reported(fake_repo):
    (fake_repo / "track_b" / "README.md").write_text("# hello\n", encoding="utf-8")
    assert not check_readme_notice(fake_repo).ok


def test_readme_with_the_notice_passes(fake_repo):
    (fake_repo / "track_b" / "README.md").write_text(
        "Provided by SEPIQ / COGNANO. We do not redistribute the dataset.\n",
        encoding="utf-8",
    )
    assert check_readme_notice(fake_repo).ok


def test_absent_readme_is_reported(fake_repo):
    result = check_readme_notice(fake_repo)
    assert not result.ok
    assert "missing" in result.violations[0].detail


# ---------------------------------------------------------------------------
# The real repository must itself be clean
# ---------------------------------------------------------------------------


def test_this_repository_passes_its_own_gitignore_check():
    from sepiq_b import REPO_ROOT

    assert check_gitignore(REPO_ROOT).ok


def test_this_repository_has_the_required_readme_notice():
    from sepiq_b import REPO_ROOT

    assert check_readme_notice(REPO_ROOT).ok
