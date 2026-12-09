"""Licence-protection scanning: the single implementation behind three callers.

The SEPIQ Track B dataset is gated and its data-use terms forbid
redistribution ("not redistribute, rehost, sell, publish, or share the dataset
or substantial subsets of it"). The practical consequence for this repository
is that *no* real data, derived row-level data, embedding of a real sequence,
or model output carrying sequences may ever enter git history, because git
history is effectively append-only and this remote is public.

Three callers share the logic in this module so the rules cannot drift apart:

1. ``track_b/scripts/pre_commit_guard.py`` -- the git pre-commit hook, which
   scans the *staged* set and refuses the commit.
2. ``sepiq_b.gates.g8_hygiene`` -- the G8 gate, which scans the *tracked* set
   and the working tree.
3. ``track_b/tests/test_hygiene.py`` -- which builds synthetic violations in a
   temp directory and asserts each one is caught.

Nothing here reads a secret. The token scan looks for the *shape* of a
Hugging Face token so an accidentally pasted one is caught before it is
committed; the matched text is never printed back, only the file and offset.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# A file this large under track_b/ is assumed to be real data or a model
# artifact. The threshold is deliberately well below any real SEPIQ file
# (the smallest is 126 MB) so it trips long before a licence breach is big.
MAX_TRACKED_BYTES = 5 * 1024 * 1024

# Row-level / binary data extensions that must never be tracked under track_b/.
FORBIDDEN_SUFFIXES = (".parquet", ".csv", ".tsv", ".npy", ".pt", ".pkl")

# Hugging Face tokens look like `hf_` + >=20 alphanumerics. This pattern does
# not match its own source text, so this file is safe to scan with itself.
TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{20,}")

# Extensions worth opening and scanning for a pasted token. Binary blobs are
# skipped: a token inside one is vanishingly unlikely and decoding is costly.
TEXT_SUFFIXES = (
    ".py",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".json",
    ".cfg",
    ".toml",
    ".ini",
    ".sh",
    ".ipynb",
    "",  # extensionless files such as Makefile
)

# .gitignore entries that must be present for the gate to pass.
REQUIRED_GITIGNORE_ENTRIES = ("track_b/data/", "track_b/artifacts/", "track_b/cache/")

# Phrases track_b/README.md must contain (data-use notice + acknowledgement).
REQUIRED_README_PHRASES = ("SEPIQ", "COGNANO", "not redistribute")


@dataclass
class Violation:
    """One hygiene failure, with enough detail to fix it and no secret in it."""

    kind: str
    path: str
    detail: str

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return f"[{self.kind}] {self.path}: {self.detail}"


@dataclass
class ScanResult:
    violations: list[Violation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def add(self, kind: str, path: str | Path, detail: str) -> None:
        self.violations.append(Violation(kind, str(path).replace("\\", "/"), detail))


def _is_text_candidate(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES


def scan_token_text(text: str) -> int | None:
    """Return the offset of the first token-shaped string, or None.

    Returns an offset rather than the match so no caller can accidentally log
    a real token.
    """
    match = TOKEN_PATTERN.search(text)
    return match.start() if match else None


def scan_paths(paths: list[Path], repo_root: Path) -> ScanResult:
    """Scan an explicit list of files for size, extension and token violations.

    ``paths`` may contain entries that no longer exist (a staged deletion);
    those are skipped rather than raising.
    """
    result = ScanResult()
    for path in paths:
        absolute = path if path.is_absolute() else repo_root / path
        try:
            relative = absolute.relative_to(repo_root)
        except ValueError:
            relative = path
        rel_posix = str(relative).replace("\\", "/")

        if not absolute.is_file():
            continue

        under_track_b = rel_posix.startswith("track_b/")

        size = absolute.stat().st_size
        if under_track_b and size > MAX_TRACKED_BYTES:
            result.add(
                "large-file",
                rel_posix,
                f"{size / 1024 / 1024:.1f} MB exceeds the "
                f"{MAX_TRACKED_BYTES / 1024 / 1024:.0f} MB limit for track_b/",
            )

        if under_track_b and absolute.suffix.lower() in FORBIDDEN_SUFFIXES:
            result.add(
                "data-extension",
                rel_posix,
                f"{absolute.suffix} files may not be tracked under track_b/ "
                "(gated-dataset licence)",
            )

        if _is_text_candidate(absolute) and size <= MAX_TRACKED_BYTES:
            try:
                text = absolute.read_text(encoding="utf-8", errors="ignore")
            except OSError:  # pragma: no cover - unreadable file
                continue
            offset = scan_token_text(text)
            if offset is not None:
                result.add(
                    "token-shape",
                    rel_posix,
                    f"a Hugging Face token-shaped string occurs at byte offset "
                    f"{offset}; remove it and rotate the token",
                )

    return result


def _git(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout


def staged_paths(repo_root: Path) -> list[Path]:
    """Files staged for commit (added/copied/modified/renamed, not deleted)."""
    out = _git(repo_root, "diff", "--cached", "--name-only", "--diff-filter=ACMR")
    return [Path(line) for line in out.splitlines() if line.strip()]


def tracked_paths(repo_root: Path, prefix: str = "track_b") -> list[Path]:
    out = _git(repo_root, "ls-files", prefix)
    return [Path(line) for line in out.splitlines() if line.strip()]


def check_gitignore(repo_root: Path) -> ScanResult:
    result = ScanResult()
    path = repo_root / ".gitignore"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    entries = {line.strip() for line in text.splitlines()}
    for required in REQUIRED_GITIGNORE_ENTRIES:
        if required not in entries:
            result.add("gitignore", ".gitignore", f"missing required entry {required!r}")
    return result


def check_readme_notice(repo_root: Path) -> ScanResult:
    result = ScanResult()
    path = repo_root / "track_b" / "README.md"
    if not path.exists():
        result.add("readme", "track_b/README.md", "file is missing")
        return result
    text = path.read_text(encoding="utf-8")
    for phrase in REQUIRED_README_PHRASES:
        if phrase.lower() not in text.lower():
            result.add(
                "readme",
                "track_b/README.md",
                f"data-use notice / acknowledgement is missing the phrase {phrase!r}",
            )
    return result


def check_track_a_untouched(repo_root: Path, base: str = "main") -> ScanResult:
    """Assert no Track A file differs from ``base``.

    Track B is additive: only ``track_b/``, the root ``README.md`` (which gains
    a pointer section) and ``.gitignore`` (which gains the ignore rules) may
    differ. Anything else means Track A was modified, which is forbidden.
    """
    result = ScanResult()
    out = _git(
        repo_root,
        "diff",
        "--name-only",
        base,
        "--",
        ".",
        ":!track_b",
        ":!README.md",
        ":!.gitignore",
    )
    changed = [line for line in out.splitlines() if line.strip()]
    for path in changed:
        result.add("track-a-modified", path, f"differs from {base}; Track A must not change")
    return result


def full_repo_scan(repo_root: Path, base: str = "main") -> ScanResult:
    """Everything the G8 gate asserts, as one result."""
    combined = ScanResult()
    combined.violations.extend(scan_paths(tracked_paths(repo_root), repo_root).violations)
    combined.violations.extend(check_gitignore(repo_root).violations)
    combined.violations.extend(check_readme_notice(repo_root).violations)
    combined.violations.extend(check_track_a_untouched(repo_root, base).violations)
    return combined
