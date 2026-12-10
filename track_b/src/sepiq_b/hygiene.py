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
2. ``sepiq_b.gates.g8_hygiene`` -- the G8 gate, which scans the *tracked* set,
   the working tree's ignore rules and the names in git history.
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

# Every secret shape the scan refuses. `hf_oauth_...` is the Hugging Face OAuth
# access-token shape (the underscore after `oauth` stops TOKEN_PATTERN matching
# it); `oauth-...` is the generic OAuth-token shape the manual push checks
# grepped for. None of these patterns matches its own source text.
TOKEN_PATTERNS = (
    TOKEN_PATTERN,
    re.compile(r"hf_oauth_[A-Za-z0-9]{20,}"),
    re.compile(r"oauth-[A-Za-z0-9_\-]{20,}"),
)

# A run of this many canonical amino-acid letters is "sequence-shaped". VHH
# sequences in the corpus are 100-199 aa, so 30 catches any real sequence (or a
# CDR-spanning fragment of one) while staying clear of ordinary upper-case
# prose and identifiers.
MIN_SEQUENCE_RUN = 30
SEQUENCE_RUN_PATTERN = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{%d,}" % MIN_SEQUENCE_RUN)

# Tracked files that contain sequence-shaped runs ON PURPOSE. Each entry is a
# synthetic fixture, not dataset content, and says where its sequences come
# from. Adding a file here is a licence decision: write the source next to it.
SEQUENCE_ALLOWLIST: dict[str, str] = {
    # Mock-corpus generator: a public VHH framework consensus (the FR1 and
    # FR3 segments of a textbook camelid VHH) with random CDRs. Synthetic by
    # design; see its module docstring.
    "track_b/scripts/make_mock_data.py": "synthetic mock-corpus framework consensus",
    # Feature unit tests: the same public framework consensus and toy
    # strings such as the 20-letter alphabet; no dataset sequence.
    "track_b/tests/test_features.py": "synthetic feature-test fixtures",
}

# Directory whose tracked contents must contain NO sequence-shaped run at all:
# reports are aggregate-only (CLAUDE.md rule 1), so there is no allowlist here.
REPORTS_PREFIX = "track_b/reports/"

# Probe paths that `.gitignore` must actually ignore (not merely list).
GITIGNORE_PROBES = (
    "track_b/data/raw/probe.csv",
    "track_b/data/processed/probe.parquet",
    "track_b/artifacts/probe.pkl",
    "track_b/cache/probe.npy",
)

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
    offsets = [m.start() for p in TOKEN_PATTERNS if (m := p.search(text))]
    return min(offsets) if offsets else None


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

    **What ``base`` proves.** Against ``main`` this was a real check while
    Track B lived on a branch; once Track B is merged it compares ``main``
    with itself and passes trivially. The G8 gate therefore passes a recorded
    baseline SHA (the last commit before Track B existed, in
    ``configs/pipeline.yaml``), which keeps the guarantee meaningful: Track A
    is byte-identical to its pre-Track-B state.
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


def check_gitignore_effective(repo_root: Path) -> ScanResult:
    """Assert the ignore rules actually ignore data paths, and nothing under
    them is tracked anyway.

    :func:`check_gitignore` only proves the lines are present. A later
    negation (``!track_b/data/x``) or a typo elsewhere could still let data
    through, and ``git add -f`` bypasses ignores entirely, so both are checked.
    """
    result = ScanResult()
    for probe in GITIGNORE_PROBES:
        completed = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", probe],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            result.add("gitignore-ineffective", probe, "is not ignored by .gitignore")
    ignored_dirs = [entry.rstrip("/") for entry in REQUIRED_GITIGNORE_ENTRIES]
    out = _git(repo_root, "ls-files", "--", *ignored_dirs)
    for line in out.splitlines():
        if line.strip():
            result.add("tracked-in-ignored-dir", line.strip(), "tracked despite .gitignore (git add -f?)")
    return result


def scan_sequence_runs(
    paths: list[Path],
    repo_root: Path,
    allowlist: dict[str, str] | None = None,
) -> tuple[ScanResult, list[str]]:
    """Find sequence-shaped runs in tracked text files.

    Returns ``(violations, runs)``: a violation for every file outside the
    allowlist that contains a run, plus every run found in *any* file
    (allowlisted ones included) so a caller holding the real corpus can check
    exact membership: an allowlist exempts a file from the shape rule, never
    a real dataset sequence. A file under ``track_b/reports/`` gets no
    exemption. The violation text names the file and count, never the run.
    """
    allowlist = SEQUENCE_ALLOWLIST if allowlist is None else allowlist
    result = ScanResult()
    runs: list[str] = []
    for path in paths:
        absolute = path if path.is_absolute() else repo_root / path
        try:
            rel_posix = str(absolute.relative_to(repo_root)).replace("\\", "/")
        except ValueError:
            rel_posix = str(path).replace("\\", "/")
        if not absolute.is_file() or not _is_text_candidate(absolute):
            continue
        if absolute.stat().st_size > MAX_TRACKED_BYTES:
            continue
        try:
            text = absolute.read_text(encoding="utf-8", errors="ignore")
        except OSError:  # pragma: no cover - unreadable file
            continue
        found = SEQUENCE_RUN_PATTERN.findall(text)
        if not found:
            continue
        runs.extend(found)
        exempt = rel_posix in allowlist and not rel_posix.startswith(REPORTS_PREFIX)
        if not exempt:
            result.add(
                "sequence-shaped",
                rel_posix,
                f"{len(found)} run(s) of >= {MIN_SEQUENCE_RUN} amino-acid letters; "
                "reports must be aggregate-only and fixtures must be allowlisted",
            )
    return result, runs


def history_data_paths(repo_root: Path, prefix: str = "track_b") -> list[str]:
    """Data-shaped paths under ``prefix`` that were EVER committed, on any ref.

    Removing a file from the tree does not remove it from history, and this
    remote is public, so a past commit of real data is still a licence breach.
    Names only: no blob is read.
    """
    out = _git(repo_root, "log", "--all", "--name-only", "--format=", "--", prefix)
    seen: set[str] = set()
    for line in out.splitlines():
        name = line.strip()
        if not name or name in seen:
            continue
        seen.add(name)
    ignored = tuple(entry for entry in REQUIRED_GITIGNORE_ENTRIES)
    return sorted(
        name
        for name in seen
        if name.lower().endswith(FORBIDDEN_SUFFIXES) or name.startswith(ignored)
    )


def full_repo_scan(repo_root: Path, base: str = "main") -> ScanResult:
    """Every rule the G8 gate asserts, as one result (no corpus needed).

    Pass ``base`` = the recorded pre-Track-B baseline SHA for a meaningful
    Track A check; see :func:`check_track_a_untouched`.
    """
    combined = ScanResult()
    combined.violations.extend(scan_paths(tracked_paths(repo_root, "."), repo_root).violations)
    combined.violations.extend(check_gitignore(repo_root).violations)
    combined.violations.extend(check_gitignore_effective(repo_root).violations)
    combined.violations.extend(check_readme_notice(repo_root).violations)
    combined.violations.extend(check_track_a_untouched(repo_root, base).violations)
    combined.violations.extend(scan_sequence_runs(tracked_paths(repo_root), repo_root)[0].violations)
    for name in history_data_paths(repo_root):
        combined.add("history-data", name, "data-shaped path committed in git history")
    return combined
