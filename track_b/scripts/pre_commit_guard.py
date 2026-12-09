"""Pre-commit guard: refuse any commit that would leak gated data or a token.

Installed by ``make hooks`` (see track_b/Makefile), which appends it to
``.git/hooks/pre-commit``. It is deliberately NOT added to the repository's
root ``.pre-commit-config.yaml``: that file belongs to Track A and Track B must
not modify it (CLAUDE.md rule 6). If you ever run ``pre-commit install``, the
framework overwrites ``.git/hooks/pre-commit`` and this guard is lost -- rerun
``make hooks`` afterwards, and note that the G8 gate checks the same rules, so
a lost hook is caught before a submission is built.

Scans only the *staged* set, so it is fast enough to run on every commit.

Exit code 0 = clean, 1 = at least one violation (commit refused).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "track_b" / "src"))

from sepiq_b.hygiene import scan_paths, staged_paths  # noqa: E402


def main() -> int:
    paths = staged_paths(REPO_ROOT)
    result = scan_paths(paths, REPO_ROOT)
    if result.ok:
        print(f"track_b pre-commit guard: {len(paths)} staged file(s) clean.")
        return 0

    print("track_b pre-commit guard: COMMIT REFUSED", file=sys.stderr)
    print("", file=sys.stderr)
    for violation in result.violations:
        print(f"  {violation}", file=sys.stderr)
    print("", file=sys.stderr)
    print(
        "The SEPIQ Track B dataset licence forbids redistributing the data or\n"
        "substantial subsets of it. Unstage the offending files (`git restore\n"
        "--staged <path>`) and keep them under track_b/data|artifacts|cache,\n"
        "which are gitignored. If a token was matched, rotate it now.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
