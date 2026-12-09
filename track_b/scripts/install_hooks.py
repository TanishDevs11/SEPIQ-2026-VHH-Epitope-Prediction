"""Install the Track B licence-protection git pre-commit hook.

Idempotent and additive: if a pre-commit hook already exists (Track A's
.pre-commit-config.yaml installs one), the Track B guard is appended to it
rather than replacing it, so Track A's hooks keep running.

    python scripts/install_hooks.py
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

MARKER = "# >>> sepiq track_b licence guard >>>"
END_MARKER = "# <<< sepiq track_b licence guard <<<"

HOOK_BODY = f"""{MARKER}
# Refuses commits that would leak gated SEPIQ data or a Hugging Face token.
# Installed by track_b/scripts/install_hooks.py. Remove this block to disable
# (do not -- see track_b/CLAUDE.md rule 1).
python "$(git rev-parse --show-toplevel)/track_b/scripts/pre_commit_guard.py" || exit 1
{END_MARKER}
"""


def git_dir() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--git-dir"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    path = Path(out)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> int:
    hooks_dir = git_dir() / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "pre-commit"

    existing = hook_path.read_text(encoding="utf-8") if hook_path.exists() else ""

    if MARKER in existing:
        print(f"Track B guard already installed in {hook_path}")
        return 0

    if existing.strip():
        updated = existing.rstrip("\n") + "\n\n" + HOOK_BODY
        action = "appended to existing"
    else:
        updated = "#!/bin/sh\n" + HOOK_BODY
        action = "created"

    hook_path.write_text(updated, encoding="utf-8")

    # chmod +x matters on POSIX and is harmless on Windows.
    if os.name != "nt":
        mode = hook_path.stat().st_mode
        hook_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"Track B guard {action} hook: {hook_path}")
    print("Verify with: python track_b/scripts/pre_commit_guard.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
