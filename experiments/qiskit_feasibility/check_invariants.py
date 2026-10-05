"""Phase 15E invariant check: protected deployed artifacts must diff-empty
against the pre-experiment main commit. Run at Task 0 and at the end."""

from __future__ import annotations

import subprocess
import sys

BASE_COMMIT = "e0f49fb41d862fcce1dec45e5ef6b0c93b5c5541"

PROTECTED = [
    "submissions/latest.csv",
    "submissions/track_a",
    "src/her2_numbering.py",
    "src/priors.py",
    "data/reference/her2_residue_prior.parquet",
    "data/reference/her2_residue_prior_v2.parquet",
    "data/processed/splits.parquet",
    "data/processed/labels.parquet",
    "models",
]


def main() -> int:
    diff = subprocess.run(
        ["git", "diff", BASE_COMMIT, "--stat", "--"] + PROTECTED,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if diff:
        print("FAIL - protected files changed vs", BASE_COMMIT[:7])
        print(diff)
        return 1
    print(f"OK - all {len(PROTECTED)} protected paths diff-empty vs {BASE_COMMIT[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
