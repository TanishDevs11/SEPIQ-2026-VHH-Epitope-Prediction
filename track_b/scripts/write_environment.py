"""Write pinned library versions to ``reports/environment.txt`` (``make env``).

The same function G9 calls, so the file is identical whichever wrote it.

    python scripts/write_environment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

TRACK_B_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK_B_ROOT / "src"))

from sepiq_b import REPORT_DIR, load_pipeline_config  # noqa: E402
from sepiq_b.reproducibility import write_environment  # noqa: E402


def main() -> int:
    settings = load_pipeline_config().get("gates", {}).get("g9_reproducibility", {})
    requirements = (TRACK_B_ROOT / str(settings.get("pinned_requirements", "../requirements.txt"))).resolve()
    path = REPORT_DIR / "environment.txt"
    table = write_environment(path, requirements)
    mismatched = [name for name, row in table.items() if row["state"] == "MISMATCH"]
    print(f"wrote {path.name}: {len(table)} packages, {len(mismatched)} pin mismatch(es) {mismatched or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
