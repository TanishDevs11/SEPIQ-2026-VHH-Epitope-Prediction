"""Download the gated SEPIQ Track B corpus into ``track_b/data/raw/``.

This is what ``make data`` runs. The Makefile target has pointed here since
step 1; the script itself was missing, so ``make data`` failed. The download
logic already lived in ``io.py::download_raw_files`` -- this is the CLI over
it, plus verification.

    python scripts/download_data.py              # download, then verify
    python scripts/download_data.py --verify-only
    python scripts/download_data.py --checksums   # write CHECKSUMS.sha256

Hard rules this script obeys (``CLAUDE.md`` 1 and 3):

* **The token is never read, printed, logged or written here.** Presence is
  checked through ``io.hf_token_present()``, which returns a bool and lets the
  value go out of scope. ``huggingface_hub`` resolves the token itself from
  ``HF_TOKEN`` or the ``hf auth login`` cache. Never pass a token on a command
  line -- it lands in your shell history.
* **Nothing downloaded here may be committed.** ``track_b/data/`` is
  gitignored, and the pre-commit hook refuses data files under ``track_b/``
  regardless. This script does not touch git.
* Only aggregate facts are printed: file names, byte sizes, digests. No row,
  no sequence.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepiq_b import RAW_DIR, load_schema  # noqa: E402
from sepiq_b.io import (  # noqa: E402
    ACCESS_MESSAGE,
    HF_DATASET_ID,
    DataSourceError,
    download_raw_files,
    hf_token_present,
    sha256_file,
)

CHECKSUM_FILE = "CHECKSUMS.sha256"


def human(n_bytes: int) -> str:
    value = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:,.1f} {unit}"
        value /= 1024
    return f"{value:,.1f} GB"


def remote_sizes(names: list[str]) -> dict[str, int]:
    """Byte size of each file on the hub, so local files can be checked.

    Returns an empty mapping rather than raising if the hub cannot be reached:
    a failed cross-check is worth reporting, not worth aborting a verify over.
    """
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(HF_DATASET_ID, files_metadata=True)
    except Exception:
        return {}
    return {
        sibling.rfilename: int(sibling.size)
        for sibling in (info.siblings or [])
        if sibling.rfilename in names and getattr(sibling, "size", None)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="do not download; check what is already in data/raw/",
    )
    parser.add_argument(
        "--checksums",
        action="store_true",
        help=f"compute SHA-256 per file and write data/raw/{CHECKSUM_FILE}",
    )
    args = parser.parse_args()

    schema = load_schema()
    wanted = [schema.main_table_name, schema.read_counts_name, "README.md"]

    print(f"\nTrack B data - {HF_DATASET_ID}")
    print(f"  destination: {RAW_DIR}  (gitignored; never commit it)")
    # Presence only. The value is not retrieved, so it cannot be leaked by a
    # traceback or a log line from this process.
    print(f"  token: {'set' if hf_token_present() else 'NOT set'}")
    print("-" * 72)

    if not args.verify_only:
        try:
            download_raw_files(schema=schema)
        except DataSourceError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            return 3
        except KeyboardInterrupt:
            print(
                "\ninterrupted. Re-run to resume: hf_hub_download continues "
                "from the partial file rather than starting over.",
                file=sys.stderr,
            )
            return 130

    missing = [name for name in wanted if not (RAW_DIR / name).is_file()]
    if missing:
        print(f"  MISSING: {', '.join(missing)}", file=sys.stderr)
        if args.verify_only:
            print(
                "\nRun without --verify-only to download.\n\n" + ACCESS_MESSAGE,
                file=sys.stderr,
            )
        return 4

    sizes = remote_sizes(wanted)
    total = 0
    mismatched: list[str] = []
    digests: dict[str, str] = {}
    for name in wanted:
        path = RAW_DIR / name
        local = path.stat().st_size
        total += local
        note = ""
        if name in sizes:
            if sizes[name] == local:
                note = "  == remote"
            else:
                note = f"  != remote ({human(sizes[name])})"
                mismatched.append(name)
        elif sizes:
            note = "  (no remote size)"
        print(f"  {name:28s} {human(local):>12s}{note}")
        if args.checksums:
            digests[name] = sha256_file(path)

    print("-" * 72)
    print(f"  {len(wanted)} file(s), {human(total)}")
    if not sizes:
        print("  NOTE: remote sizes unavailable, so sizes were not cross-checked.")

    if args.checksums:
        lines = [f"{digests[name]}  {name}" for name in wanted]
        (RAW_DIR / CHECKSUM_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
        for name in wanted:
            print(f"  sha256  {name:28s} {digests[name]}")
        print(f"  wrote {RAW_DIR / CHECKSUM_FILE}")

    if mismatched:
        print(
            f"\n  SIZE MISMATCH on {', '.join(mismatched)}. The local copy is "
            "truncated or stale; delete it and re-run rather than using it.",
            file=sys.stderr,
        )
        return 5

    print(
        "\n  Next: python scripts/run_gates.py --data-source hf\n"
        "  (the first real-data run converts the CSV to Parquet under "
        "data/processed/, which is also gitignored)\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
