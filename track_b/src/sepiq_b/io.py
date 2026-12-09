"""Load the corpus, from either the MOCK generator or the gated HF dataset.

Two guarantees shape this module:

**The source is never ambiguous.** Everything returns a :class:`Dataset`, which
carries ``source`` (``"mock"`` or ``"hf"``) and ``is_mock``. Every report and
every log line derives its ``MOCK`` tag from that field rather than from a
caller remembering to pass a flag, so a mock number cannot be written down as
if it were real (CLAUDE.md rule 5).

**Memory discipline on the real file.** ``AVIDa-hHER2.csv`` is 499 MB of mostly
string columns; a naive ``read_csv`` materialises several GB because every
repeated cluster name and label becomes its own Python object. It is converted
once to Parquet in chunks, with the low-cardinality columns written as
dictionary-encoded categoricals, and read from Parquet thereafter
(CLAUDE.md rule 9).

The HF token is read only from the environment or the ``huggingface-cli``
cache, and is never printed, logged, or interpolated into a message
(CLAUDE.md rule 3).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from . import (
    DATA_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SchemaConfig,
    load_pipeline_config,
    load_schema,
)

HF_DATASET_ID = "sepiq-2026/SEPIQ-2026-training-data-Track-B"

MOCK_DIR = DATA_DIR / "mock"
MOCK_TABLE = MOCK_DIR / "mock_corpus.parquet"
MOCK_METADATA = MOCK_DIR / "mock_metadata.json"

INTERIM_DIR = DATA_DIR / "interim"

# The one-time conversion of the real corpus. Both files are gitignored with
# the rest of track_b/data/, which is load-bearing (CLAUDE.md rule 1).
#
# Two Parquet files rather than one, because the two access patterns are
# genuinely different: the full table is 1.84M rows and is read for schema,
# label and leakage checks, while every model only ever sees the 19,367 rows
# with a binary label. Writing the small one once means the modelling path
# never pays for loading the other 99% (~1.8M rows) just to filter them out.
REAL_PARQUET = PROCESSED_DIR / "avida_hher2.parquet"
LABELED_PARQUET = PROCESSED_DIR / "labeled.parquet"
PROCESSED_METADATA = PROCESSED_DIR / "processed_metadata.json"

VALID_SOURCES = ("mock", "hf")


class DataSourceError(RuntimeError):
    """A data source could not be used, with a message meant for a human.

    Raised instead of letting a traceback escape, because the most likely
    cause by far is "HF access has not been approved yet", which is a status
    to report rather than a bug to debug.
    """


@dataclass
class Dataset:
    """A loaded corpus plus the provenance needed to interpret its numbers."""

    frame: pd.DataFrame
    source: str
    data_hash: str
    schema: SchemaConfig
    files: dict[str, str] = field(default_factory=dict)
    generation_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_mock(self) -> bool:
        return self.source == "mock"

    @property
    def tag(self) -> str:
        """``"MOCK"`` or ``"REAL"`` -- the string reports must print."""
        return "MOCK" if self.is_mock else "REAL"

    def __len__(self) -> int:
        return len(self.frame)

    def provenance(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "tag": self.tag,
            "data_hash": self.data_hash,
            "n_rows": len(self.frame),
            "n_columns": int(self.frame.shape[1]),
            "files": self.files,
            "generation_metadata": self.generation_metadata,
        }


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Streaming SHA-256, so a 499 MB file does not land in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_hash(frame: pd.DataFrame) -> str:
    """Content hash of a DataFrame, stable across row order and dtype noise.

    Used by the gate runner to decide whether a recorded PASS is still fresh
    for the data in hand. ``hash_pandas_object`` is per-row, so summing the
    sorted digest makes the result independent of row order; the column names
    are folded in so adding a column changes the hash.
    """
    digest = hashlib.sha256()
    digest.update(",".join(map(str, frame.columns)).encode("utf-8"))
    # .to_numpy() can hand back a read-only view of pandas-owned memory, so
    # sort a copy rather than mutating it in place.
    row_hashes = np.sort(pd.util.hash_pandas_object(frame, index=False).to_numpy())
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Token handling
# ---------------------------------------------------------------------------


def hf_token_present() -> bool:
    """True if a token is reachable, WITHOUT returning or logging it.

    Checks the environment first, then the ``huggingface-cli login`` cache.
    The token value never leaves this function.
    """
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        if os.environ.get(name):
            return True
    try:  # pragma: no cover - depends on local login state
        from huggingface_hub import get_token

        return bool(get_token())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# MOCK source
# ---------------------------------------------------------------------------


def load_mock(schema: SchemaConfig | None = None) -> Dataset:
    schema = schema or load_schema()
    if not MOCK_TABLE.exists():
        raise DataSourceError(
            f"No mock corpus at {MOCK_TABLE}.\n"
            "Generate it first:  python scripts/make_mock_data.py   (or: make mock)"
        )
    frame = pd.read_parquet(MOCK_TABLE)
    metadata: dict[str, Any] = {}
    if MOCK_METADATA.exists():
        metadata = json.loads(MOCK_METADATA.read_text(encoding="utf-8"))
    return Dataset(
        frame=frame,
        source="mock",
        data_hash=frame_hash(frame),
        schema=schema,
        files={MOCK_TABLE.name: metadata.get("table_sha256", "")},
        generation_metadata=metadata,
    )


# ---------------------------------------------------------------------------
# HF source
# ---------------------------------------------------------------------------


_GATED_HINTS = ("gated", "401", "403", "awaiting", "access", "authoriz", "authoris")


def _is_access_problem(error: BaseException) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    return any(hint in text for hint in _GATED_HINTS)


ACCESS_MESSAGE = (
    "Hugging Face access to the SEPIQ Track B dataset is not available yet.\n"
    "\n"
    "  dataset: " + HF_DATASET_ID + "\n"
    "\n"
    "What to check, in order:\n"
    "  1. Is a read token exported?   export HF_TOKEN=hf_...   (never commit it)\n"
    "  2. Is the access request approved? https://huggingface.co/settings/gated-repos\n"
    "     -> Access Requests. A request in 'awaiting review' cannot download.\n"
    "  3. Have you accepted the dataset's terms on its page while logged in?\n"
    "\n"
    "Everything except the real-data stages runs today:\n"
    "  make mock && python scripts/run_gates.py --data-source mock"
)


def download_raw_files(
    schema: SchemaConfig | None = None,
    dest: Path | None = None,
    files: list[str] | None = None,
) -> dict[str, Path]:
    """Download the gated dataset's files into ``track_b/data/raw/``.

    Raises :class:`DataSourceError` with :data:`ACCESS_MESSAGE` on any
    gated/401/403 condition rather than surfacing a traceback -- "not approved
    yet" is the expected state, not a crash.
    """
    schema = schema or load_schema()
    dest = dest or RAW_DIR
    dest.mkdir(parents=True, exist_ok=True)
    wanted = files or [schema.main_table_name, schema.read_counts_name, "README.md"]

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise DataSourceError(
            "huggingface_hub is not installed in this environment; "
            "install the repo's pinned requirements.txt."
        ) from exc

    if not hf_token_present():
        raise DataSourceError(
            "No Hugging Face token found.\n\n" + ACCESS_MESSAGE
        )

    downloaded: dict[str, Path] = {}
    for name in wanted:
        try:
            path = hf_hub_download(
                repo_id=HF_DATASET_ID,
                filename=name,
                repo_type="dataset",
                local_dir=str(dest),
            )
        except Exception as exc:
            if _is_access_problem(exc):
                raise DataSourceError(ACCESS_MESSAGE) from None
            raise DataSourceError(
                f"Download of {name!r} failed: {type(exc).__name__}. "
                "This does not look like an access problem; rerun with "
                "HF_HUB_VERBOSITY=debug for detail."
            ) from None
        downloaded[name] = Path(path)
    return downloaded


def _categorical_columns(schema: SchemaConfig) -> list[str]:
    """Low-cardinality columns worth dictionary-encoding in Parquet.

    These four carry a handful of distinct values across 1.8M rows, so
    categorical dtype is the difference between ~1 GB of Python strings and a
    few MB.
    """
    return [
        schema.column("label"),
        schema.column("cluster"),
        schema.column("binary_label"),
        schema.column("cluster_size"),
    ]


def csv_to_parquet(
    csv_path: Path,
    parquet_path: Path | None = None,
    schema: SchemaConfig | None = None,
    chunk_rows: int | None = None,
) -> Path:
    """Stream a large CSV into a single Parquet file, chunk by chunk.

    Never holds more than ``chunk_rows`` rows in memory. The Arrow schema is
    fixed from the first chunk so later chunks cannot silently change a
    column's type (a real risk: a column that is all-integer in chunk 1 and has
    one empty cell in chunk 7 would otherwise flip to float mid-file).
    """
    schema = schema or load_schema()
    config = load_pipeline_config()
    chunk_rows = chunk_rows or int(config["training"]["csv_chunk_rows"])
    parquet_path = parquet_path or REAL_PARQUET
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    import pyarrow as pa
    import pyarrow.parquet as pq

    categoricals = set(_categorical_columns(schema))
    writer: Any = None
    arrow_schema: Any = None
    n_rows = 0

    try:
        reader: Iterator[pd.DataFrame] = pd.read_csv(
            csv_path, chunksize=chunk_rows, low_memory=False
        )
        for chunk in reader:
            for column in chunk.columns:
                if column in categoricals:
                    chunk[column] = chunk[column].astype("category")
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                arrow_schema = table.schema
                writer = pq.ParquetWriter(parquet_path, arrow_schema, compression="zstd")
            else:
                table = table.cast(arrow_schema)
            writer.write_table(table)
            n_rows += len(chunk)
    finally:
        if writer is not None:
            writer.close()

    if n_rows == 0:
        raise DataSourceError(f"{csv_path} produced zero rows; it may be truncated.")
    return parquet_path


def write_labeled_parquet(
    frame: pd.DataFrame,
    schema: SchemaConfig | None = None,
    path: Path | None = None,
) -> tuple[Path, int]:
    """Write the supervised subset -- rows with ``binary_label`` in {0, 1}.

    The card assigns ``binary_label`` to ``Yes``/``Not`` only and calls the
    rest "pending", so this subset *is* the supervised corpus; everything a
    model trains on comes from here. Selecting on ``binary_label`` rather than
    on ``label`` is deliberate: it is the column whose own definition draws the
    line, so the file cannot drift from the card's definition of "labelled".

    Returns ``(path, n_rows)``.
    """
    schema = schema or load_schema()
    path = path or LABELED_PARQUET
    path.parent.mkdir(parents=True, exist_ok=True)

    binary_column = schema.column("binary_label")
    values = pd.to_numeric(frame[binary_column], errors="coerce")
    mask = values.isin([0, 1])
    subset = frame.loc[mask].copy()
    subset[binary_column] = values.loc[mask].astype("int8")
    subset.to_parquet(path, index=False, compression="zstd")
    return path, int(len(subset))


def write_processed_metadata(
    raw_csv: Path,
    raw_sha256: str,
    n_rows: int,
    n_labeled_rows: int,
    columns: list[str],
    schema: SchemaConfig | None = None,
    path: Path | None = None,
) -> Path:
    """Record what the Parquet files were built from.

    The raw CSV's SHA-256 goes in here so that a later run can tell whether
    the Parquet cache still corresponds to the file the organisers published,
    rather than trusting a filename and a modification time. G9's
    reproducibility check reads it.
    """
    schema = schema or load_schema()
    path = path or PROCESSED_METADATA
    path.parent.mkdir(parents=True, exist_ok=True)
    import datetime as _dt

    payload = {
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "hf",
        "dataset_id": HF_DATASET_ID,
        "raw_file": raw_csv.name,
        "raw_sha256": raw_sha256,
        "n_rows": int(n_rows),
        "n_labeled_rows": int(n_labeled_rows),
        "n_columns": len(columns),
        "columns": list(columns),
        "full_parquet": REAL_PARQUET.name,
        "labeled_parquet": LABELED_PARQUET.name,
        "categorical_columns": _categorical_columns(schema),
        "schema_headers_read_date": schema.headers_read_date,
        "note": (
            "Derived from the gated SEPIQ Track B dataset. Row-level data: "
            "never commit, never redistribute (CLAUDE.md rule 1)."
        ),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_hf(
    schema: SchemaConfig | None = None,
    rebuild_parquet: bool = False,
    nrows: int | None = None,
) -> Dataset:
    """Load the real corpus, downloading and converting it if needed.

    ``nrows`` reads only the first N rows of the Parquet file, for a quick
    schema check without the full 1.8M-row load.
    """
    schema = schema or load_schema()
    raw_csv = RAW_DIR / schema.main_table_name

    if not raw_csv.exists():
        downloaded = download_raw_files(schema)
        raw_csv = downloaded.get(schema.main_table_name, raw_csv)
        if not raw_csv.exists():
            raise DataSourceError(ACCESS_MESSAGE)

    built_now = rebuild_parquet or not REAL_PARQUET.exists()
    if built_now:
        csv_to_parquet(raw_csv, REAL_PARQUET, schema=schema)

    if nrows is not None:
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(REAL_PARQUET)
        batch = next(parquet_file.iter_batches(batch_size=nrows))
        frame = batch.to_pandas()
    else:
        frame = pd.read_parquet(REAL_PARQUET)

    # Hash the raw CSV, not the Parquet: the CSV is the organisers' artifact
    # and its digest is what G9 records for reproducibility.
    raw_digest = sha256_file(raw_csv)

    # Derive the supervised subset and the metadata whenever the full Parquet
    # was just built, or whenever either is missing -- so a cache from before
    # these two existed is completed rather than silently skipped.
    if built_now or not LABELED_PARQUET.exists() or not PROCESSED_METADATA.exists():
        if nrows is not None:
            full = pd.read_parquet(REAL_PARQUET)
        else:
            full = frame
        _, n_labeled = write_labeled_parquet(full, schema=schema)
        write_processed_metadata(
            raw_csv=raw_csv,
            raw_sha256=raw_digest,
            n_rows=len(full),
            n_labeled_rows=n_labeled,
            columns=list(full.columns),
            schema=schema,
        )

    return Dataset(
        frame=frame,
        source="hf",
        data_hash=raw_digest,
        schema=schema,
        files={schema.main_table_name: raw_digest},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def load_dataset(
    source: str = "mock",
    schema: SchemaConfig | None = None,
    **kwargs: Any,
) -> Dataset:
    """Load from ``"mock"`` or ``"hf"``. The one function every script calls."""
    if source not in VALID_SOURCES:
        raise ValueError(f"source must be one of {VALID_SOURCES}, got {source!r}")
    schema = schema or load_schema()
    if source == "mock":
        return load_mock(schema)
    return load_hf(schema, **kwargs)
