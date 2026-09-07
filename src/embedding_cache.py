"""Cache infrastructure for PLM embeddings, including Phase 5B writes.

Phase 5A defined paths, hash-keyed lookup, and provenance validation without
writing embedding arrays. Phase 5B is the inference phase that drives writes
through this same API (``save_embeddings`` / ``save_metadata``); the
hash-keying and provenance contract established in Phase 5A is unchanged.

Per README.md P1 (compute discipline): cache entries are keyed by sequence
content hash, never by row index or position, so a re-sorted or regenerated
dataframe still finds its cached embedding. Every entry carries a provenance
record (model name, checkpoint hash, pooling scheme, generation date) so an
uncatalogued cache does not become unusable within weeks. Embedding arrays
are stored float16 by default (``DEFAULT_CACHE_DTYPE``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SUPPORTED_EMBEDDING_EXTENSIONS = (".parquet", ".npy")
METADATA_EXTENSION = ".metadata.json"
MANIFEST_EXTENSION = ".manifest.json"
DEFAULT_CACHE_VERSION = "phase5-plm-cache-v1"
DEFAULT_CACHE_DTYPE = "float16"
REQUIRED_PROVENANCE_FIELDS = (
    "model_name",
    "checkpoint_hash",
    "pooling",
    "generated_date",
    "dtype",
)


@dataclass(frozen=True)
class CacheEntry:
    """Resolved cache artifact paths for one model's embedding cache."""

    model_name: str
    embedding_path: Path
    metadata_path: Path
    manifest_path: Path
    exists: bool
    metadata_exists: bool
    manifest_exists: bool


class EmbeddingCache:
    """Manage future PLM embedding cache locations, hashing, and provenance."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        version: str = DEFAULT_CACHE_VERSION,
        create: bool = True,
    ) -> None:
        if not str(cache_dir).strip():
            raise ValueError("cache_dir must not be empty.")
        self.cache_dir = Path(cache_dir)
        self.version = version
        if create:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sequence_hash(sequence: str) -> str:
        """Return the content-addressed cache key for one sequence.

        Hash-keyed on the normalized sequence string so cache entries survive
        dataframe re-sorts, re-splits, or regenerated row ordering; row
        position is never part of the key (README.md P1).
        """
        if not isinstance(sequence, str) or not sequence.strip():
            raise ValueError("sequence must be a non-empty string.")
        normalized = sequence.strip().upper()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def embedding_path(
        self,
        model_name: str,
        *,
        extension: str = ".npy",
    ) -> Path:
        """Return the expected embedding cache path for a model."""

        self._validate_extension(extension)
        filename = f"{self._sanitize(model_name)}{extension}"
        return self.cache_dir / filename

    def metadata_path(self, model_name: str) -> Path:
        """Return the expected provenance metadata sidecar path."""

        return self.cache_dir / f"{self._sanitize(model_name)}{METADATA_EXTENSION}"

    def manifest_path(self, model_name: str) -> Path:
        """Return the expected sequence-hash-to-row-index manifest path."""

        return self.cache_dir / f"{self._sanitize(model_name)}{MANIFEST_EXTENSION}"

    def lookup(
        self,
        model_name: str,
        *,
        extension: str = ".npy",
    ) -> CacheEntry:
        """Return cache paths and existence flags without loading arrays."""

        embedding_path = self.embedding_path(model_name, extension=extension)
        metadata_path = self.metadata_path(model_name)
        manifest_path = self.manifest_path(model_name)
        return CacheEntry(
            model_name=model_name,
            embedding_path=embedding_path,
            metadata_path=metadata_path,
            manifest_path=manifest_path,
            exists=embedding_path.exists(),
            metadata_exists=metadata_path.exists(),
            manifest_exists=manifest_path.exists(),
        )

    def load_manifest(self, model_name: str) -> dict[str, int]:
        """Load the sequence-hash -> row-index manifest for a model's cache."""

        manifest_path = self.manifest_path(model_name)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Embedding manifest not found: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid embedding manifest JSON: {manifest_path}") from exc
        return {str(key): int(value) for key, value in manifest.items()}

    def resolve_row_indices(
        self,
        model_name: str,
        sequences: Iterable[str],
    ) -> dict[str, int | None]:
        """Map each input sequence to its cached row index via content hash.

        Returns ``None`` for sequences absent from the manifest rather than
        guessing a position - callers must not assume row order matches the
        embedding array.
        """

        manifest = self.load_manifest(model_name)
        return {
            sequence: manifest.get(self.sequence_hash(sequence))
            for sequence in sequences
        }

    def save_embeddings(
        self,
        model_name: str,
        embeddings: Any,
        sequences: Iterable[str],
        *,
        overwrite: bool = False,
        extension: str = ".npy",
        dtype: str = DEFAULT_CACHE_DTYPE,
    ) -> Path:
        """Write an embedding array and its sequence-hash manifest.

        ``sequences`` must be row-aligned with ``embeddings`` at write time
        only; every future read goes through ``resolve_row_indices`` (content
        hash), never this row order, so a duplicate sequence collapses to a
        single manifest entry (identical content, identical embedding).
        """

        self._validate_extension(extension)
        sequence_list = list(sequences)
        array = np.asarray(embeddings, dtype=dtype)
        if array.ndim != 2:
            raise ValueError(f"Embeddings must be 2D, found shape {array.shape}.")
        if array.shape[0] != len(sequence_list):
            raise ValueError(
                f"{array.shape[0]} embedding rows do not match {len(sequence_list)} sequences."
            )

        embedding_path = self.embedding_path(model_name, extension=extension)
        manifest_path = self.manifest_path(model_name)
        self.check_overwrite_allowed(embedding_path, overwrite=overwrite)
        self.check_overwrite_allowed(manifest_path, overwrite=overwrite)

        embedding_path.parent.mkdir(parents=True, exist_ok=True)
        if extension == ".npy":
            np.save(embedding_path, array)
        else:
            import pandas as pd

            pd.DataFrame(array).to_parquet(embedding_path, index=False)

        manifest = {
            self.sequence_hash(sequence): row_index
            for row_index, sequence in enumerate(sequence_list)
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return embedding_path

    def save_metadata(
        self,
        model_name: str,
        metadata: dict[str, Any],
        *,
        overwrite: bool = False,
    ) -> Path:
        """Write a provenance metadata sidecar, enforcing required fields first."""

        self.validate_metadata(metadata, model_name=model_name)
        metadata_path = self.metadata_path(model_name)
        self.check_overwrite_allowed(metadata_path, overwrite=overwrite)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata_path

    def load_metadata(self, model_name: str) -> dict[str, Any]:
        """Load a provenance metadata sidecar file."""

        metadata_path = self.metadata_path(model_name)
        if not metadata_path.exists():
            raise FileNotFoundError(f"Embedding metadata not found: {metadata_path}")
        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid embedding metadata JSON: {metadata_path}") from exc

    def build_metadata(
        self,
        *,
        model_name: str,
        checkpoint_hash: str,
        pooling: str,
        embedding_dimension: int,
        embedding_path: str | Path,
        dtype: str = DEFAULT_CACHE_DTYPE,
        source_rows: int | None = None,
        generated_date: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a provenance record for a future embedding artifact.

        Required provenance fields (README.md P1): model name, checkpoint
        hash, pooling scheme, and generation date, plus dtype/version so a
        stale or mismatched cache entry is caught before use rather than
        silently trusted.
        """

        path = Path(embedding_path)
        metadata: dict[str, Any] = {
            "cache_version": self.version,
            "model_name": model_name,
            "checkpoint_hash": checkpoint_hash,
            "pooling": pooling,
            "dtype": dtype,
            "generated_date": generated_date or date.today().isoformat(),
            "embedding_dimension": embedding_dimension,
            "embedding_path": str(path),
            "embedding_sha256": self.file_sha256(path) if path.exists() else None,
            "source_rows": source_rows,
        }
        if extra:
            metadata.update(extra)
        return metadata

    def validate_metadata(
        self,
        metadata: dict[str, Any],
        *,
        model_name: str | None = None,
        checkpoint_hash: str | None = None,
        pooling: str | None = None,
        embedding_dimension: int | None = None,
    ) -> None:
        """Validate cache version, required provenance fields, and optional match."""

        found_version = metadata.get("cache_version")
        if found_version != self.version:
            raise ValueError(
                f"Embedding cache version mismatch: expected {self.version}, "
                f"found {found_version}."
            )

        missing = [field for field in REQUIRED_PROVENANCE_FIELDS if not metadata.get(field)]
        if missing:
            raise ValueError(
                f"Embedding metadata is missing required provenance field(s): "
                f"{', '.join(missing)}."
            )

        expected = {
            "model_name": model_name,
            "checkpoint_hash": checkpoint_hash,
            "pooling": pooling,
            "embedding_dimension": embedding_dimension,
        }
        for key, value in expected.items():
            if value is not None and metadata.get(key) != value:
                raise ValueError(
                    f"Embedding metadata mismatch for {key}: expected {value}, "
                    f"found {metadata.get(key)}."
                )

    def check_overwrite_allowed(self, path: str | Path, *, overwrite: bool = False) -> None:
        """Raise if an existing cache artifact would be overwritten."""

        cache_path = Path(path)
        if cache_path.exists() and not overwrite:
            raise FileExistsError(
                f"Embedding cache already exists: {cache_path}. "
                "Pass overwrite=True in the future writer to replace it."
            )

    def verify_hash(self, path: str | Path, expected_sha256: str) -> bool:
        """Return whether a file's SHA-256 digest matches the expected value."""

        return self.file_sha256(path) == expected_sha256

    @staticmethod
    def file_sha256(path: str | Path) -> str:
        """Compute the SHA-256 digest for a cache artifact."""

        cache_path = Path(path)
        if not cache_path.exists():
            raise FileNotFoundError(f"Cache artifact not found: {cache_path}")
        digest = hashlib.sha256()
        with cache_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _validate_extension(extension: str) -> None:
        if extension not in SUPPORTED_EMBEDDING_EXTENSIONS:
            supported = ", ".join(SUPPORTED_EMBEDDING_EXTENSIONS)
            raise ValueError(f"Unsupported embedding extension '{extension}'. Use {supported}.")

    @staticmethod
    def _sanitize(value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Cache keys must be non-empty strings.")
        allowed = [
            character if character.isalnum() or character in "-_" else "_"
            for character in value.strip()
        ]
        return "".join(allowed).lower()
