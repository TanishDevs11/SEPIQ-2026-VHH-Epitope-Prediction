"""Read-only cache infrastructure for future PLM embeddings.

Phase 5 defines paths, metadata, version checks, overwrite protection, lookup,
and hash verification. It does not generate or write embedding arrays.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUPPORTED_EMBEDDING_EXTENSIONS = (".parquet", ".npy")
METADATA_EXTENSION = ".metadata.json"
DEFAULT_CACHE_VERSION = "phase5-plm-cache-v1"


@dataclass(frozen=True)
class CacheEntry:
    """Resolved cache artifact paths for one model/dataset pair."""

    model_name: str
    dataset_id: str
    embedding_path: Path
    metadata_path: Path
    exists: bool
    metadata_exists: bool


class EmbeddingCache:
    """Manage future PLM embedding cache locations and metadata validation."""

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

    def embedding_path(
        self,
        model_name: str,
        dataset_id: str,
        *,
        extension: str = ".npy",
    ) -> Path:
        """Return the expected embedding cache path."""

        self._validate_extension(extension)
        filename = f"{self._sanitize(model_name)}__{self._sanitize(dataset_id)}{extension}"
        return self.cache_dir / filename

    def metadata_path(self, model_name: str, dataset_id: str) -> Path:
        """Return the expected metadata sidecar path."""

        filename = (
            f"{self._sanitize(model_name)}__{self._sanitize(dataset_id)}"
            f"{METADATA_EXTENSION}"
        )
        return self.cache_dir / filename

    def lookup(
        self,
        model_name: str,
        dataset_id: str,
        *,
        extension: str = ".npy",
    ) -> CacheEntry:
        """Return cache paths and existence flags without loading arrays."""

        embedding_path = self.embedding_path(
            model_name,
            dataset_id,
            extension=extension,
        )
        metadata_path = self.metadata_path(model_name, dataset_id)
        return CacheEntry(
            model_name=model_name,
            dataset_id=dataset_id,
            embedding_path=embedding_path,
            metadata_path=metadata_path,
            exists=embedding_path.exists(),
            metadata_exists=metadata_path.exists(),
        )

    def load_metadata(self, model_name: str, dataset_id: str) -> dict[str, Any]:
        """Load a metadata sidecar file."""

        metadata_path = self.metadata_path(model_name, dataset_id)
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
        dataset_id: str,
        embedding_dimension: int,
        embedding_path: str | Path,
        source_rows: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build metadata for a future embedding artifact."""

        path = Path(embedding_path)
        metadata: dict[str, Any] = {
            "cache_version": self.version,
            "model_name": model_name,
            "dataset_id": dataset_id,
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
        dataset_id: str | None = None,
        embedding_dimension: int | None = None,
    ) -> None:
        """Validate cache version and optional model/dataset/dimension fields."""

        found_version = metadata.get("cache_version")
        if found_version != self.version:
            raise ValueError(
                f"Embedding cache version mismatch: expected {self.version}, "
                f"found {found_version}."
            )
        expected = {
            "model_name": model_name,
            "dataset_id": dataset_id,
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
        allowed = [character if character.isalnum() or character in "-_" else "_" for character in value.strip()]
        return "".join(allowed).lower()
