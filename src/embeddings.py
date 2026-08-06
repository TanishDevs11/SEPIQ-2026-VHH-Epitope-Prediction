"""Phase 3 embedding framework and cache utilities.

This module defines the public interface that Phase 4 will use for protein
language model embeddings. Phase 3 intentionally does not download model
weights or run inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


CURRENT_PROJECT_PHASE = 5
_PLM_UNAVAILABLE_MESSAGE = (
    "Protein language model weights are not installed in Phase 5. "
    "No downloads or inference are performed by this infrastructure layer."
)

_SUPPORTED_MODELS: dict[str, dict[str, int | str]] = {
    "esm2": {
        "name": "esm2",
        "embedding_dimension": 1280,
        "status": "weights_not_installed",
        "phase": 5,
    },
    "prott5": {
        "name": "prott5",
        "embedding_dimension": 1024,
        "status": "weights_not_installed",
        "phase": 5,
    },
    "antiberty": {
        "name": "antiberty",
        "embedding_dimension": 512,
        "status": "weights_not_installed",
        "phase": 5,
    },
}


def available_embedding_models() -> list[dict[str, int | str]]:
    """Return metadata for embedding models registered for Phase 5.

    The returned records are copies of module-level metadata so callers can
    inspect or serialize them without mutating the source definitions.

    Returns:
        A list of dictionaries containing ``name``, ``embedding_dimension``,
        ``status``, and ``phase`` for each supported embedding model.
    """

    return [dict(model_metadata) for model_metadata in _SUPPORTED_MODELS.values()]


def load_embedding_model(model_name: str, device: str = "cpu") -> dict[str, Any]:
    """Return Phase 5 metadata for a supported embedding model.

    No model weights are downloaded and no inference backend is initialized.
    The ``device`` argument is accepted to keep the public API stable for the
    later inference phase.

    Args:
        model_name: Supported model identifier. Valid values are ``"esm2"``,
            ``"prott5"``, and ``"antiberty"``.
        device: Intended runtime device for future inference, such as
            ``"cpu"`` or ``"cuda"``.

    Returns:
        Metadata describing the requested model and its Phase 4 status.

    Raises:
        TypeError: If ``model_name`` or ``device`` is not a string.
        ValueError: If ``model_name`` is not supported.
    """

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")
    if not isinstance(device, str):
        raise TypeError("device must be a string.")

    normalized_name = model_name.strip().lower()
    if normalized_name not in _SUPPORTED_MODELS:
        supported = ", ".join(sorted(_SUPPORTED_MODELS))
        raise ValueError(
            f"Unsupported embedding model '{model_name}'. "
            f"Supported models: {supported}."
        )

    metadata = dict(_SUPPORTED_MODELS[normalized_name])
    metadata["device"] = device
    return metadata


def embed_sequences(
    sequences: Iterable[str],
    model: Any,
    batch_size: int = 32,
) -> NDArray[np.float64]:
    """Embed protein sequences with a Phase 4 protein language model.

    This function is intentionally a public stub in Phase 3. It documents the
    expected call signature and fails before any inference can occur.

    Args:
        sequences: Amino acid sequences to embed.
        model: Loaded model object or model metadata returned by
            :func:`load_embedding_model`.
        batch_size: Number of sequences per future inference batch.

    Raises:
        RuntimeError: Always raised in Phase 5 with the required inference
            deferral message.
    """

    raise RuntimeError(_PLM_UNAVAILABLE_MESSAGE)


def save_embeddings(
    embeddings: ArrayLike,
    output_path: str | Path,
    overwrite: bool = False,
) -> Path:
    """Save embeddings to a NumPy ``.npy`` cache file.

    Args:
        embeddings: Array-like embedding matrix or tensor to cache.
        output_path: Destination ``.npy`` file path.
        overwrite: Whether to replace an existing file. Existing files are
            protected by default.

    Returns:
        The resolved output path used for the cache file.

    Raises:
        FileExistsError: If ``output_path`` exists and ``overwrite`` is
            ``False``.
        IsADirectoryError: If ``output_path`` points to a directory.
        ValueError: If ``output_path`` is empty.
        OSError: If the parent directory is missing or the file cannot be
            written.
    """

    path = _normalize_embedding_path(output_path)
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"Embedding output path is a directory: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Embedding cache already exists: {path}. "
            "Pass overwrite=True to replace it."
        )
    if not path.parent.exists():
        raise OSError(f"Embedding output directory does not exist: {path.parent}")

    np.save(path, np.asarray(embeddings))
    return path


def load_cached_embeddings(embedding_path: str | Path) -> NDArray[Any]:
    """Load embeddings from a NumPy ``.npy`` cache file.

    Args:
        embedding_path: Path to a cached ``.npy`` embedding array.

    Returns:
        The cached embedding array.

    Raises:
        FileNotFoundError: If the cache file does not exist.
        IsADirectoryError: If ``embedding_path`` points to a directory.
        ValueError: If the file does not use the ``.npy`` extension or cannot
            be read as a NumPy array.
    """

    path = _normalize_embedding_path(embedding_path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding cache not found: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Embedding cache path is a directory: {path}")
    if path.suffix != ".npy":
        raise ValueError(f"Embedding cache must be a .npy file: {path}")

    try:
        return np.load(path, allow_pickle=False)
    except ValueError as exc:
        raise ValueError(f"Could not load embedding cache as a NumPy array: {path}") from exc
    except OSError as exc:
        raise OSError(f"Could not read embedding cache: {path}") from exc


def _normalize_embedding_path(path: str | Path) -> Path:
    """Validate and normalize an embedding cache path."""

    if isinstance(path, str) and not path.strip():
        raise ValueError("Embedding path must not be empty.")
    if not isinstance(path, (str, Path)):
        raise TypeError("Embedding path must be a string or pathlib.Path.")
    return Path(path)


def main() -> None:
    """Print Phase 5 embedding framework status."""

    print("Supported embedding models")
    for model_metadata in available_embedding_models():
        print(
            "- {name}: dimension={embedding_dimension}, status={status}, phase={phase}".format(
                **model_metadata
            )
        )
    print(f"Current project phase: {CURRENT_PROJECT_PHASE}")
    print("Cache utilities available")


if __name__ == "__main__":
    main()
