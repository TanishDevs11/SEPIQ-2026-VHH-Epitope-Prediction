"""AntiBERTy embedding backend for Phase 5 PLM benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm


MODEL_NAME = "antiberty"
MODEL_DISPLAY_NAME = "AntiBERTy"
EXPECTED_EMBEDDING_DIMENSION = 512


@dataclass
class AntiBERTyBackend:
    """Loaded AntiBERTy runner."""

    runner: object
    device: str = "cpu"
    precision: str = "float32"


def model_name() -> str:
    """Return the stable registry name for this backend."""

    return MODEL_NAME


def embedding_dimension() -> int:
    """Return the expected per-sequence embedding dimension."""

    return EXPECTED_EMBEDDING_DIMENSION


def available() -> bool:
    """Return whether the optional AntiBERTy package imports successfully."""

    try:
        import antiberty  # noqa: F401
    except Exception:
        return False
    return True


def dependency_error() -> str | None:
    """Return a human-readable dependency error, if any."""

    try:
        import antiberty  # noqa: F401
    except Exception as exc:
        return f"antiberty unavailable: {type(exc).__name__}: {exc}"
    return None


def load_model(*, device: str = "cpu", precision: str = "float32") -> AntiBERTyBackend:
    """Load AntiBERTy when the optional package is installed."""

    try:
        from antiberty import AntiBERTyRunner
    except Exception as exc:
        raise RuntimeError(
            "AntiBERTy is optional and is not available in this environment. "
            "Install the antiberty package to enable this backend."
        ) from exc

    runner = AntiBERTyRunner()
    return AntiBERTyBackend(runner=runner, device=device, precision=precision)


def generate_embeddings(
    sequences: Iterable[str],
    model: AntiBERTyBackend | None = None,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    precision: str = "float32",
    show_progress: bool = True,
) -> NDArray[np.float32]:
    """Generate per-sequence AntiBERTy embeddings by mean-pooling residues."""

    backend = model or load_model(device=device, precision=precision)
    sequence_list = [str(sequence).strip().upper() for sequence in sequences]
    outputs: list[np.ndarray] = []
    iterator = range(0, len(sequence_list), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="AntiBERTy embeddings", unit="batch")

    for start in iterator:
        batch = sequence_list[start : start + batch_size]
        embeddings = backend.runner.embed(batch)
        for embedding in embeddings:
            array = np.asarray(embedding, dtype=np.float32)
            if array.ndim == 2:
                array = array.mean(axis=0)
            outputs.append(array.astype(np.float32, copy=False))

    if not outputs:
        return np.empty((0, EXPECTED_EMBEDDING_DIMENSION), dtype=np.float32)
    return np.vstack(outputs).astype(np.float32, copy=False)
