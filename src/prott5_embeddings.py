"""Phase 5 ProtT5 embedding backend stub.

This module establishes the common PLM backend interface without downloading
weights or running inference.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from numpy.typing import NDArray


MODEL_NAME = "prott5"
MODEL_DISPLAY_NAME = "ProtT5"
EXPECTED_EMBEDDING_DIMENSION = 1024
_WEIGHTS_MESSAGE = (
    "ProtT5 weights are not installed for Phase 5 infrastructure. "
    "Install and configure model weights in a later phase before loading the "
    "model or generating embeddings."
)


def model_name() -> str:
    """Return the stable registry name for this backend."""

    return MODEL_NAME


def embedding_dimension() -> int:
    """Return the expected per-sequence embedding dimension."""

    return EXPECTED_EMBEDDING_DIMENSION


def available() -> bool:
    """Return whether this backend can currently run inference."""

    return False


def load_model(*, device: str = "cpu", precision: str = "float32") -> object:
    """Fail clearly until ProtT5 weights are installed.

    Args:
        device: Intended future inference device.
        precision: Intended future inference precision.

    Raises:
        RuntimeError: Always raised in Phase 5.
    """

    raise RuntimeError(_WEIGHTS_MESSAGE)


def generate_embeddings(
    sequences: Iterable[str],
    model: object | None = None,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    precision: str = "float32",
) -> NDArray[np.float32]:
    """Fail clearly until ProtT5 inference is implemented.

    Args:
        sequences: Amino acid sequences to embed in a future phase.
        model: Future loaded backend model.
        batch_size: Future inference batch size.
        device: Intended future inference device.
        precision: Intended future inference precision.

    Raises:
        RuntimeError: Always raised in Phase 5.
    """

    raise RuntimeError(_WEIGHTS_MESSAGE)
