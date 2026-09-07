"""ESM-2 embedding backend for Phase 5 PLM benchmarking.

Model tiering (README.md P1): the 150M checkpoint is mandatory for sweeps
and ablations; the 650M checkpoint is reserved for the final selected
configuration only. ``DEFAULT_MODEL_ID`` therefore points at the 150M
checkpoint - callers that need the 650M "final config" checkpoint must pass
``model_id=FINAL_MODEL_ID`` explicitly, never by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm


MODEL_NAME = "esm2"
MODEL_DISPLAY_NAME = "ESM-2"
DEFAULT_MODEL_ID = "facebook/esm2_t30_150M_UR50D"
FINAL_MODEL_ID = "facebook/esm2_t33_650M_UR50D"
EXPECTED_EMBEDDING_DIMENSION = 640
FINAL_EMBEDDING_DIMENSION = 1280


@dataclass
class ESM2Backend:
    """Loaded ESM-2 tokenizer/model pair."""

    tokenizer: object
    model: object
    device: str
    model_id: str = DEFAULT_MODEL_ID
    precision: str = "float32"


def model_name() -> str:
    """Return the stable registry name for this backend."""

    return MODEL_NAME


def embedding_dimension(model_id: str = DEFAULT_MODEL_ID) -> int:
    """Return the expected per-sequence embedding dimension for one checkpoint."""

    if model_id == FINAL_MODEL_ID:
        return FINAL_EMBEDDING_DIMENSION
    return EXPECTED_EMBEDDING_DIMENSION


def available() -> bool:
    """Return whether required Python packages import successfully."""

    try:
        import torch  # noqa: F401
        from transformers import AutoModel, AutoTokenizer  # noqa: F401
    except Exception:
        return False
    return True


def dependency_error() -> str | None:
    """Return a human-readable dependency error, if any."""

    try:
        import torch  # noqa: F401
    except Exception as exc:
        return f"torch unavailable: {type(exc).__name__}: {exc}"
    try:
        from transformers import AutoModel, AutoTokenizer  # noqa: F401
    except Exception as exc:
        return f"transformers unavailable: {type(exc).__name__}: {exc}"
    return None


def load_model(
    *,
    device: str = "cpu",
    precision: str = "float32",
    model_id: str = DEFAULT_MODEL_ID,
    local_files_only: bool = False,
) -> ESM2Backend:
    """Load ESM-2 from Hugging Face Transformers."""

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(f"ESM-2 dependencies are unavailable: {exc}") from exc

    resolved_device = _resolve_device(device, torch)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    model = AutoModel.from_pretrained(model_id, local_files_only=local_files_only)
    model.eval()
    model.to(resolved_device)
    if precision == "float16" and resolved_device.startswith("cuda"):
        model.half()
    return ESM2Backend(
        tokenizer=tokenizer,
        model=model,
        device=resolved_device,
        model_id=model_id,
        precision=precision,
    )


def generate_embeddings(
    sequences: Iterable[str],
    model: ESM2Backend | None = None,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    precision: str = "float32",
    model_id: str = DEFAULT_MODEL_ID,
    local_files_only: bool = False,
    show_progress: bool = True,
) -> NDArray[np.float32]:
    """Generate deterministic per-sequence mean-pooled ESM-2 embeddings."""

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"ESM-2 requires torch: {exc}") from exc

    backend = model or load_model(
        device=device,
        precision=precision,
        model_id=model_id,
        local_files_only=local_files_only,
    )
    sequence_list = [str(sequence).strip().upper() for sequence in sequences]
    outputs: list[np.ndarray] = []
    iterator = range(0, len(sequence_list), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="ESM-2 embeddings", unit="batch")

    with torch.no_grad():
        for start in iterator:
            batch = sequence_list[start : start + batch_size]
            encoded = backend.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            encoded = {key: value.to(backend.device) for key, value in encoded.items()}
            result = backend.model(**encoded)
            token_embeddings = result.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).bool()
            special_mask = _special_token_mask(encoded["input_ids"], backend.tokenizer)
            mask = mask & ~special_mask.unsqueeze(-1)
            pooled = _mean_pool(token_embeddings, mask)
            outputs.append(pooled.detach().cpu().numpy().astype(np.float32))

    if not outputs:
        return np.empty((0, EXPECTED_EMBEDDING_DIMENSION), dtype=np.float32)
    return np.vstack(outputs).astype(np.float32, copy=False)


def _resolve_device(device: str, torch_module: object) -> str:
    if device == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if device == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA was requested for ESM-2 but is not available.")
    return device


def _special_token_mask(input_ids: object, tokenizer: object) -> object:
    import torch

    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in (
        getattr(tokenizer, "cls_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "sep_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
    ):
        if token_id is not None:
            mask |= input_ids.eq(token_id)
    return mask


def _mean_pool(token_embeddings: object, mask: object) -> object:
    masked = token_embeddings * mask
    lengths = mask.sum(dim=1).clamp(min=1)
    return masked.sum(dim=1) / lengths
