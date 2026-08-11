"""ProtT5 embedding backend for Phase 5 PLM benchmarking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm


MODEL_NAME = "prott5"
MODEL_DISPLAY_NAME = "ProtT5"
DEFAULT_MODEL_ID = "Rostlab/prot_t5_xl_uniref50"
EXPECTED_EMBEDDING_DIMENSION = 1024
_RARE_AA_PATTERN = re.compile(r"[UZOB]")


@dataclass
class ProtT5Backend:
    """Loaded ProtT5 tokenizer/model pair."""

    tokenizer: object
    model: object
    device: str
    model_id: str = DEFAULT_MODEL_ID
    precision: str = "float32"


def model_name() -> str:
    """Return the stable registry name for this backend."""

    return MODEL_NAME


def embedding_dimension() -> int:
    """Return the expected per-sequence embedding dimension."""

    return EXPECTED_EMBEDDING_DIMENSION


def available() -> bool:
    """Return whether required Python packages import successfully."""

    try:
        import sentencepiece  # noqa: F401
        import torch  # noqa: F401
        from transformers import T5EncoderModel, T5Tokenizer  # noqa: F401
    except Exception:
        return False
    return True


def dependency_error() -> str | None:
    """Return a human-readable dependency error, if any."""

    for module_name in ("torch", "sentencepiece"):
        try:
            __import__(module_name)
        except Exception as exc:
            return f"{module_name} unavailable: {type(exc).__name__}: {exc}"
    try:
        from transformers import T5EncoderModel, T5Tokenizer  # noqa: F401
    except Exception as exc:
        return f"transformers unavailable: {type(exc).__name__}: {exc}"
    return None


def load_model(
    *,
    device: str = "cpu",
    precision: str = "float32",
    model_id: str = DEFAULT_MODEL_ID,
    local_files_only: bool = False,
) -> ProtT5Backend:
    """Load ProtT5 from Hugging Face Transformers."""

    try:
        import torch
        from transformers import T5EncoderModel, T5Tokenizer
    except Exception as exc:
        raise RuntimeError(f"ProtT5 dependencies are unavailable: {exc}") from exc

    resolved_device = _resolve_device(device, torch)
    tokenizer = T5Tokenizer.from_pretrained(
        model_id,
        do_lower_case=False,
        local_files_only=local_files_only,
    )
    model = T5EncoderModel.from_pretrained(model_id, local_files_only=local_files_only)
    model.eval()
    model.to(resolved_device)
    if precision == "float16" and resolved_device.startswith("cuda"):
        model.half()
    return ProtT5Backend(
        tokenizer=tokenizer,
        model=model,
        device=resolved_device,
        model_id=model_id,
        precision=precision,
    )


def generate_embeddings(
    sequences: Iterable[str],
    model: ProtT5Backend | None = None,
    *,
    batch_size: int = 8,
    device: str = "cpu",
    precision: str = "float32",
    model_id: str = DEFAULT_MODEL_ID,
    local_files_only: bool = False,
    show_progress: bool = True,
) -> NDArray[np.float32]:
    """Generate deterministic per-sequence mean-pooled ProtT5 embeddings."""

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"ProtT5 requires torch: {exc}") from exc

    backend = model or load_model(
        device=device,
        precision=precision,
        model_id=model_id,
        local_files_only=local_files_only,
    )
    sequence_list = [_tokenize_sequence(sequence) for sequence in sequences]
    outputs: list[np.ndarray] = []
    iterator = range(0, len(sequence_list), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="ProtT5 embeddings", unit="batch")

    with torch.no_grad():
        for start in iterator:
            batch = sequence_list[start : start + batch_size]
            encoded = backend.tokenizer(
                batch,
                add_special_tokens=True,
                padding=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(backend.device) for key, value in encoded.items()}
            result = backend.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )
            mask = encoded["attention_mask"].unsqueeze(-1).bool()
            pooled = _mean_pool(result.last_hidden_state, mask)
            outputs.append(pooled.detach().cpu().numpy().astype(np.float32))

    if not outputs:
        return np.empty((0, EXPECTED_EMBEDDING_DIMENSION), dtype=np.float32)
    return np.vstack(outputs).astype(np.float32, copy=False)


def _tokenize_sequence(sequence: str) -> str:
    normalized = _RARE_AA_PATTERN.sub("X", str(sequence).strip().upper())
    return " ".join(normalized)


def _resolve_device(device: str, torch_module: object) -> str:
    if device == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if device == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA was requested for ProtT5 but is not available.")
    return device


def _mean_pool(token_embeddings: object, mask: object) -> object:
    masked = token_embeddings * mask
    lengths = mask.sum(dim=1).clamp(min=1)
    return masked.sum(dim=1) / lengths
