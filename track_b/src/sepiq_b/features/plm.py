"""OPTIONAL protein-language-model embeddings. OFF by default, nothing downloaded.

Status in this project: **deliberately not used.** Two independent reasons, both
recorded so this is a decision rather than an omission.

1. **Prior evidence against it.** Track A's Phase 6 already ran this comparison
   on the real corpus: ESM-2 150M embeddings benchmarked against the handcrafted
   Phase 4 baseline with a noise-aware sign test found *no consistent
   mean-level win*, and led to a DEFER recommendation on domain-adaptive
   pretraining (see the root README's Phase 6 entry and `../reports/phase6/`).
   Re-running a smaller checkpoint on the same corpus is unlikely to overturn
   that.
2. **The modelling plan says stop early.** Stage 1 (handcrafted + hashed k-mers
   + CDR features into LightGBM) is cheap and strong; the plan is to stop at
   the first stage that is good enough rather than over-build.

So this module is a **tested plug-in point**, not dead code. It implements the
cost discipline the modelling plan requires, and if the evidence ever changes,
turning it on is a config edit:

    features:
      plm:
        enabled: true

Three rules it enforces, which are the reason it exists rather than an ad-hoc
script:

* **Nothing is downloaded without reporting the size first.**
  :func:`describe_checkpoint` returns the download footprint, and
  :func:`embed` refuses to run unless ``acknowledge_download=True`` or the
  weights are already cached.
* **Cluster representatives first.** 1.84M sequences at ~3 ms each is over an
  hour on CPU for the smallest checkpoint. :func:`select_representatives`
  picks one clone per 93%-identity cluster plus a stratified sample, which is
  what the plan requires before any full-corpus run.
* **Embeddings of real sequences are cached under ``track_b/cache/``**, which
  is gitignored. An embedding of a licensed sequence is derived data and must
  never be committed (CLAUDE.md rule 1).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .. import CACHE_DIR, SchemaConfig, load_pipeline_config, load_schema

# Download footprints, so a user is told the cost before anything is fetched.
# Sizes are the on-disk safetensors footprint, rounded up.
KNOWN_CHECKPOINTS: dict[str, dict[str, Any]] = {
    "facebook/esm2_t6_8M_UR50D": {"params_m": 8, "download_mb": 32, "dim": 320},
    "facebook/esm2_t12_35M_UR50D": {"params_m": 35, "download_mb": 140, "dim": 480},
    "facebook/esm2_t30_150M_UR50D": {"params_m": 150, "download_mb": 600, "dim": 640},
    "facebook/esm2_t33_650M_UR50D": {"params_m": 650, "download_mb": 2600, "dim": 1280},
}


class PLMNotEnabledError(RuntimeError):
    """Embeddings were requested while ``features.plm.enabled`` is false."""


class DownloadNotAcknowledgedError(RuntimeError):
    """A model download would have happened without the size being reported."""


@dataclass
class EmbeddingPlan:
    """What an embedding run would cost, before any of it is spent."""

    checkpoint: str
    n_sequences: int
    download_mb: int
    embedding_dim: int
    estimated_seconds: float
    estimated_cache_mb: float
    weights_already_cached: bool

    def render(self) -> str:
        lines = [
            f"PLM embedding plan: {self.checkpoint}",
            f"  sequences to embed : {self.n_sequences:,}",
            f"  embedding dim      : {self.embedding_dim}",
            f"  model download     : "
            + ("already cached (0 MB)" if self.weights_already_cached else f"{self.download_mb} MB"),
            f"  estimated runtime  : {self.estimated_seconds / 60:.1f} min (CPU)",
            f"  embedding cache    : {self.estimated_cache_mb:.1f} MB"
            " under track_b/cache/ (gitignored)",
        ]
        return "\n".join(lines)


def describe_checkpoint(checkpoint: str) -> dict[str, Any]:
    """Size and dimension of a checkpoint, without contacting the network.

    An unknown checkpoint returns conservative placeholders flagged
    ``"known": False`` rather than guessing a small number -- understating a
    download is exactly the failure this function prevents.
    """
    if checkpoint in KNOWN_CHECKPOINTS:
        return {"known": True, "checkpoint": checkpoint, **KNOWN_CHECKPOINTS[checkpoint]}
    return {
        "known": False,
        "checkpoint": checkpoint,
        "params_m": None,
        "download_mb": None,
        "dim": None,
        "note": (
            "unknown checkpoint; its size has NOT been verified. Report the "
            "real download size to the user before fetching it."
        ),
    }


def weights_cached(checkpoint: str) -> bool:
    """Whether the weights are already in the local HF cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    for filename in ("model.safetensors", "pytorch_model.bin"):
        try:
            hit = try_to_load_from_cache(checkpoint, filename)
        except Exception:
            hit = None
        if isinstance(hit, str):
            return True
    return False


def plan_embedding(
    n_sequences: int,
    checkpoint: str | None = None,
    config: dict[str, Any] | None = None,
) -> EmbeddingPlan:
    """Cost estimate for an embedding run. Call this BEFORE :func:`embed`."""
    config = config or load_pipeline_config()
    plm_config = config.get("features", {}).get("plm", {})
    checkpoint = checkpoint or str(plm_config.get("checkpoint", "facebook/esm2_t12_35M_UR50D"))
    info = describe_checkpoint(checkpoint)

    dim = int(info["dim"] or 480)
    download_mb = int(info["download_mb"] or plm_config.get("approx_download_mb", 0) or 0)
    # ~3 ms per sequence per 35M params on a laptop CPU, scaled linearly in
    # parameter count. A rough number clearly labelled as rough beats no number.
    per_sequence_ms = 3.0 * (float(info["params_m"] or 35) / 35.0)

    return EmbeddingPlan(
        checkpoint=checkpoint,
        n_sequences=n_sequences,
        download_mb=download_mb,
        embedding_dim=dim,
        estimated_seconds=n_sequences * per_sequence_ms / 1000.0,
        estimated_cache_mb=n_sequences * dim * 4 / 1e6,
        weights_already_cached=weights_cached(checkpoint),
    )


def select_representatives(
    frame: pd.DataFrame,
    schema: SchemaConfig | None = None,
    sample_per_label: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Positional indices of one clone per cluster, plus a stratified sample.

    The representative is the cluster's **longest** sequence rather than a
    random member: the longest is the least likely to be a truncated read, and
    picking deterministically keeps the selection reproducible.
    """
    schema = schema or load_schema()
    cluster_column = schema.column("cluster")
    sequence_column = schema.column("sequence")
    label_column = schema.column("label")

    working = frame.reset_index(drop=True)
    lengths = working[sequence_column].astype(str).str.len()
    order = lengths.sort_values(ascending=False, kind="mergesort").index
    representatives = (
        working.loc[order].groupby(cluster_column, observed=True).head(1).index.to_numpy()
    )

    rng = np.random.default_rng(seed)
    extra: list[np.ndarray] = []
    if label_column in working.columns:
        for _, group in working.groupby(label_column, observed=True):
            indices = group.index.to_numpy()
            take = min(sample_per_label, len(indices))
            extra.append(rng.choice(indices, size=take, replace=False))

    combined = np.unique(np.concatenate([representatives, *extra]) if extra else representatives)
    return combined.astype(int)


def _cache_path(checkpoint: str, sequences: Sequence[str]) -> Path:
    """Cache file keyed by checkpoint and the exact sequence set."""
    digest = hashlib.sha256()
    digest.update(checkpoint.encode("utf-8"))
    for sequence in sequences:
        digest.update(sequence.encode("ascii", errors="ignore"))
        digest.update(b"\x00")
    directory = CACHE_DIR / "plm"
    directory.mkdir(parents=True, exist_ok=True)
    safe = checkpoint.replace("/", "__")
    return directory / f"{safe}__{digest.hexdigest()[:16]}.npy"


def embed(
    sequences: Sequence[str],
    checkpoint: str | None = None,
    config: dict[str, Any] | None = None,
    acknowledge_download: bool = False,
    batch_size: int | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Mean-pooled per-sequence embeddings. Requires explicit enabling.

    Raises
    ------
    PLMNotEnabledError
        If ``features.plm.enabled`` is false in the config.
    DownloadNotAcknowledgedError
        If the weights are not already cached and ``acknowledge_download`` is
        false -- the guard that implements "do not download any model without
        telling me its size first".
    """
    config = config or load_pipeline_config()
    plm_config = config.get("features", {}).get("plm", {})
    if not plm_config.get("enabled", False):
        plan = plan_embedding(len(sequences), checkpoint, config)
        raise PLMNotEnabledError(
            "Protein-LM embeddings are disabled (features.plm.enabled: false).\n"
            "This is a recorded decision, not an oversight: Track A's Phase 6 "
            "found no consistent win for ESM-2 over handcrafted features on "
            "this corpus. To enable it anyway, set features.plm.enabled: true "
            "and pass acknowledge_download=True.\n\n" + plan.render()
        )

    checkpoint = checkpoint or str(plm_config.get("checkpoint"))
    plan = plan_embedding(len(sequences), checkpoint, config)
    if not plan.weights_already_cached and not acknowledge_download:
        raise DownloadNotAcknowledgedError(
            "Refusing to download model weights without acknowledgement.\n\n"
            + plan.render()
            + "\n\nRerun with acknowledge_download=True once the user has been "
            "told the download size."
        )

    cache_file = _cache_path(checkpoint, sequences)
    if cache_file.exists():
        return np.load(cache_file)

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise PLMNotEnabledError(
            "torch/transformers are not installed. Install the optional extra: "
            "pip install -e 'track_b[plm]'"
        ) from exc

    batch_size = int(batch_size or plm_config.get("batch_size", 32))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint).to(device).eval()

    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = [str(s) for s in sequences[start : start + batch_size]]
            encoded = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            # Mean-pool over real tokens only: padding would otherwise drag
            # every short sequence's embedding toward zero.
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            outputs.append(pooled.cpu().numpy().astype(np.float32))

    embeddings = np.vstack(outputs)
    # Cache under track_b/cache/, which is gitignored: an embedding of a
    # licensed sequence is derived data and must never be committed.
    np.save(cache_file, embeddings)
    return embeddings
