"""OPTIONAL protein-language-model embeddings. OFF by default, nothing downloaded.

Status in this project: **tried, pre-registered, not adopted** (2026-12-10).
The comparison in ``reports/esm2_preregistration.md`` was run on the leak-free
split (``reports/esm2_results.md``). No variant met the registered criterion
(ΔAUPRC >= +0.033 with a 98.75% paired interval excluding zero, in all four
folds, with a clean control): the embeddings alone are worse than the
handcrafted baseline (E1 0.657, E2 0.694 vs 0.800), and handcrafted + ESM-2
(E3, Δ -0.003) and the rank average (E4, Δ -0.013) are indistinguishable from
it. So ``features.plm.enabled`` stays false, as the registration said it would.

**What that result does and does not cover.** It was measured on *frozen,
mean-pooled* vectors from ``esm2_t12_35M_UR50D``, the smallest checkpoint, last
layer only. It is **not** evidence about larger checkpoints, fine-tuning,
per-residue or CDR-restricted pooling, or attention-derived features -- none of
those was tested. Turning this module on for one of them is a new experiment
and needs its own pre-registration; it is not a retry of the one that ran.

The reasons it was off beforehand, which the result bears out:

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
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from .. import CACHE_DIR, SchemaConfig, load_pipeline_config, load_schema

if TYPE_CHECKING:  # pragma: no cover
    from .matrix import FeatureMatrix

# Download footprints, so a user is told the cost before anything is fetched.
# Sizes are the on-disk safetensors footprint, rounded up.
KNOWN_CHECKPOINTS: dict[str, dict[str, Any]] = {
    "facebook/esm2_t6_8M_UR50D": {"params_m": 8, "download_mb": 32, "dim": 320},
    "facebook/esm2_t12_35M_UR50D": {"params_m": 35, "download_mb": 140, "dim": 480},
    "facebook/esm2_t30_150M_UR50D": {"params_m": 150, "download_mb": 600, "dim": 640},
    "facebook/esm2_t33_650M_UR50D": {"params_m": 650, "download_mb": 2600, "dim": 1280},
}


POOLING_RESIDUES = "residues"
POOLING_ALL = "all_tokens"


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


def weights_cached(checkpoint: str, revision: str | None = None) -> bool:
    """Whether the weights are already in the local HF cache.

    ``revision`` must be the one the download used: probing ``main`` when the
    weights were fetched at a pinned commit reports a miss.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    for filename in ("model.safetensors", "pytorch_model.bin"):
        try:
            hit = try_to_load_from_cache(checkpoint, filename, revision=revision)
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
        weights_already_cached=weights_cached(checkpoint, plm_config.get("revision")),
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


def _cache_path(
    checkpoint: str,
    sequences: Sequence[str],
    revision: str | None = None,
    pooling: str = POOLING_RESIDUES,
    directory: Path | None = None,
) -> Path:
    """Cache file keyed by checkpoint, revision, pooling and the exact sequences.

    Any of the four changing yields a different file, so a cache can never be
    silently reused for a different model commit or a different row set.
    """
    digest = hashlib.sha256()
    for part in (checkpoint, revision or "unpinned", pooling):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    for sequence in sequences:
        digest.update(sequence.encode("ascii", errors="ignore"))
        digest.update(b"\x00")
    directory = directory or (CACHE_DIR / "plm")
    directory.mkdir(parents=True, exist_ok=True)
    safe = checkpoint.replace("/", "__")
    return directory / f"{safe}__{digest.hexdigest()[:16]}.npy"


def array_sha256(array: np.ndarray) -> str:
    """SHA-256 of an array's dtype, shape and bytes (C order)."""
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def metadata_path(cache_file: Path) -> Path:
    return cache_file.with_suffix(".json")


def read_cache(cache_file: Path) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Load a cached embedding and its metadata, verifying the array's digest.

    Returns ``None`` if either file is missing. A digest mismatch raises: a
    cache that no longer matches its own record must not be used quietly.
    """
    meta_file = metadata_path(cache_file)
    if not cache_file.exists() or not meta_file.exists():
        return None
    array = np.load(cache_file)
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    if array_sha256(array) != metadata.get("embedding_sha256"):
        raise RuntimeError(
            f"{cache_file.name}: array digest does not match its metadata; "
            "delete the cache file and re-embed"
        )
    return array, metadata


def _load_model(checkpoint: str, revision: str | None, device: str) -> tuple[Any, Any]:
    """Tokenizer and model at a pinned revision (tests replace this)."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    model = AutoModel.from_pretrained(checkpoint, revision=revision, use_safetensors=True)
    return tokenizer, model.to(device).eval()


def _peak_rss_mb() -> float | None:
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None) or getattr(info, "rss", None)
        return round(peak / 1e6, 1) if peak else None
    except Exception:  # pragma: no cover - psutil optional
        return None


def embed(
    sequences: Sequence[str],
    checkpoint: str | None = None,
    config: dict[str, Any] | None = None,
    acknowledge_download: bool = False,
    batch_size: int | None = None,
    device: str | None = None,
    revision: str | None = None,
    pooling: str | None = None,
    cache_dir: Path | None = None,
    return_metadata: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Mean-pooled per-sequence embeddings. Requires explicit enabling.

    ``pooling="residues"`` (the default) averages over residue tokens only,
    excluding BOS/CLS, EOS and padding. ``"all_tokens"`` keeps the old
    behaviour (BOS/EOS included) for comparison only.

    The model is loaded at the pinned ``revision`` (``features.plm.revision``)
    and nothing is ever truncated: a sequence whose residue-token count does
    not equal its length raises. The result is cached under
    ``track_b/cache/plm/`` (gitignored) next to a metadata JSON recording the
    revision, library versions, device, wall time, peak memory and the array's
    SHA-256 -- the same discipline as G9's raw-data digest.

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
            "This is a recorded decision, not an oversight: see "
            "reports/esm2_results.md. To enable it anyway, set "
            "features.plm.enabled: true and pass acknowledge_download=True.\n\n"
            + plan.render()
        )

    checkpoint = checkpoint or str(plm_config.get("checkpoint"))
    revision = revision or plm_config.get("revision")
    pooling = pooling or str(plm_config.get("pooling", POOLING_RESIDUES))
    if pooling not in (POOLING_RESIDUES, POOLING_ALL):
        raise ValueError(f"unknown pooling {pooling!r}")
    sequences = [str(s) for s in sequences]

    cache_file = _cache_path(checkpoint, sequences, revision, pooling, cache_dir)
    cached = read_cache(cache_file)
    if cached is not None:
        array, metadata = cached
        metadata = {**metadata, "cache_hit": True}
        return (array, metadata) if return_metadata else array

    plan = plan_embedding(len(sequences), checkpoint, config)
    if not plan.weights_already_cached and not acknowledge_download:
        raise DownloadNotAcknowledgedError(
            "Refusing to download model weights without acknowledgement.\n\n"
            + plan.render()
            + "\n\nRerun with acknowledge_download=True once the user has been "
            "told the download size."
        )

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise PLMNotEnabledError(
            "torch/transformers are not installed. Install the optional extra: "
            "pip install -e 'track_b[plm]'"
        ) from exc

    batch_size = int(batch_size or plm_config.get("batch_size", 32))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    tokenizer, model = _load_model(checkpoint, revision, device)

    # Length-sorted batches waste far less compute on padding; the original
    # order is restored afterwards.
    order = np.argsort([len(s) for s in sequences], kind="stable")
    pooled_rows: list[np.ndarray] = [np.empty(0)] * len(sequences)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            batch = [sequences[i] for i in index]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=False,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            special = encoded.pop("special_tokens_mask")
            attention = encoded["attention_mask"]
            residue_mask = attention * (1 - special)
            counts = residue_mask.sum(dim=1).tolist()
            for seq, count in zip(batch, counts):
                if int(count) != len(seq):
                    raise RuntimeError(
                        f"a sequence of length {len(seq)} produced {int(count)} residue "
                        "tokens; refusing to embed a truncated or mis-tokenised sequence"
                    )
            mask = (residue_mask if pooling == POOLING_RESIDUES else attention).unsqueeze(-1).float()
            encoded = {k: v.to(device) for k, v in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            mask = mask.to(device)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            for row, i in zip(pooled.float().cpu().numpy(), index):
                pooled_rows[int(i)] = row.astype(np.float32)

    embeddings = np.vstack(pooled_rows).astype(np.float32)
    seconds = time.perf_counter() - started
    import transformers

    metadata = {
        "checkpoint": checkpoint,
        "revision": revision or "unpinned",
        "pooling": pooling,
        "layer": "last_hidden_state",
        "dtype": "float32",
        "n_sequences": len(sequences),
        "dim": int(embeddings.shape[1]),
        "embedding_sha256": array_sha256(embeddings),
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "batch_size": batch_size,
        "wall_seconds": round(seconds, 2),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if device.startswith("cuda") else None,
        "peak_process_rss_mb": _peak_rss_mb(),
        "cache_hit": False,
        "note": "Embeddings of licensed sequences: gitignored cache only, never commit.",
    }
    # Cache under track_b/cache/, which is gitignored: an embedding of a
    # licensed sequence is derived data and must never be committed.
    np.save(cache_file, embeddings)
    metadata_path(cache_file).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return (embeddings, metadata) if return_metadata else embeddings


def plm_feature_matrix(embeddings: np.ndarray) -> "FeatureMatrix":
    """Wrap embeddings as a one-block (``plm``) feature matrix."""
    from .matrix import FeatureMatrix

    embeddings = np.asarray(embeddings, dtype=np.float32)
    names = [f"plm_{i:03d}" for i in range(embeddings.shape[1])]
    return FeatureMatrix(
        X=embeddings,
        names=names,
        blocks={"plm": (0, embeddings.shape[1])},
        provenance={"plm": "mean-pooled ESM-2 embedding"},
    )


def append_plm_block(matrix: "FeatureMatrix", embeddings: np.ndarray) -> "FeatureMatrix":
    """Handcrafted matrix with the ``plm`` block appended (sparse if either is).

    Re-runs the forbidden-feature assertion on the combined names, so this
    second path into a model is held to the same rule as the first.
    """
    from scipy import sparse

    from .matrix import FeatureMatrix, assert_no_forbidden_features

    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape[0] != matrix.shape[0]:
        raise ValueError(f"row mismatch: matrix {matrix.shape[0]} vs embeddings {embeddings.shape[0]}")
    plm = plm_feature_matrix(embeddings)
    offset = len(matrix.names)
    X = (
        sparse.hstack([matrix.X, sparse.csr_matrix(embeddings)], format="csr")
        if sparse.issparse(matrix.X)
        else np.hstack([np.asarray(matrix.X), embeddings])
    )
    blocks = dict(matrix.blocks)
    blocks["plm"] = (offset, offset + embeddings.shape[1])
    combined = FeatureMatrix(
        X=X,
        names=list(matrix.names) + plm.names,
        blocks=blocks,
        provenance={**matrix.provenance, "plm": plm.provenance["plm"]},
    )
    assert_no_forbidden_features(combined.names)
    return combined
