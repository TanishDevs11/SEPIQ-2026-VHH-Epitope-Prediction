"""Phase 5 protein language model embedding orchestration.

Phase 5B is the inference phase promised by Phase 5A's scaffold
(``src/embedding_cache.py``): it generates real embeddings for the frozen
labeled dataset and validates each backend on a small subset. It does not
embed the full 1.84M-sequence Tier 3 corpus - only the labeled set (README.md
P2's "all Tier 1 clones at full resolution" scope) - and it never runs a
hyperparameter sweep against the 650M-class ESM-2 checkpoint (README.md P1
model tiering; see ``src/esm2_embeddings.py``).

Pooling (README.md P1 / feature-inventory precedent): every embedding this
module produces is CDR3 mean-pool concatenated with whole-sequence mean-pool,
never whole-sequence pooling alone. CDR3 spans come from the Phase 4 ANARCI/
IMGT numbering cache (``data/interim/anarci_numbering_cache.parquet``); a
sequence without a resolved CDR3 falls back to using its whole sequence as
the CDR3 arm too (a degraded-but-consistent embedding, not a crash), and the
fallback count is recorded in cache metadata so it stays visible.

No torch/transformers/antiberty import happens at module import time -
every heavy dependency is imported lazily inside the function that needs it,
so ``import src.embeddings`` succeeds even when none of those packages are
installed. A backend whose dependency is missing raises or is reported as
"unavailable" - it never produces a placeholder/zero embedding that a
benchmark could mistake for a real result.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as metadata
import json
import platform
import random
import threading
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from src import features as feature_engineering
from src.clustering import ID_COLUMN, SEQUENCE_COLUMN
from src.embedding_cache import EmbeddingCache


CURRENT_PROJECT_PHASE = 5
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "phase5_embeddings.yaml"
DEFAULT_CACHE_ROOT = REPO_ROOT / "data" / "processed" / "embeddings"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "phase5"
DEFAULT_LABELS_PATH = REPO_ROOT / "data" / "processed" / "labels.parquet"
DEFAULT_SEED = 42
CDR3_NUMBERING_CACHE_PATH = REPO_ROOT / "data" / "interim" / "anarci_numbering_cache.parquet"
PHASE5B_FASTA_PATH = REPO_ROOT / "data" / "interim" / "labeled_sequences_stripped.fasta"

# README.md P1: never uniform whole-sequence pooling alone.
POOLING_SCHEME = "cdr3_weighted_plus_whole_sequence"

_BACKENDS = {
    "esm2": "src.esm2_embeddings",
    "prott5": "src.prott5_embeddings",
    "antiberty": "src.antiberty_embeddings",
}


def available_embedding_models() -> list[dict[str, Any]]:
    """Return dependency-aware metadata for registered embedding backends."""

    records: list[dict[str, Any]] = []
    for name in _BACKENDS:
        module = _backend_module(name)
        dependency_error = getattr(module, "dependency_error", lambda: None)()
        records.append(
            {
                "name": name,
                "embedding_dimension": pooled_embedding_dimension(module),
                "single_arm_embedding_dimension": module.embedding_dimension(),
                "pooling": POOLING_SCHEME,
                "status": "available" if dependency_error is None else "unavailable",
                "dependency_error": dependency_error,
                "phase": CURRENT_PROJECT_PHASE,
            }
        )
    return records


def validate_plm_dependencies() -> dict[str, Any]:
    """Validate imports and capture installed versions."""

    packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "pyarrow": "pyarrow",
        "torch": "torch",
        "transformers": "transformers",
        "sentencepiece": "sentencepiece",
        "fair-esm": "esm",
        "antiberty": "antiberty",
        "psutil": "psutil",
    }
    package_status: dict[str, dict[str, Any]] = {}
    for package_name, module_name in packages.items():
        try:
            module = importlib.import_module(module_name)
            try:
                version = metadata.version(package_name)
            except metadata.PackageNotFoundError:
                version = getattr(module, "__version__", "unknown")
            package_status[package_name] = {
                "importable": True,
                "version": version,
                "error": None,
            }
        except Exception as exc:
            package_status[package_name] = {
                "importable": False,
                "version": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_status,
        "models": available_embedding_models(),
    }


def pooled_embedding_dimension(module: Any) -> int:
    """Return the cached embedding width: CDR3 arm concatenated with whole-seq arm."""

    return 2 * module.embedding_dimension()


def load_embedding_model(
    model_name: str,
    device: str = "cpu",
    *,
    precision: str = "float32",
    local_files_only: bool = False,
) -> object:
    """Load a supported PLM backend."""

    normalized_name = _normalize_model_name(model_name)
    module = _backend_module(normalized_name)
    kwargs: dict[str, Any] = {"device": device, "precision": precision}
    if normalized_name in {"esm2", "prott5"}:
        kwargs["local_files_only"] = local_files_only
    return module.load_model(**kwargs)


def embed_sequences(
    sequences: Iterable[str],
    model: Any,
    batch_size: int = 32,
    *,
    model_name: str | None = None,
    device: str = "cpu",
    precision: str = "float32",
    show_progress: bool = True,
) -> NDArray[np.float32]:
    """Embed protein sequences with a loaded backend, whole-sequence pooling only.

    This is the single-arm primitive used internally by ``_embed_pooled``.
    Callers that want the project's required CDR3+whole-seq embedding should
    use ``generate_embedding_cache`` or ``_embed_pooled`` instead.
    """

    resolved_name = _infer_model_name(model, model_name)
    module = _backend_module(resolved_name)
    return module.generate_embeddings(
        sequences,
        model=model if not isinstance(model, str) else None,
        batch_size=batch_size,
        device=device,
        precision=precision,
        show_progress=show_progress,
    )


def generate_embedding_cache(
    *,
    model_name: str,
    labels_path: str | Path = DEFAULT_LABELS_PATH,
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    batch_size: int = 32,
    device: str = "cpu",
    precision: str = "float32",
    overwrite: bool = False,
    local_files_only: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Generate and cache CDR3+whole-seq pooled embeddings for every labeled sequence.

    Scope (README.md P2): this embeds the frozen labeled set only - at most
    ~19K sequences, never the 1.84M-sequence Tier 3 corpus.
    """

    set_deterministic(seed)
    normalized_name = _normalize_model_name(model_name)
    module = _backend_module(normalized_name)
    cache = EmbeddingCache(cache_root)
    entry = cache.lookup(normalized_name)
    if entry.exists and entry.metadata_exists and entry.manifest_exists and not overwrite:
        metadata_payload = cache.load_metadata(normalized_name)
        metadata_payload["skipped_existing_cache"] = True
        return metadata_payload

    cache.check_overwrite_allowed(entry.embedding_path, overwrite=overwrite)
    cache.check_overwrite_allowed(entry.metadata_path, overwrite=overwrite)
    cache.check_overwrite_allowed(entry.manifest_path, overwrite=overwrite)

    labels = feature_engineering.load_labels(Path(labels_path))
    labels_with_sequences = feature_engineering.attach_stripped_sequences(labels)
    sequences = labels_with_sequences[SEQUENCE_COLUMN].astype(str).tolist()
    ids = labels_with_sequences[ID_COLUMN].astype(str).tolist()
    cdr3_sequences, cdr3_report = _attach_cdr3(ids, sequences)

    start = time.perf_counter()
    model = load_embedding_model(
        normalized_name,
        device=device,
        precision=precision,
        local_files_only=local_files_only,
    )
    embeddings = _embed_pooled(
        sequences,
        cdr3_sequences,
        module,
        model,
        batch_size=batch_size,
        device=device,
        precision=precision,
        show_progress=True,
    )
    runtime_seconds = time.perf_counter() - start
    embeddings = _validate_embedding_array(
        embeddings,
        expected_rows=len(labels_with_sequences),
        expected_dim=pooled_embedding_dimension(module),
        model_name=normalized_name,
    )

    saved_path = cache.save_embeddings(normalized_name, embeddings, sequences, overwrite=overwrite)

    extra: dict[str, Any] = {
        "runtime_seconds": runtime_seconds,
        "batch_size": batch_size,
        "device": getattr(model, "device", device),
        "precision": precision,
        "seed": seed,
        "source_labels_path": str(Path(labels_path)),
        "model_id": getattr(model, "model_id", normalized_name),
        "local_files_only": local_files_only,
        **cdr3_report,
    }
    try:
        import psutil

        process = psutil.Process()
        extra["memory_rss_mb"] = process.memory_info().rss / (1024 * 1024)
    except Exception as exc:
        extra["memory_error"] = f"{type(exc).__name__}: {exc}"

    metadata_payload = cache.build_metadata(
        model_name=normalized_name,
        checkpoint_hash=_checkpoint_hash(getattr(model, "model_id", normalized_name)),
        pooling=POOLING_SCHEME,
        embedding_dimension=pooled_embedding_dimension(module),
        embedding_path=saved_path,
        source_rows=len(labels_with_sequences),
        extra=extra,
    )
    metadata_payload["shape"] = list(embeddings.shape)
    cache.save_metadata(normalized_name, metadata_payload, overwrite=overwrite)
    return metadata_payload


def write_dependency_report(output_path: str | Path) -> Path:
    """Write dependency validation JSON."""

    path = _non_overwriting_path(Path(output_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(validate_plm_dependencies(), indent=2),
        encoding="utf-8",
    )
    return path


def run_phase5b_validation(
    *,
    backends: Iterable[str] = _BACKENDS,
    subset: int = 100,
    labels_path: str | Path = DEFAULT_LABELS_PATH,
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    batch_size: int = 32,
    device: str = "cpu",
    precision: str = "float32",
    local_files_only: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Validate every requested embedding backend on a small subset.

    This is the Phase 5B infrastructure validation benchmark (load, encode,
    cache round-trip, runtime/memory instrumentation) - not the Phase 5
    downstream scientific benchmark in ``src.embedding_benchmark``. Writes go
    to a run-scoped subdirectory under ``cache_root`` so this never touches
    the real labeled-set cache.
    """

    set_deterministic(seed)
    if subset <= 0:
        raise ValueError("--subset must be a positive integer.")

    normalized_backends = tuple(_normalize_model_name(backend) for backend in backends)
    report_path_map = _phase5b_report_paths(Path(report_dir))
    dependency_report = validate_plm_dependencies()
    sequences, ids = _load_validation_sequences(Path(labels_path), subset=subset)
    cdr3_sequences, cdr3_report = _attach_cdr3(ids, sequences)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    validation_cache_root = Path(cache_root) / "phase5b_validation" / f"subset_{len(sequences)}_{run_id}"
    cache = EmbeddingCache(validation_cache_root)

    rows: list[dict[str, Any]] = []
    cache_rows: list[dict[str, Any]] = []
    backend_reports: list[dict[str, Any]] = []

    for backend_name in normalized_backends:
        module = _backend_module(backend_name)
        row: dict[str, Any] = {
            "backend": backend_name,
            "status": "pending",
            "subset_size": len(sequences),
            "embedding_dimension": pooled_embedding_dimension(module),
            "output_shape": None,
            "total_runtime_seconds": None,
            "mean_runtime_per_sequence_seconds": None,
            "model_load_seconds": None,
            "encode_runtime_seconds": None,
            "peak_ram_mb": None,
            "peak_gpu_memory_mb": None,
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_first_run_seconds": None,
            "cache_second_run_seconds": None,
            "cache_identical": None,
            "skip_reason": None,
        }
        dependency_error = getattr(module, "dependency_error", lambda: None)()
        if dependency_error is not None:
            row["status"] = "skipped"
            row["skip_reason"] = dependency_error
            rows.append(row)
            cache_rows.append(_cache_report_row(row, cache_path=None))
            backend_reports.append(dict(row))
            continue

        entry = cache.lookup(backend_name)
        monitor = _MemoryMonitor()
        try:
            monitor.start()
            _reset_cuda_peak_memory(device)
            total_start = time.perf_counter()
            load_start = time.perf_counter()
            model = load_embedding_model(
                backend_name,
                device=device,
                precision=precision,
                local_files_only=local_files_only,
            )
            row["model_load_seconds"] = time.perf_counter() - load_start

            first_start = time.perf_counter()
            embeddings = _embed_pooled(
                sequences,
                cdr3_sequences,
                module,
                model,
                batch_size=batch_size,
                device=device,
                precision=precision,
                show_progress=False,
            )
            embeddings = _validate_embedding_array(
                embeddings,
                expected_rows=len(sequences),
                expected_dim=pooled_embedding_dimension(module),
                model_name=backend_name,
            )
            row["encode_runtime_seconds"] = time.perf_counter() - first_start
            cache.save_embeddings(backend_name, embeddings, sequences, overwrite=False)
            row["cache_first_run_seconds"] = time.perf_counter() - first_start
            row["cache_misses"] = 1

            second_start = time.perf_counter()
            cached_embeddings = np.load(entry.embedding_path, allow_pickle=False)
            row["cache_second_run_seconds"] = time.perf_counter() - second_start
            row["cache_hits"] = 1
            # Compare at the persisted precision (float16): `embeddings` here is
            # still float32 (see _validate_embedding_array), so a naive
            # float32-vs-float16 comparison would report a spurious mismatch
            # from quantization alone, not an actual cache round-trip bug.
            row["cache_identical"] = bool(
                np.array_equal(embeddings.astype(np.float16), cached_embeddings)
            )
            row["total_runtime_seconds"] = time.perf_counter() - total_start
            row["peak_ram_mb"] = monitor.stop()
            row["peak_gpu_memory_mb"] = _cuda_peak_memory_mb(device)
            row["output_shape"] = "x".join(str(value) for value in embeddings.shape)
            row["mean_runtime_per_sequence_seconds"] = (
                row["encode_runtime_seconds"] / len(sequences) if sequences else None
            )

            metadata_payload = cache.build_metadata(
                model_name=backend_name,
                checkpoint_hash=_checkpoint_hash(getattr(model, "model_id", backend_name)),
                pooling=POOLING_SCHEME,
                embedding_dimension=pooled_embedding_dimension(module),
                embedding_path=entry.embedding_path,
                source_rows=len(sequences),
                extra={
                    "phase": "5B",
                    "output_shape": list(embeddings.shape),
                    "total_runtime_seconds": row["total_runtime_seconds"],
                    "mean_runtime_per_sequence_seconds": row["mean_runtime_per_sequence_seconds"],
                    "peak_ram_mb": row["peak_ram_mb"],
                    "peak_gpu_memory_mb": row["peak_gpu_memory_mb"],
                    "cache_hits": row["cache_hits"],
                    "cache_misses": row["cache_misses"],
                    "cache_first_run_seconds": row["cache_first_run_seconds"],
                    "cache_second_run_seconds": row["cache_second_run_seconds"],
                    "cache_identical": row["cache_identical"],
                    **cdr3_report,
                },
            )
            cache.save_metadata(backend_name, metadata_payload, overwrite=False)
            row["status"] = "validated"
        except Exception as exc:
            try:
                row["peak_ram_mb"] = monitor.stop()
            except Exception:
                pass
            row["status"] = "skipped"
            row["skip_reason"] = f"{type(exc).__name__}: {exc}"

        rows.append(row)
        cache_rows.append(_cache_report_row(row, cache_path=entry.embedding_path))
        backend_reports.append(dict(row))

    dependency_report["phase5b"] = {
        "subset_size": len(sequences),
        "requested_backends": list(normalized_backends),
        "validation_cache_root": str(validation_cache_root),
        "backend_results": backend_reports,
    }
    _write_phase5b_reports(
        rows=rows,
        cache_rows=cache_rows,
        dependency_report=dependency_report,
        report_path_map=report_path_map,
    )
    return {
        "subset_size": len(sequences),
        "validated": [row["backend"] for row in rows if row["status"] == "validated"],
        "skipped": {
            row["backend"]: row["skip_reason"]
            for row in rows
            if row["status"] == "skipped"
        },
        "reports": {name: str(path) for name, path in report_path_map.items()},
        "validation_cache_root": str(validation_cache_root),
    }


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the Phase 5 YAML config."""

    config_path = Path(path)
    if not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def set_deterministic(seed: int = DEFAULT_SEED) -> None:
    """Configure deterministic seeds where supported."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        return


def _checkpoint_hash(model_id: str) -> str:
    """Return a stable hash identifying a checkpoint.

    This hashes the model identifier string (e.g. a Hugging Face repo id),
    not the downloaded weight files themselves - weights are never vendored
    in this repository, so a byte-level weight hash is not obtainable here.
    It is enough to catch a metadata/cache mismatch if the identifier used
    to generate a cache entry ever changes.
    """

    return "modelid-sha256:" + hashlib.sha256(str(model_id).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _cdr3_numbering_table() -> pd.DataFrame | None:
    if not CDR3_NUMBERING_CACHE_PATH.exists():
        return None
    return pd.read_parquet(CDR3_NUMBERING_CACHE_PATH)


def _attach_cdr3(
    ids: list[str] | None,
    sequences: list[str],
) -> tuple[list[str], dict[str, Any]]:
    """Return per-sequence CDR3 substrings for pooling, with a fallback report.

    Looks up CDR3 spans from the Phase 4 ANARCI/IMGT numbering cache by ID.
    A sequence without a known ID or without a resolved CDR3 falls back to
    using its whole sequence as the CDR3 arm too - a degraded embedding, not
    a crash - and is counted in ``cdr3_fallback_count`` so it stays visible
    in cache provenance rather than being silently absorbed.
    """

    numbering = _cdr3_numbering_table() if ids is not None else None
    if numbering is None:
        return list(sequences), {
            "cdr3_source": None,
            "cdr3_fallback_count": len(sequences),
            "cdr3_fallback_reason": "no_id_alignment_or_numbering_cache_available",
        }

    cdr3_by_id = dict(zip(numbering[ID_COLUMN].astype(str), numbering["cdr3"].astype("string")))
    cdr3_sequences: list[str] = []
    fallback_count = 0
    for seq_id, sequence in zip(ids, sequences):
        cdr3 = cdr3_by_id.get(str(seq_id))
        if not cdr3 or not str(cdr3).strip():
            cdr3 = sequence
            fallback_count += 1
        cdr3_sequences.append(str(cdr3))
    return cdr3_sequences, {
        "cdr3_source": str(CDR3_NUMBERING_CACHE_PATH),
        "cdr3_fallback_count": fallback_count,
        "cdr3_fallback_reason": "whole_sequence_used_as_cdr3_proxy" if fallback_count else None,
    }


def _embed_pooled(
    sequences: list[str],
    cdr3_sequences: list[str],
    module: Any,
    model: Any,
    *,
    batch_size: int,
    device: str,
    precision: str,
    show_progress: bool,
) -> NDArray[np.float32]:
    """CDR3 mean-pool concatenated with whole-sequence mean-pool (README.md P1)."""

    whole_seq_embeddings = module.generate_embeddings(
        sequences,
        model=model,
        batch_size=batch_size,
        device=device,
        precision=precision,
        show_progress=show_progress,
    )
    cdr3_embeddings = module.generate_embeddings(
        cdr3_sequences,
        model=model,
        batch_size=batch_size,
        device=device,
        precision=precision,
        show_progress=False,
    )
    return np.concatenate([whole_seq_embeddings, cdr3_embeddings], axis=1)


def _validate_embedding_array(
    embeddings: Any,
    *,
    expected_rows: int,
    expected_dim: int,
    model_name: str,
) -> NDArray[np.float32]:
    """Return embeddings as float32 after shape and dtype validation."""

    array = np.asarray(embeddings)
    if array.ndim != 2:
        raise ValueError(f"{model_name} produced non-2D embeddings with shape {array.shape}.")
    if array.shape[0] != expected_rows:
        raise ValueError(
            f"{model_name} produced {array.shape[0]} embeddings for {expected_rows} sequences."
        )
    if array.shape[1] != expected_dim:
        raise ValueError(
            f"{model_name} produced dimension {array.shape[1]}, expected {expected_dim}."
        )
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{model_name} embeddings must be numeric, found dtype {array.dtype}.")
    return array.astype(np.float32, copy=False)


def _backend_module(model_name: str) -> object:
    normalized_name = _normalize_model_name(model_name)
    return importlib.import_module(_BACKENDS[normalized_name])


def _normalize_model_name(model_name: str) -> str:
    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")
    normalized_name = model_name.strip().lower()
    if normalized_name not in _BACKENDS:
        supported = ", ".join(sorted(_BACKENDS))
        raise ValueError(
            f"Unsupported embedding model '{model_name}'. Supported models: {supported}."
        )
    return normalized_name


def _infer_model_name(model: Any, model_name: str | None) -> str:
    if model_name is not None:
        return _normalize_model_name(model_name)
    if isinstance(model, str):
        return _normalize_model_name(model)
    for candidate in _BACKENDS:
        if candidate in type(model).__name__.lower():
            return candidate
    raise ValueError("model_name is required when model type does not identify the backend.")


def _load_validation_sequences(
    labels_path: Path,
    *,
    subset: int,
) -> tuple[list[str], list[str] | None]:
    """Load a configurable validation subset, with IDs when available for CDR3 lookup."""

    if labels_path.exists():
        labels = feature_engineering.load_labels(labels_path)
        labels_with_sequences = feature_engineering.attach_stripped_sequences(labels)
        head = labels_with_sequences.head(subset)
        return (
            head[SEQUENCE_COLUMN].astype(str).tolist(),
            head[ID_COLUMN].astype(str).tolist(),
        )
    if PHASE5B_FASTA_PATH.exists():
        return _read_fasta_sequences(PHASE5B_FASTA_PATH, limit=subset), None
    try:
        from src.clustering import load_labeled_sequences_stripped

        head = load_labeled_sequences_stripped().head(subset)
        return (
            head[SEQUENCE_COLUMN].astype(str).tolist(),
            head[ID_COLUMN].astype(str).tolist(),
        )
    except Exception as exc:
        raise FileNotFoundError(
            "No validation sequence source is available. Expected either "
            f"{labels_path}, {PHASE5B_FASTA_PATH}, or readable raw data."
        ) from exc


def _read_fasta_sequences(path: Path, *, limit: int) -> list[str]:
    sequences: list[str] = []
    chunks: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if chunks:
                    sequences.append("".join(chunks))
                    chunks = []
                    if len(sequences) >= limit:
                        return sequences
                continue
            chunks.append(stripped)
    if chunks and len(sequences) < limit:
        sequences.append("".join(chunks))
    return sequences[:limit]


def _phase5b_report_paths(report_dir: Path) -> dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    return {
        "backend_summary": _non_overwriting_path(report_dir / "backend_summary.md"),
        "benchmark_results": _non_overwriting_path(report_dir / "benchmark_results.csv"),
        "cache_validation": _non_overwriting_path(report_dir / "cache_validation.md"),
        "dependency_versions": _non_overwriting_path(report_dir / "dependency_versions.json"),
    }


def _non_overwriting_path(path: Path) -> Path:
    if not path.exists():
        return path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = path.with_name(f"{path.stem}_{timestamp}{path.suffix}")
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{timestamp}_{counter}{path.suffix}")
        counter += 1
    return candidate


def _write_phase5b_reports(
    *,
    rows: list[dict[str, Any]],
    cache_rows: list[dict[str, Any]],
    dependency_report: dict[str, Any],
    report_path_map: dict[str, Path],
) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(report_path_map["benchmark_results"], index=False)
    report_path_map["dependency_versions"].write_text(
        json.dumps(dependency_report, indent=2),
        encoding="utf-8",
    )

    summary_lines = [
        "# Phase 5B Backend Summary",
        "",
        "Phase 5B validates embedding backend loading, subset encoding, runtime and "
        "memory measurement, and cache behavior. Embeddings are CDR3+whole-sequence "
        "pooled (README.md P1); this is an infrastructure self-test, not the "
        "scientific PLM-vs-handcrafted comparison (see `src/embedding_benchmark.py` "
        "and `reports/Phase5_Report.md` for that).",
        "",
        "## Backend Results",
        "",
        _markdown_table(frame) if not frame.empty else "No backend rows were produced.",
    ]
    report_path_map["backend_summary"].write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    cache_frame = pd.DataFrame(cache_rows)
    cache_lines = [
        "# Phase 5B Cache Validation",
        "",
        "Each available backend is computed once into a run-specific cache and then "
        "loaded back from disk. Cache entries are keyed by sequence-content SHA-256 "
        "hash (never row index) with a required provenance sidecar - see "
        "`src/embedding_cache.py`.",
        "",
        _markdown_table(cache_frame) if not cache_frame.empty else "No cache validation rows were produced.",
    ]
    report_path_map["cache_validation"].write_text(
        "\n".join(cache_lines) + "\n",
        encoding="utf-8",
    )


def _cache_report_row(row: dict[str, Any], *, cache_path: Path | None) -> dict[str, Any]:
    return {
        "backend": row["backend"],
        "status": row["status"],
        "cache_path": str(cache_path) if cache_path is not None else None,
        "first_run_created_cache": bool(row["cache_misses"]) if row["status"] == "validated" else False,
        "second_run_loaded_cache": bool(row["cache_hits"]) if row["status"] == "validated" else False,
        "cache_identical": row["cache_identical"],
        "cache_first_run_seconds": row["cache_first_run_seconds"],
        "cache_second_run_seconds": row["cache_second_run_seconds"],
        "skip_reason": row["skip_reason"],
    }


def _markdown_table(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```\n" + frame.to_csv(index=False) + "```"


class _MemoryMonitor:
    """Sample RSS while a backend loads and encodes."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_mb: float | None = None

    def start(self) -> None:
        try:
            import psutil

            process = psutil.Process()
        except Exception:
            self._peak_mb = None
            return

        def sample() -> None:
            while not self._stop.is_set():
                try:
                    rss_mb = process.memory_info().rss / (1024 * 1024)
                    self._peak_mb = rss_mb if self._peak_mb is None else max(self._peak_mb, rss_mb)
                except Exception:
                    break
                self._stop.wait(self.interval_seconds)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> float | None:
        if self._thread is None:
            return self._peak_mb
        self._stop.set()
        self._thread.join(timeout=1)
        return self._peak_mb


def _reset_cuda_peak_memory(device: str) -> None:
    try:
        import torch

        if _cuda_requested_or_available(device, torch):
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


def _cuda_peak_memory_mb(device: str) -> float | None:
    try:
        import torch

        if not _cuda_requested_or_available(device, torch):
            return None
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except Exception:
        return None


def _cuda_requested_or_available(device: str, torch_module: object) -> bool:
    if not torch_module.cuda.is_available():
        return False
    return device in {"auto", "cuda"} or str(device).startswith("cuda")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*_BACKENDS, "all"), default="all")
    parser.add_argument("--backend", choices=tuple(_BACKENDS), action="append")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="float32")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--subset", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    """Validate dependencies and optionally generate embedding caches."""

    args = parse_args()
    if args.benchmark:
        selected_backends = tuple(args.backend) if args.backend else tuple(_BACKENDS)
        result = run_phase5b_validation(
            backends=selected_backends,
            subset=args.subset,
            labels_path=args.labels,
            cache_root=args.cache_root,
            report_dir=args.report_dir,
            batch_size=args.batch_size,
            device=args.device,
            precision=args.precision,
            local_files_only=args.local_files_only,
        )
        print(json.dumps(result, indent=2))
        return

    report_path = args.report_dir / "dependency_versions.json"
    written_report_path = write_dependency_report(report_path)
    print(f"Dependency report written to {written_report_path}")
    for record in available_embedding_models():
        print(f"{record['name']}: {record['status']} {record.get('dependency_error') or ''}")
    if args.validate_only:
        return

    selected_models = tuple(_BACKENDS) if args.model == "all" else (args.model,)
    for selected_model in selected_models:
        try:
            metadata_payload = generate_embedding_cache(
                model_name=selected_model,
                labels_path=args.labels,
                cache_root=args.cache_root,
                batch_size=args.batch_size,
                device=args.device,
                precision=args.precision,
                overwrite=args.overwrite,
                local_files_only=args.local_files_only,
            )
            print(
                f"{selected_model}: cached shape={metadata_payload.get('shape')} "
                f"runtime={metadata_payload.get('runtime_seconds', 0):.1f}s"
            )
        except Exception as exc:
            print(f"{selected_model}: skipped - {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
