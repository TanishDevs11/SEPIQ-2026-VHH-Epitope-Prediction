"""Tests for the hash-keyed, provenanced embedding cache (src/embedding_cache.py).

These lock in the compute-discipline contract (README.md P1): cache entries
must be keyed by sequence-content hash (never row index/position), stored
float16 by default, and carry required provenance fields. No PLM
dependencies are needed - these tests only exercise the cache layer itself.
"""

import json

import numpy as np
import pytest

from src.embedding_cache import EmbeddingCache


SEQUENCES = ["AAAA", "CCCC", "DDDD"]


def _build_cache(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache")
    embeddings = np.arange(12, dtype=np.float32).reshape(3, 4)
    cache.save_embeddings("esm2", embeddings, SEQUENCES)
    metadata = cache.build_metadata(
        model_name="esm2",
        checkpoint_hash="modelid-sha256:deadbeef",
        pooling="cdr3_weighted_plus_whole_sequence",
        embedding_dimension=4,
        embedding_path=cache.embedding_path("esm2"),
        source_rows=3,
    )
    cache.save_metadata("esm2", metadata)
    return cache, embeddings


def test_save_embeddings_writes_float16(tmp_path):
    cache, _ = _build_cache(tmp_path)
    array = np.load(cache.embedding_path("esm2"))
    assert array.dtype == np.float16


def test_manifest_is_keyed_by_sequence_hash_not_row_index(tmp_path):
    cache, embeddings = _build_cache(tmp_path)

    # A caller looking up sequences in a different order than they were
    # saved must still get the row that matches each sequence's content,
    # not whatever row happens to sit at that position.
    shuffled = list(reversed(SEQUENCES))
    row_indices = cache.resolve_row_indices("esm2", shuffled)
    array = np.load(cache.embedding_path("esm2"))
    for sequence in shuffled:
        original_row = SEQUENCES.index(sequence)
        assert np.allclose(
            array[row_indices[sequence]],
            embeddings[original_row].astype(np.float16),
        )


def test_resolve_row_indices_returns_none_for_unknown_sequence(tmp_path):
    cache, _ = _build_cache(tmp_path)
    result = cache.resolve_row_indices("esm2", ["ZZZZ"])
    assert result == {"ZZZZ": None}


def test_metadata_carries_required_provenance_fields(tmp_path):
    cache, _ = _build_cache(tmp_path)
    metadata = cache.load_metadata("esm2")
    for field in ("model_name", "checkpoint_hash", "pooling", "generated_date", "dtype"):
        assert metadata.get(field), f"missing required provenance field: {field}"
    assert metadata["dtype"] == "float16"


def test_save_metadata_rejects_missing_provenance_field(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache")
    cache.save_embeddings("esm2", np.zeros((1, 2), dtype=np.float32), ["AAAA"])
    incomplete_metadata = {
        "cache_version": cache.version,
        "model_name": "esm2",
        # checkpoint_hash / pooling / generated_date / dtype deliberately omitted
    }
    with pytest.raises(ValueError):
        cache.save_metadata("esm2", incomplete_metadata)


def test_save_embeddings_refuses_overwrite_by_default(tmp_path):
    cache, embeddings = _build_cache(tmp_path)
    with pytest.raises(FileExistsError):
        cache.save_embeddings("esm2", embeddings, SEQUENCES)


def test_save_embeddings_rejects_row_count_mismatch(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache")
    with pytest.raises(ValueError):
        cache.save_embeddings("esm2", np.zeros((2, 4), dtype=np.float32), SEQUENCES)


def test_lookup_reports_existence_flags(tmp_path):
    cache, _ = _build_cache(tmp_path)
    entry = cache.lookup("esm2")
    assert entry.exists
    assert entry.metadata_exists
    assert entry.manifest_exists

    missing_entry = cache.lookup("prott5")
    assert not missing_entry.exists
    assert not missing_entry.metadata_exists
    assert not missing_entry.manifest_exists


def test_manifest_file_is_hash_to_row_index(tmp_path):
    cache, _ = _build_cache(tmp_path)
    manifest = json.loads(cache.manifest_path("esm2").read_text(encoding="utf-8"))
    for sequence in SEQUENCES:
        key = cache.sequence_hash(sequence)
        assert key in manifest
