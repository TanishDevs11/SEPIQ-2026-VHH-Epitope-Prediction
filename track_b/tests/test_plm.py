"""The ESM-2 embedding cache and the feature path into a model.

No real model is downloaded here: ``plm._load_model`` is replaced by a tiny
fake whose hidden state encodes each token's id, so the pooling arithmetic can
be checked exactly. Sequences are synthetic. Everything is written to
``tmp_path``, never to ``track_b/cache/``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")

from sepiq_b.features import plm  # noqa: E402
from sepiq_b.features.matrix import FeatureMatrix  # noqa: E402
from sepiq_b.models.baselines import build_model, matrix_for_model  # noqa: E402

CHECKPOINT = "facebook/esm2_t12_35M_UR50D"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
BOS, EOS, PAD = 0, 2, 1
DIM = 4


class FakeTokenizer:
    """ESM-shaped: <cls> residues <eos>, right-padded, residue ids from 4."""

    def __init__(self, max_residues: int | None = None) -> None:
        self.max_residues = max_residues  # simulate truncation when set

    def __call__(self, batch, padding, truncation, return_tensors, return_special_tokens_mask):
        assert truncation is False, "embed must never ask for truncation"
        rows, specials = [], []
        for seq in batch:
            residues = [4 + ALPHABET.index(a) for a in seq]
            if self.max_residues is not None:
                residues = residues[: self.max_residues]
            rows.append([BOS, *residues, EOS])
            specials.append([1, *([0] * len(residues)), 1])
        width = max(len(r) for r in rows)
        ids = [r + [PAD] * (width - len(r)) for r in rows]
        attention = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
        special = [s + [1] * (width - len(s)) for s in specials]
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(attention),
            "special_tokens_mask": torch.tensor(special),
        }


class FakeModel:
    """Hidden state = [token id, 1, 0, 0] per position."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, input_ids, attention_mask):
        self.calls += 1
        hidden = torch.zeros(*input_ids.shape, DIM)
        hidden[..., 0] = input_ids.float()
        hidden[..., 1] = 1.0

        class Out:
            last_hidden_state = hidden

        return Out()


@pytest.fixture
def plm_config(config):
    patched = json.loads(json.dumps(config))
    patched["features"]["plm"]["enabled"] = True
    return patched


@pytest.fixture
def fake_loader(monkeypatch):
    state = {"loads": 0, "model": FakeModel(), "tokenizer": FakeTokenizer()}

    def load(checkpoint, revision, device):
        state["loads"] += 1
        state["revision"] = revision
        return state["tokenizer"], state["model"]

    monkeypatch.setattr(plm, "_load_model", load)
    return state


SEQS = ["ACDE", "WY", "KLMNPQRS", "G"]


def _residue_mean(seq: str) -> float:
    return float(np.mean([4 + ALPHABET.index(a) for a in seq]))


def _embed(sequences, cfg, tmp_path, **kwargs):
    return plm.embed(
        sequences,
        config=cfg,
        acknowledge_download=True,
        device="cpu",
        batch_size=2,
        cache_dir=tmp_path,
        return_metadata=True,
        **kwargs,
    )


# -- pooling ---------------------------------------------------------------


def test_residue_pooling_excludes_bos_eos_and_padding(plm_config, fake_loader, tmp_path):
    array, _ = _embed(SEQS, plm_config, tmp_path)
    assert array.shape == (len(SEQS), DIM)
    assert array.dtype == np.float32
    for row, seq in zip(array, SEQS):
        assert row[0] == pytest.approx(_residue_mean(seq))
        assert row[1] == pytest.approx(1.0)


def test_all_tokens_pooling_differs_and_includes_specials(plm_config, fake_loader, tmp_path):
    array, _ = _embed(SEQS, plm_config, tmp_path, pooling=plm.POOLING_ALL)
    for row, seq in zip(array, SEQS):
        ids = [BOS, *[4 + ALPHABET.index(a) for a in seq], EOS]
        assert row[0] == pytest.approx(np.mean(ids))


def test_original_order_is_restored_after_length_sorting(plm_config, fake_loader, tmp_path):
    shuffled = ["KLMNPQRS", "G", "ACDE", "WY", "AAAAAAAAAAAA"]
    array, _ = _embed(shuffled, plm_config, tmp_path)
    assert [r[0] for r in array] == pytest.approx([_residue_mean(s) for s in shuffled])


def test_a_truncated_sequence_is_refused(plm_config, fake_loader, tmp_path):
    fake_loader["tokenizer"] = FakeTokenizer(max_residues=3)
    with pytest.raises(RuntimeError, match="truncated"):
        _embed(SEQS, plm_config, tmp_path)


def test_unknown_pooling_is_refused(plm_config, fake_loader, tmp_path):
    with pytest.raises(ValueError, match="pooling"):
        _embed(SEQS, plm_config, tmp_path, pooling="cls")


# -- guards ----------------------------------------------------------------


def test_disabled_config_refuses_before_loading_anything(config, fake_loader, tmp_path):
    assert config["features"]["plm"]["enabled"] is False
    with pytest.raises(plm.PLMNotEnabledError):
        plm.embed(SEQS, config=config, cache_dir=tmp_path)
    assert fake_loader["loads"] == 0


def test_download_must_be_acknowledged_when_weights_absent(plm_config, fake_loader, tmp_path, monkeypatch):
    monkeypatch.setattr(plm, "weights_cached", lambda *a, **k: False)
    with pytest.raises(plm.DownloadNotAcknowledgedError):
        plm.embed(SEQS, config=plm_config, cache_dir=tmp_path, device="cpu")
    assert fake_loader["loads"] == 0


def test_pinned_revision_is_passed_to_the_loader(plm_config, fake_loader, tmp_path):
    _, meta = _embed(SEQS, plm_config, tmp_path)
    pinned = plm_config["features"]["plm"]["revision"]
    assert fake_loader["revision"] == pinned
    assert meta["revision"] == pinned


def test_weights_cached_probes_the_pinned_revision(monkeypatch):
    seen = {}

    def probe(repo, filename, revision=None):
        seen["revision"] = revision
        return None

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", probe)
    assert plm.weights_cached(CHECKPOINT, "abc123") is False
    assert seen["revision"] == "abc123"


# -- the cache -------------------------------------------------------------


def test_second_call_is_a_cache_hit_and_loads_no_model(plm_config, fake_loader, tmp_path):
    first, meta1 = _embed(SEQS, plm_config, tmp_path)
    second, meta2 = _embed(SEQS, plm_config, tmp_path)
    assert meta1["cache_hit"] is False and meta2["cache_hit"] is True
    assert fake_loader["loads"] == 1
    np.testing.assert_array_equal(first, second)


def test_metadata_records_revision_digest_and_cost(plm_config, fake_loader, tmp_path):
    array, meta = _embed(SEQS, plm_config, tmp_path)
    for key in ("checkpoint", "revision", "pooling", "embedding_sha256", "torch",
                "transformers", "device", "wall_seconds", "peak_process_rss_mb"):
        assert key in meta
    assert meta["embedding_sha256"] == plm.array_sha256(array)
    assert meta["n_sequences"] == len(SEQS) and meta["dim"] == DIM
    written = list(tmp_path.glob("*.json"))
    assert len(written) == 1
    on_disk = json.loads(written[0].read_text(encoding="utf-8"))
    assert on_disk["embedding_sha256"] == meta["embedding_sha256"]


def test_metadata_never_contains_a_sequence(plm_config, fake_loader, tmp_path):
    long_seqs = ["ACDEFGHIKLMNPQRSTVWY" * 3, "WYWYWYWYWYWYWYWY"]
    _embed(long_seqs, plm_config, tmp_path)
    text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    for seq in long_seqs:
        assert seq not in text


def test_a_tampered_cache_is_refused(plm_config, fake_loader, tmp_path):
    array, _ = _embed(SEQS, plm_config, tmp_path)
    npy = next(tmp_path.glob("*.npy"))
    np.save(npy, array + 1.0)
    with pytest.raises(RuntimeError, match="digest"):
        _embed(SEQS, plm_config, tmp_path)


def test_cache_key_depends_on_revision_pooling_and_sequences(tmp_path):
    base = plm._cache_path(CHECKPOINT, SEQS, "rev1", plm.POOLING_RESIDUES, tmp_path)
    assert base == plm._cache_path(CHECKPOINT, SEQS, "rev1", plm.POOLING_RESIDUES, tmp_path)
    others = {
        plm._cache_path(CHECKPOINT, SEQS, "rev2", plm.POOLING_RESIDUES, tmp_path),
        plm._cache_path(CHECKPOINT, SEQS, "rev1", plm.POOLING_ALL, tmp_path),
        plm._cache_path(CHECKPOINT, SEQS[:-1], "rev1", plm.POOLING_RESIDUES, tmp_path),
        plm._cache_path(CHECKPOINT, list(reversed(SEQS)), "rev1", plm.POOLING_RESIDUES, tmp_path),
    }
    assert base not in others and len(others) == 4


def test_array_sha256_sees_dtype_and_shape():
    a = np.zeros((2, 3), dtype=np.float32)
    assert plm.array_sha256(a) != plm.array_sha256(a.reshape(3, 2))
    assert plm.array_sha256(a) != plm.array_sha256(a.astype(np.float64))


# -- the feature path into a model ----------------------------------------


def _emb(n, d=6, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)


def test_plm_feature_matrix_is_one_named_block():
    matrix = plm.plm_feature_matrix(_emb(5))
    assert matrix.shape == (5, 6)
    assert matrix.blocks == {"plm": (0, 6)}
    assert matrix.names[0] == "plm_000"


@pytest.mark.parametrize("as_sparse", [True, False])
def test_append_plm_block_keeps_layout(as_sparse):
    X = np.arange(15, dtype=float).reshape(5, 3)
    base = FeatureMatrix(
        X=sparse.csr_matrix(X) if as_sparse else X,
        names=["aac_A", "aac_C", "len"],
        blocks={"aac": (0, 2), "length": (2, 3)},
    )
    emb = _emb(5)
    combined = plm.append_plm_block(base, emb)
    assert combined.shape == (5, 9)
    assert combined.blocks["plm"] == (3, 9)
    assert combined.blocks["aac"] == (0, 2)
    assert combined.is_sparse == as_sparse
    dense = combined.X.toarray() if as_sparse else combined.X
    np.testing.assert_allclose(dense[:, 3:], emb, rtol=1e-6)
    np.testing.assert_allclose(dense[:, :3], X)


def test_append_plm_block_rejects_a_row_mismatch():
    base = FeatureMatrix(X=np.zeros((4, 1)), names=["len"], blocks={"length": (0, 1)})
    with pytest.raises(ValueError, match="row mismatch"):
        plm.append_plm_block(base, _emb(5))


def test_append_plm_block_still_asserts_no_forbidden_features(schema):
    forbidden = sorted(schema.forbidden_features)[0]
    base = FeatureMatrix(X=np.zeros((5, 1)), names=[forbidden], blocks={"x": (0, 1)})
    with pytest.raises(Exception):
        plm.append_plm_block(base, _emb(5))


@pytest.mark.parametrize("name", ["logistic_plm", "lightgbm_plm"])
def test_plm_models_see_only_the_plm_block(name, config, mock_frame, schema):
    n = 200
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(n, 8)).astype(np.float32)
    y = (emb[:, 0] > 0).astype(int)
    base = FeatureMatrix(X=rng.normal(size=(n, 2)), names=["a", "b"], blocks={"aac": (0, 2)})
    combined = plm.append_plm_block(base, emb)
    model = build_model(name, seed=0, config=config)
    assert model.name == name
    sliced = matrix_for_model(model, mock_frame, schema=schema, config=config, full_matrix=combined)
    assert sliced.shape == (n, 8)
    assert list(sliced.blocks) == ["plm"]
    model.fit(sliced, y)
    scores = model.predict_proba(sliced)
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y, scores) > 0.9


def test_plm_variants_share_their_comparators_hyperparameters(config):
    """Pre-registration section 3: no separate config key, so no separate tuning."""
    e1 = build_model("logistic_plm", seed=0, config=config)
    aac = build_model("logistic_aac", seed=0, config=config)
    e2 = build_model("lightgbm_plm", seed=0, config=config)
    lgb = build_model("lightgbm", seed=0, config=config)
    assert e1._params == aac._params
    assert e2._params == lgb._params
