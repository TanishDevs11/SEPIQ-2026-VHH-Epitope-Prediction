"""Shared fixtures.

The whole suite runs against a small, freshly generated MOCK corpus rather
than any committed data file. That is a licence requirement, not a style
choice: no real sequence may live in the repository, so the tests cannot be
backed by a committed fixture derived from the real corpus.

The corpus is generated once per session (it takes well under a second at this
size) and never written to ``track_b/data/``, so running the tests cannot
clobber a corpus a developer is working with.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TRACK_B_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK_B_ROOT / "src"))
sys.path.insert(0, str(TRACK_B_ROOT / "scripts"))

from sepiq_b import load_pipeline_config, load_schema  # noqa: E402

# Small enough to be fast, large enough that a 5-fold grouped split has
# positives in every fold.
TEST_CLUSTERS = 400
TEST_SEED = 4242


@pytest.fixture(scope="session")
def schema():
    return load_schema()


@pytest.fixture(scope="session")
def config():
    return load_pipeline_config()


@pytest.fixture(scope="session")
def col(schema):
    """Logical column name -> the real CSV header.

    Tests index DataFrames through this rather than hard-coding a header. The
    dataset card and the shipped files disagree about spelling (`Sequence` vs
    `sequence`, `Cluster size` vs `Cluster_size`, ...), and a test that
    hard-codes either one asserts the wrong thing the moment the other
    appears -- which is exactly what happened when the real headers arrived.
    """
    return schema.column


@pytest.fixture(scope="session")
def mock_frame(config):
    """A small synthetic corpus with the real schema and real label logic."""
    from make_mock_data import generate_corpus

    fractions = {
        str(k): float(v) for k, v in config["mock"]["label_target_fractions"].items()
    }
    return generate_corpus(
        n_clusters=TEST_CLUSTERS,
        mean_cluster_size=float(config["mock"]["mean_cluster_size"]),
        fractions=fractions,
        signal_strength=float(config["mock"]["signal_strength"]),
        seed=TEST_SEED,
    )


@pytest.fixture(scope="session")
def mock_dataset(mock_frame, schema):
    """``mock_frame`` wrapped in the :class:`Dataset` the pipeline passes around."""
    from sepiq_b.io import Dataset, frame_hash

    return Dataset(
        frame=mock_frame,
        source="mock",
        data_hash=frame_hash(mock_frame),
        schema=schema,
        generation_metadata={"data_source": "mock", "seed": TEST_SEED},
    )


@pytest.fixture(scope="session")
def supervised(mock_frame, schema):
    """``(frame, y, weights)`` for the Yes/Not supervised subset."""
    from sepiq_b.splits import label_to_binary

    return label_to_binary(mock_frame, schema=schema)


@pytest.fixture(scope="session")
def folds(supervised, schema, config):
    from sepiq_b.splits import make_grouped_folds

    frame, y, _ = supervised
    return make_grouped_folds(frame, y, schema=schema, config=config)
