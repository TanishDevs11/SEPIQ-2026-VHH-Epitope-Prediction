"""SEPIQ 2026 Track B pipeline.

Scope and status are documented in ``track_b/README.md``; the discovered task
specification (and what remains UNKNOWN) is in ``track_b/SPEC.md``. Read
``track_b/CLAUDE.md`` before changing anything here -- the gated-dataset
licence imposes hard rules on what may be written to disk or committed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .schema import SchemaConfig, load_schema, read_yaml as _read_yaml

__all__ = [
    "TRACK_B_ROOT",
    "REPO_ROOT",
    "CONFIG_DIR",
    "DATA_DIR",
    "RAW_DIR",
    "INTERIM_DIR",
    "PROCESSED_DIR",
    "ARTIFACT_DIR",
    "CACHE_DIR",
    "REPORT_DIR",
    "load_schema",
    "load_pipeline_config",
    "SchemaConfig",
]

TRACK_B_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = TRACK_B_ROOT.parent
CONFIG_DIR = TRACK_B_ROOT / "configs"
DATA_DIR = TRACK_B_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
# Where the one-time CSV -> Parquet conversion of the real corpus lands.
# Gitignored along with the rest of track_b/data/ (licence: CLAUDE.md rule 1).
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = TRACK_B_ROOT / "artifacts"
CACHE_DIR = TRACK_B_ROOT / "cache"
REPORT_DIR = TRACK_B_ROOT / "reports"


def load_pipeline_config(path: Path | None = None) -> dict[str, Any]:
    """Load configs/pipeline.yaml (seeds, CV, model params, gate thresholds)."""
    return _read_yaml(path or CONFIG_DIR / "pipeline.yaml")


# ``SchemaConfig`` and ``load_schema`` live in ``schema.py`` -- the module that
# owns every physical column name -- and are re-exported here so that the
# historical ``from sepiq_b import load_schema`` keeps working.
