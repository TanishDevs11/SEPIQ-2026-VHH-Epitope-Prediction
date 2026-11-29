"""SEPIQ 2026 Track B pipeline.

Scope and status are documented in ``track_b/README.md``; the discovered task
specification (and what remains UNKNOWN) is in ``track_b/SPEC.md``. Read
``track_b/CLAUDE.md`` before changing anything here -- the gated-dataset
licence imposes hard rules on what may be written to disk or committed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "TRACK_B_ROOT",
    "REPO_ROOT",
    "CONFIG_DIR",
    "DATA_DIR",
    "RAW_DIR",
    "INTERIM_DIR",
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
ARTIFACT_DIR = TRACK_B_ROOT / "artifacts"
CACHE_DIR = TRACK_B_ROOT / "cache"
REPORT_DIR = TRACK_B_ROOT / "reports"


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return loaded


def load_pipeline_config(path: Path | None = None) -> dict[str, Any]:
    """Load configs/pipeline.yaml (seeds, CV, model params, gate thresholds)."""
    return _read_yaml(path or CONFIG_DIR / "pipeline.yaml")


class SchemaConfig:
    """Typed accessors over configs/schema.yaml.

    A thin class rather than a dict so a typo in a column key fails loudly at
    the call site instead of silently yielding ``None`` deep inside a gate.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = raw

    # -- provenance ---------------------------------------------------------
    @property
    def verified_against_real_data(self) -> bool:
        return bool(self._raw.get("verified_against_real_data", False))

    @property
    def source_url(self) -> str:
        return str(self._raw.get("source_url", "UNKNOWN"))

    # -- columns ------------------------------------------------------------
    def column(self, key: str) -> str:
        columns = self._raw["columns"]
        if key not in columns:
            raise KeyError(
                f"no column named {key!r} in schema.yaml; known keys: "
                f"{sorted(columns)}"
            )
        return str(columns[key])

    @property
    def required_columns(self) -> list[str]:
        return [str(c) for c in self._raw["required_columns"]]

    @property
    def forbidden_features(self) -> list[str]:
        return [str(c) for c in self._raw["forbidden_features"]]

    @property
    def sublibrary_column_prefix(self) -> str:
        return str(self._raw["sublibrary_column_prefix"])

    @property
    def library_group_names(self) -> list[str]:
        return [str(c) for c in self._raw["library_group_names"]]

    def is_sublibrary_column(self, name: str) -> bool:
        """True if ``name`` looks like a per-sublibrary enrichment column.

        Detected by prefix *and* by containing a known library group name, so a
        real header that drops the ``Marin`` prefix is still caught. These
        columns are read counts from the panning experiment and are forbidden
        as features for exactly the same reason the IE-scores are.
        """
        if name.startswith(self.sublibrary_column_prefix):
            return True
        return any(group in name for group in self.library_group_names)

    def all_forbidden_columns(self, present_columns: list[str]) -> list[str]:
        """The full forbidden set for a concrete table.

        The static list from schema.yaml, plus every sublibrary column actually
        present. Computed per table because the sublibrary columns are not
        enumerable from the dataset card.
        """
        explicit = set(self.forbidden_features)
        detected = {c for c in present_columns if self.is_sublibrary_column(c)}
        return sorted(explicit | detected)

    # -- labels -------------------------------------------------------------
    def label(self, key: str) -> str:
        return str(self._raw["labels"][key])

    @property
    def label_rules(self) -> dict[str, Any]:
        return dict(self._raw["label_rules"])

    @property
    def training_labels(self) -> list[str]:
        return [str(x) for x in self._raw["training_labels"]]

    # -- sequence -----------------------------------------------------------
    @property
    def alphabet(self) -> str:
        return str(self._raw["sequence"]["alphabet"])

    @property
    def min_length(self) -> int:
        return int(self._raw["sequence"]["min_length"])

    @property
    def max_length(self) -> int:
        return int(self._raw["sequence"]["max_length"])

    # -- files --------------------------------------------------------------
    @property
    def main_table_name(self) -> str:
        return str(self._raw["files"]["main_table"]["name"])

    @property
    def read_counts_name(self) -> str:
        return str(self._raw["files"]["read_counts"]["name"])

    @property
    def raw(self) -> dict[str, Any]:
        return self._raw


def load_schema(path: Path | None = None) -> SchemaConfig:
    """Load configs/schema.yaml as a :class:`SchemaConfig`."""
    return SchemaConfig(_read_yaml(path or CONFIG_DIR / "schema.yaml"))
