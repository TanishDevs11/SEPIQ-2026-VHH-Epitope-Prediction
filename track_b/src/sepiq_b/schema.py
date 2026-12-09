"""Typed access to ``configs/schema.yaml`` — the only place physical column
names are allowed to exist.

**The rule this module enforces.** The dataset card and the shipped CSV
disagree about how the columns are spelled: the card documents ``Sequence``,
``Label``, ``Binary Label``, ``Total``, ``Cluster size``,
``Background IE-score`` and ``Target IE-score``, while the files carry
``sequence``, ``label``, ``binary_label``, ``total``, ``Cluster_size``,
``background_IE_score`` and ``target_IE_score``. Code that hard-codes either
spelling breaks when the other one shows up, and the failure is quiet: a
missing column reads as "feature absent", not "wrong name".

So nothing outside this module names a physical column. Every call site asks
for a **logical** name -- ``schema.column("sequence")`` -- and this module
resolves it. A typo raises ``KeyError`` at the call site instead of returning
``None`` deep inside a gate.

The card's spelling is kept as :meth:`SchemaConfig.card_alias`, so the
documentation trail from the card to the code survives the rename and G1 can
report the discrepancy explicitly.

This module deliberately imports nothing from the package's ``__init__``
at import time: ``__init__`` imports *it*, and the config directory is
resolved lazily inside :func:`default_schema_path` to keep that one-way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

__all__ = ["SchemaConfig", "load_schema", "default_schema_path", "read_yaml"]


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} did not parse to a mapping")
    return loaded


def default_schema_path() -> Path:
    """``configs/schema.yaml``.

    The import is deliberately inside the function: ``sepiq_b/__init__`` owns
    the path constants and imports this module, so importing it at module
    scope here would be a cycle.
    """
    from . import CONFIG_DIR

    return CONFIG_DIR / "schema.yaml"


class SchemaConfig:
    """Typed accessors over ``configs/schema.yaml``.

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

    @property
    def headers_read_date(self) -> str:
        """When the real CSV headers were read, or ``UNKNOWN``."""
        return str(self._raw.get("headers_read_date", "UNKNOWN"))

    # -- columns ------------------------------------------------------------
    @property
    def logical_names(self) -> list[str]:
        return sorted(self._raw["columns"])

    def column(self, key: str) -> str:
        """The REAL CSV header for a logical column name.

        This is the only sanctioned way to turn a logical name into a string
        that indexes a DataFrame.
        """
        columns = self._raw["columns"]
        if key not in columns:
            raise KeyError(
                f"no column named {key!r} in schema.yaml; known keys: "
                f"{sorted(columns)}"
            )
        return str(columns[key])

    def card_alias(self, key: str) -> str:
        """The dataset card's display name for a logical column.

        Documentation only -- this string does not appear in the files. Falls
        back to the real header when the card does not name the column.
        """
        aliases = self._raw.get("card_aliases", {})
        return str(aliases.get(key, self.column(key)))

    @property
    def card_aliases(self) -> dict[str, str]:
        return {key: self.card_alias(key) for key in self._raw["columns"]}

    def renamed_columns(self) -> dict[str, str]:
        """``{card name: real header}`` for every column the two disagree on.

        What G1 reports so that a reader comparing this repo against the
        dataset card is told about the re-spelling rather than discovering it.
        """
        return {
            self.card_alias(key): self.column(key)
            for key in self._raw["columns"]
            if self.card_alias(key) != self.column(key)
        }

    @property
    def required_columns(self) -> list[str]:
        return [str(c) for c in self._raw["required_columns"]]

    @property
    def allowed_feature_source_columns(self) -> list[str]:
        """Columns a feature may legitimately be derived from.

        One item: the sequence. Everything else in the table is an assay
        readout, a target, or the CV grouping variable.
        """
        return [str(c) for c in self._raw.get("allowed_feature_source_columns", [])]

    # -- the forbidden set --------------------------------------------------
    @property
    def forbidden_features(self) -> list[str]:
        return [str(c) for c in self._raw["forbidden_features"]]

    @property
    def forbidden_read_count_columns(self) -> list[str]:
        """Every column of ``NGS_read_count_table.csv``.

        That file is the rawest form of the panning signal the IE-scores are
        computed from. It is permitted for ANALYSIS and forbidden as model
        input, so its columns join the forbidden set unconditionally -- not
        only when the read-count table happens to be the frame in hand.
        """
        return [str(c) for c in self._raw.get("forbidden_read_count_columns", [])]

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

        Three sources, unioned: the static list from ``schema.yaml``, every
        column of the read-count table, and every sublibrary-shaped column
        actually present. The last is computed per table because the dataset
        card describes the sublibrary naming *scheme* rather than enumerating
        the columns, so they can only be found by pattern.
        """
        explicit = set(self.forbidden_features)
        read_counts = set(self.forbidden_read_count_columns)
        detected = {c for c in present_columns if self.is_sublibrary_column(c)}
        return sorted(explicit | read_counts | detected)

    # -- files --------------------------------------------------------------
    @property
    def main_table_name(self) -> str:
        return str(self._raw["files"]["main_table"]["name"])

    @property
    def read_counts_name(self) -> str:
        return str(self._raw["files"]["read_counts"]["name"])

    @property
    def read_counts_forbidden_as_features(self) -> bool:
        return bool(
            self._raw["files"]["read_counts"].get("forbidden_as_features", True)
        )

    @property
    def expected_n_rows(self) -> int | None:
        value = self._raw["files"]["main_table"].get("n_rows")
        return int(value) if value is not None else None

    # -- labels -------------------------------------------------------------
    def label(self, key: str) -> str:
        return str(self._raw["labels"][key])

    @property
    def label_rules(self) -> dict[str, Any]:
        return dict(self._raw["label_rules"])

    @property
    def training_labels(self) -> list[str]:
        return [str(x) for x in self._raw["training_labels"]]

    # -- rows with no cluster ------------------------------------------------
    @property
    def singleton_group_prefix(self) -> str:
        """Prefix for the group id given to a row with no cluster.

        Such rows are never dropped: each becomes its own group, so a grouped
        split treats it as its own cluster. See ``splits.assign_group_ids``.
        """
        return str(
            self._raw.get("missing_cluster", {}).get(
                "singleton_group_prefix", "singleton_"
            )
        )

    @property
    def expected_n_missing_cluster_rows(self) -> int | None:
        value = self._raw.get("missing_cluster", {}).get("expected_n_rows")
        return int(value) if value is not None else None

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

    @property
    def raw(self) -> dict[str, Any]:
        return self._raw


def load_schema(path: Path | None = None) -> SchemaConfig:
    """Load ``configs/schema.yaml`` as a :class:`SchemaConfig`."""
    return SchemaConfig(read_yaml(path or default_schema_path()))
