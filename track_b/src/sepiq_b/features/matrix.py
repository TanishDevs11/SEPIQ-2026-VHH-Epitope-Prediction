"""The one function every model's features come through, and its enforcement.

This module exists to make target leakage structurally impossible rather than
merely discouraged.

The hazard, restated because it is the main modelling risk in this project: the
dataset card's label rules make ``Label`` a **deterministic function** of
``Background IE-score`` and ``Target IE-score``. Those are panning-assay
readouts that cannot exist for a held-out sequence. ``Total`` and the
sublibrary counts come from the same experiment, and ``#ONU ID`` is assigned in
descending read-count order, so the identifier itself encodes ``Total``. A
model given any of them scores near-perfectly in cross-validation and is
worthless.

Two layers of defence, in this order:

1. **Projection.** :func:`build_feature_matrix` extracts the sequence column
   and hands the *builders a Series of strings*, never the DataFrame. A feature
   builder therefore cannot read a forbidden column even if it tried: the
   column is not in scope. This is the layer that actually prevents leakage.
2. **Assertion.** The resulting feature names are checked against the forbidden
   set, and the input frame's columns are checked to confirm the forbidden set
   was computed over the real headers (including sublibrary columns, which are
   detected by pattern since the card does not enumerate them). This is the
   layer that catches a future refactor that bypasses layer 1.

``tests/test_forbidden_features.py`` deliberately injects a forbidden column
and asserts the failure, so the enforcement cannot silently rot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from .. import SchemaConfig, load_pipeline_config, load_schema


class ForbiddenFeatureError(RuntimeError):
    """A forbidden (leakage-bearing) column reached, or nearly reached, a model."""


@dataclass
class FeatureMatrix:
    """An assembled feature matrix plus the provenance to interpret it."""

    X: Any  # np.ndarray or scipy.sparse matrix
    names: list[str]
    blocks: dict[str, tuple[int, int]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.X.shape)  # type: ignore[return-value]

    @property
    def is_sparse(self) -> bool:
        return sparse.issparse(self.X)

    def block(self, name: str) -> Any:
        """The sub-matrix for one block, e.g. ``"physchem"``."""
        if name not in self.blocks:
            raise KeyError(f"no block {name!r}; have {sorted(self.blocks)}")
        start, stop = self.blocks[name]
        return self.X[:, start:stop]

    def dense(self) -> np.ndarray:
        return np.asarray(self.X.todense()) if self.is_sparse else np.asarray(self.X)

    def to_frame(self) -> pd.DataFrame:
        """Dense DataFrame, for SHAP and for small-matrix inspection.

        Refuses on a wide sparse matrix instead of exhausting memory: a 4,096-
        column densification over 1.8M rows is ~30 GB.
        """
        n_rows, n_cols = self.shape
        if self.is_sparse and n_rows * n_cols > 50_000_000:
            raise MemoryError(
                f"refusing to densify a {n_rows:,}x{n_cols:,} sparse matrix "
                "(~{:.0f} GB). Select a block or a row subset first.".format(
                    n_rows * n_cols * 4 / 1e9
                )
            )
        return pd.DataFrame(self.dense(), columns=self.names)

    def content_hash(self) -> str:
        """Stable digest of the matrix, for G4's determinism check."""
        import hashlib

        digest = hashlib.sha256()
        digest.update("|".join(self.names).encode("utf-8"))
        if self.is_sparse:
            csr = self.X.tocsr()
            csr.sort_indices()
            for part in (csr.data, csr.indices, csr.indptr):
                digest.update(np.ascontiguousarray(part).tobytes())
        else:
            digest.update(np.ascontiguousarray(self.X).tobytes())
        return digest.hexdigest()


# ---------------------------------------------------------------------------
# Enforcement
# ---------------------------------------------------------------------------


def forbidden_columns_for(
    frame_columns: Sequence[str], schema: SchemaConfig | None = None
) -> list[str]:
    """The forbidden set for a concrete table.

    The static list from ``configs/schema.yaml`` plus every sublibrary column
    actually present. Computed per table because the dataset card describes the
    sublibrary naming *scheme* rather than enumerating the columns, so they can
    only be found by pattern.
    """
    schema = schema or load_schema()
    return schema.all_forbidden_columns(list(frame_columns))


def assert_no_forbidden_features(
    feature_names: Sequence[str],
    frame_columns: Sequence[str] | None = None,
    schema: SchemaConfig | None = None,
) -> None:
    """Raise if any feature name collides with a forbidden column name.

    Called by :func:`build_feature_matrix` on every build, and callable
    directly by any code path that assembles features another way.
    """
    schema = schema or load_schema()
    columns = list(frame_columns) if frame_columns is not None else []
    forbidden = set(forbidden_columns_for(columns, schema)) | set(
        schema.forbidden_features
    )

    offenders = sorted(set(feature_names) & forbidden)
    if offenders:
        raise ForbiddenFeatureError(
            "Forbidden column(s) reached the feature matrix: "
            f"{offenders}.\n"
            "These are panning-assay readouts (or an identifier that encodes "
            "one) and cannot exist for a held-out sequence, so using them is "
            "target leakage. See configs/schema.yaml:forbidden_features and "
            "SPEC.md section 3."
        )

    # Also catch a sublibrary-shaped name that is not in the static list, which
    # is how a *new* sublibrary column in a future data release would slip in.
    sublibrary_offenders = sorted(
        name for name in feature_names if schema.is_sublibrary_column(name)
    )
    if sublibrary_offenders:
        raise ForbiddenFeatureError(
            "Sublibrary-shaped feature name(s) reached the feature matrix: "
            f"{sublibrary_offenders}. Per-sublibrary read counts are assay "
            "readouts and are forbidden as features."
        )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

DEFAULT_BLOCKS = ("aac", "dpc", "physchem", "kmer", "cdr")


def build_feature_matrix(
    frame: pd.DataFrame,
    schema: SchemaConfig | None = None,
    config: dict[str, Any] | None = None,
    blocks: Sequence[str] | None = None,
) -> FeatureMatrix:
    """Build the feature matrix for ``frame``, from the sequence column ONLY.

    Parameters
    ----------
    frame:
        The corpus. Only the sequence column is read; the rest is used solely
        to compute the forbidden set for the assertion layer.
    blocks:
        Which blocks to include. Defaults to whatever
        ``configs/pipeline.yaml: features`` enables. Useful for the G4
        baselines, which need e.g. ``["physchem"]`` or ``["aac"]`` alone.

    Raises
    ------
    ForbiddenFeatureError
        If a forbidden column name reaches the feature set.
    """
    from .aa_composition import aa_composition, dipeptide_composition, physicochemical
    from .cdr import cdr_features
    from .kmer import collision_report, hashed_kmer_counts

    schema = schema or load_schema()
    config = config or load_pipeline_config()
    feature_config = config.get("features", {})

    sequence_column = schema.column("sequence")
    if sequence_column not in frame.columns:
        raise KeyError(
            f"frame has no {sequence_column!r} column; features are derived "
            "from the sequence alone and there is nothing else to use."
        )

    # LAYER 1 -- PROJECTION. Builders receive strings, never the DataFrame, so
    # a forbidden column is not merely disallowed, it is out of scope.
    sequences = frame[sequence_column].astype(str).tolist()

    requested = list(blocks) if blocks is not None else [
        name
        for name in DEFAULT_BLOCKS
        if _block_enabled(name, feature_config)
    ]

    parts: list[Any] = []
    names: list[str] = []
    layout: dict[str, tuple[int, int]] = {}
    provenance: dict[str, Any] = {
        "n_sequences": len(sequences),
        "blocks_requested": requested,
        "sequence_column": sequence_column,
    }

    for block in requested:
        if block == "aac":
            part, part_names = aa_composition(sequences)
        elif block == "dpc":
            part, part_names = dipeptide_composition(sequences)
        elif block == "physchem":
            part, part_names = physicochemical(sequences)
        elif block == "kmer":
            kmer_config = feature_config.get("kmer", {})
            widths = kmer_config.get("k", [3])
            n_hash = int(kmer_config.get("n_hash_features", 4096))
            part, part_names = hashed_kmer_counts(
                sequences, k=widths, n_features=n_hash
            )
            provenance["kmer_collisions"] = collision_report(
                k=int(widths[0] if isinstance(widths, list) else widths),
                n_features=n_hash,
            )
        elif block == "cdr":
            prefer = bool(feature_config.get("cdr", {}).get("prefer_anarci", True))
            part, part_names, cdr_provenance = cdr_features(
                sequences, prefer_anarci=prefer
            )
            provenance["cdr"] = cdr_provenance
        else:
            raise ValueError(
                f"unknown feature block {block!r}; known: {sorted(DEFAULT_BLOCKS)}"
            )

        start = len(names)
        parts.append(part)
        names.extend(part_names)
        layout[block] = (start, len(names))

    if not parts:
        raise ValueError(
            "no feature blocks enabled; check configs/pipeline.yaml: features "
            "or pass blocks=[...] explicitly"
        )

    # LAYER 2 -- ASSERTION. Catches a future refactor that bypasses layer 1.
    assert_no_forbidden_features(names, frame.columns, schema)

    use_sparse = any(sparse.issparse(part) for part in parts)
    if use_sparse:
        X = sparse.hstack(
            [part if sparse.issparse(part) else sparse.csr_matrix(part) for part in parts],
            format="csr",
        )
    else:
        X = np.hstack([np.asarray(part) for part in parts])

    provenance["n_features"] = int(X.shape[1])
    provenance["sparse"] = bool(use_sparse)
    provenance["forbidden_columns_in_source"] = forbidden_columns_for(
        frame.columns, schema
    )

    return FeatureMatrix(X=X, names=names, blocks=layout, provenance=provenance)


def _block_enabled(block: str, feature_config: dict[str, Any]) -> bool:
    """Read a block's on/off switch from ``configs/pipeline.yaml``."""
    mapping = {
        "aac": "aa_composition",
        "dpc": "dipeptide",
        "physchem": "physicochemical",
    }
    if block in mapping:
        return bool(feature_config.get(mapping[block], True))
    if block in ("kmer", "cdr"):
        section = feature_config.get(block, {})
        if isinstance(section, dict):
            return bool(section.get("enabled", True))
        return bool(section)
    return False


# ---------------------------------------------------------------------------
# Baseline feature sets, for G4
# ---------------------------------------------------------------------------


def length_only_matrix(
    frame: pd.DataFrame, schema: SchemaConfig | None = None
) -> FeatureMatrix:
    """Sequence length alone -- the weakest non-trivial baseline.

    Worth computing because on many sequence tasks length alone is
    surprisingly predictive, and a model that fails to beat it has learned
    nothing of interest.
    """
    schema = schema or load_schema()
    sequences = frame[schema.column("sequence")].astype(str)
    X = sequences.str.len().to_numpy(dtype=np.float32).reshape(-1, 1)
    names = ["length"]
    assert_no_forbidden_features(names, frame.columns, schema)
    return FeatureMatrix(X=X, names=names, blocks={"length": (0, 1)})
