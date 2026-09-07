"""Unified dataset wrapper for handcrafted and future PLM embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from src.embedding_cache import EmbeddingCache


DEFAULT_ID_COLUMN = "#ONU ID"


@dataclass(frozen=True)
class EmbeddingDatasetStatus:
    """Availability summary for configured dataset inputs."""

    labels: bool
    splits: bool
    handcrafted_features: bool
    embeddings: dict[str, bool]


def _default_sequence_loader() -> pd.DataFrame:
    from src.clustering import ID_COLUMN, SEQUENCE_COLUMN, load_labeled_sequences_stripped

    frame = load_labeled_sequences_stripped()
    return frame.rename(columns={ID_COLUMN: DEFAULT_ID_COLUMN, SEQUENCE_COLUMN: "sequence"})


class EmbeddingDataset:
    """Load labels, splits, handcrafted features, and optional PLM embeddings.

    Embeddings are looked up by sequence-content hash against each model's
    cache manifest (see ``src.embedding_cache``), never by row position, so
    labels/splits can be re-sorted or re-split without invalidating the
    cache (README.md P1). Missing embedding files or unresolved sequences
    are represented by empty/NaN rows unless callers request strict
    loading. No embedding generation is attempted.
    """

    def __init__(
        self,
        *,
        labels_path: str | Path,
        splits_path: str | Path,
        handcrafted_features_path: str | Path | None = None,
        embedding_cache: EmbeddingCache | None = None,
        embedding_models: Iterable[str] = (),
        id_column: str = DEFAULT_ID_COLUMN,
        sequence_loader: Callable[[], pd.DataFrame] | None = None,
    ) -> None:
        self.labels_path = Path(labels_path)
        self.splits_path = Path(splits_path)
        self.handcrafted_features_path = (
            Path(handcrafted_features_path) if handcrafted_features_path is not None else None
        )
        self.embedding_cache = embedding_cache
        self.embedding_models = tuple(embedding_models)
        self.id_column = id_column
        self._sequence_loader = sequence_loader or _default_sequence_loader
        self._sequences_by_id_cache: dict[str, str] | None = None

    def status(self) -> EmbeddingDatasetStatus:
        """Return availability of configured dataset inputs."""

        embeddings = {
            model_name: self._embedding_exists(model_name)
            for model_name in self.embedding_models
        }
        return EmbeddingDatasetStatus(
            labels=self.labels_path.exists(),
            splits=self.splits_path.exists(),
            handcrafted_features=(
                self.handcrafted_features_path is not None
                and self.handcrafted_features_path.exists()
            ),
            embeddings=embeddings,
        )

    def load_labels(self) -> pd.DataFrame:
        """Load the frozen labels table."""

        return self._read_dataframe(self.labels_path)

    def load_splits(self) -> pd.DataFrame:
        """Load the frozen split table."""

        return self._read_dataframe(self.splits_path)

    def load_handcrafted_features(self, *, required: bool = False) -> pd.DataFrame:
        """Load precomputed handcrafted features if configured."""

        if self.handcrafted_features_path is None:
            if required:
                raise FileNotFoundError("No handcrafted feature path was configured.")
            return pd.DataFrame()
        if not self.handcrafted_features_path.exists():
            if required:
                raise FileNotFoundError(
                    f"Handcrafted feature table not found: {self.handcrafted_features_path}"
                )
            return pd.DataFrame()
        return self._read_dataframe(self.handcrafted_features_path)

    def load_embeddings(
        self,
        model_name: str,
        ids: Iterable[str] | None = None,
        *,
        required: bool = False,
        extension: str = ".npy",
    ) -> pd.DataFrame:
        """Load future cached embeddings for the given row IDs, hash-aligned.

        Sequences for ``ids`` (default: every ID in the labels table) are
        resolved through the configured sequence loader and matched to
        cache rows by content hash - never by position in the underlying
        cache array, so the result is correct regardless of how the cache
        or the labels table happen to be ordered.
        """

        if self.embedding_cache is None:
            if required:
                raise FileNotFoundError("No embedding cache was configured.")
            return pd.DataFrame()

        entry = self.embedding_cache.lookup(model_name, extension=extension)
        if not entry.exists or not entry.manifest_exists:
            if required:
                raise FileNotFoundError(f"Embedding cache not found: {entry.embedding_path}")
            return pd.DataFrame()

        resolved_ids = list(ids) if ids is not None else list(self._sequences_by_id().keys())
        sequences_by_id = self._sequences_by_id()
        missing_ids = [row_id for row_id in resolved_ids if row_id not in sequences_by_id]
        if missing_ids:
            preview = missing_ids[:5]
            raise KeyError(
                f"{len(missing_ids)} id(s) have no known sequence, cannot resolve "
                f"embedding cache rows: {preview}"
                f"{'...' if len(missing_ids) > 5 else ''}"
            )
        sequences = [sequences_by_id[row_id] for row_id in resolved_ids]

        row_indices = self.embedding_cache.resolve_row_indices(model_name, sequences)
        missing_sequences = sorted({seq for seq, idx in row_indices.items() if idx is None})
        if missing_sequences and required:
            raise KeyError(
                f"{len(missing_sequences)} sequence(s) missing from '{model_name}' "
                "embedding cache."
            )

        array = self._load_embedding_array(entry.embedding_path)
        aligned = np.full((len(resolved_ids), array.shape[1]), np.nan, dtype=np.float32)
        for row_position, sequence in enumerate(sequences):
            row_index = row_indices[sequence]
            if row_index is not None:
                aligned[row_position] = array[row_index]

        columns = [f"{model_name}_embedding_{index}" for index in range(array.shape[1])]
        result = pd.DataFrame(aligned, columns=columns)
        result.insert(0, self.id_column, resolved_ids)
        return result

    def load_all_embeddings(
        self,
        ids: Iterable[str] | None = None,
        *,
        required: bool = False,
        extension: str = ".npy",
    ) -> dict[str, pd.DataFrame]:
        """Load all configured embedding tables."""

        return {
            model_name: self.load_embeddings(
                model_name,
                ids,
                required=required,
                extension=extension,
            )
            for model_name in self.embedding_models
        }

    def to_frame(
        self,
        *,
        include_handcrafted: bool = True,
        include_embeddings: bool = True,
    ) -> pd.DataFrame:
        """Return one joined dataframe for labels, splits, and available features."""

        labels = self.load_labels()
        splits = self.load_splits()
        frame = self._merge_splits(labels, splits)

        if include_handcrafted:
            handcrafted = self.load_handcrafted_features(required=False)
            frame = self._append_aligned_features(frame, handcrafted)

        if include_embeddings:
            ids = frame[self.id_column].tolist() if self.id_column in frame.columns else None
            for model_name, embeddings in self.load_all_embeddings(ids, required=False).items():
                if not embeddings.empty:
                    frame = self._append_aligned_features(frame, embeddings, prefix=model_name)
        return frame

    def _sequences_by_id(self) -> dict[str, str]:
        if self._sequences_by_id_cache is None:
            sequence_frame = self._sequence_loader()
            self._sequences_by_id_cache = dict(
                zip(sequence_frame[self.id_column], sequence_frame["sequence"])
            )
        return self._sequences_by_id_cache

    def _embedding_exists(self, model_name: str) -> bool:
        if self.embedding_cache is None:
            return False
        entry = self.embedding_cache.lookup(model_name)
        return entry.exists and entry.manifest_exists

    def _merge_splits(self, labels: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
        if {"split", "fold"}.issubset(labels.columns):
            return labels.copy()
        if self.id_column not in labels.columns or self.id_column not in splits.columns:
            raise KeyError(f"Cannot join labels and splits without '{self.id_column}'.")
        split_columns = [
            column
            for column in (self.id_column, "cluster_id", "fold", "split")
            if column in splits.columns
        ]
        return labels.merge(splits[split_columns], on=self.id_column, how="left")

    def _append_aligned_features(
        self,
        frame: pd.DataFrame,
        features: pd.DataFrame,
        *,
        prefix: str | None = None,
    ) -> pd.DataFrame:
        if features.empty:
            return frame
        feature_frame = features.copy()
        if self.id_column in feature_frame.columns and self.id_column in frame.columns:
            return frame.merge(feature_frame, on=self.id_column, how="left")
        if len(feature_frame) != len(frame):
            raise ValueError(
                "Feature table row count does not align with labels: "
                f"{len(feature_frame)} features vs {len(frame)} labels."
            )
        if prefix:
            feature_frame = feature_frame.add_prefix(f"{prefix}__")
        return pd.concat(
            [frame.reset_index(drop=True), feature_frame.reset_index(drop=True)],
            axis=1,
        )

    @staticmethod
    def _load_embedding_array(path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            array = np.load(path, allow_pickle=False)
        else:
            array = pd.read_parquet(path).to_numpy()
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D embedding matrix in {path}, found shape {array.shape}.")
        return array

    @staticmethod
    def _read_dataframe(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Dataset artifact not found: {path}")
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        if path.suffix == ".csv":
            return pd.read_csv(path)
        if path.suffix == ".tsv":
            return pd.read_csv(path, sep="\t")
        if path.suffix == ".npy":
            array = np.load(path, allow_pickle=False)
            return pd.DataFrame(array)
        raise ValueError(f"Unsupported dataset artifact extension: {path.suffix}")
