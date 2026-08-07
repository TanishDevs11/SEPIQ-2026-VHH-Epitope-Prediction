"""Unified dataset wrapper for handcrafted and future PLM embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


class EmbeddingDataset:
    """Load labels, splits, handcrafted features, and optional PLM embeddings.

    Missing embedding files are represented by empty dataframes unless callers
    request strict loading. No embedding generation is attempted.
    """

    def __init__(
        self,
        *,
        labels_path: str | Path,
        splits_path: str | Path,
        handcrafted_features_path: str | Path | None = None,
        embedding_cache: EmbeddingCache | None = None,
        embedding_models: Iterable[str] = (),
        dataset_id: str = "labels",
        id_column: str = DEFAULT_ID_COLUMN,
    ) -> None:
        self.labels_path = Path(labels_path)
        self.splits_path = Path(splits_path)
        self.handcrafted_features_path = (
            Path(handcrafted_features_path) if handcrafted_features_path is not None else None
        )
        self.embedding_cache = embedding_cache
        self.embedding_models = tuple(embedding_models)
        self.dataset_id = dataset_id
        self.id_column = id_column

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
        *,
        required: bool = False,
        extension: str = ".npy",
    ) -> pd.DataFrame:
        """Load cached embeddings if present."""

        if self.embedding_cache is None:
            if required:
                raise FileNotFoundError("No embedding cache was configured.")
            return pd.DataFrame()

        entry = self.embedding_cache.model_entry(
            model_name,
            self.dataset_id,
            extension=extension,
        )
        if not entry.exists:
            legacy_entry = self.embedding_cache.lookup(
                model_name,
                self.dataset_id,
                extension=extension,
            )
            if legacy_entry.exists:
                return self._load_embedding_matrix(
                    legacy_entry.embedding_path,
                    model_name,
                    ids_path=None,
                )
        if not entry.exists:
            if required:
                raise FileNotFoundError(f"Embedding cache not found: {entry.embedding_path}")
            return pd.DataFrame()

        return self._load_embedding_matrix(entry.embedding_path, model_name, ids_path=entry.ids_path)

    def load_all_embeddings(
        self,
        *,
        required: bool = False,
        extension: str = ".npy",
    ) -> dict[str, pd.DataFrame]:
        """Load all configured embedding tables."""

        return {
            model_name: self.load_embeddings(
                model_name,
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
            for model_name, embeddings in self.load_all_embeddings(required=False).items():
                if not embeddings.empty:
                    frame = self._append_aligned_features(frame, embeddings, prefix=model_name)
        return frame

    def feature_matrix(
        self,
        *,
        feature_set: str,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """Return a feature matrix for ``handcrafted``, ``plm``, or ``combined``."""

        if feature_set not in {"handcrafted", "plm", "combined"}:
            raise ValueError("feature_set must be one of: handcrafted, plm, combined.")
        frames: list[pd.DataFrame] = []
        if feature_set in {"handcrafted", "combined"}:
            frames.append(self.load_handcrafted_features(required=True))
        if feature_set in {"plm", "combined"}:
            if model_name is None:
                raise ValueError("model_name is required for PLM feature sets.")
            frames.append(self.load_embeddings(model_name, required=True))
        if not frames:
            return pd.DataFrame()

        labels = self.load_labels()
        aligned: list[pd.DataFrame] = []
        for frame in frames:
            if self.id_column in frame.columns and self.id_column in labels.columns:
                merged = labels[[self.id_column]].merge(frame, on=self.id_column, how="left")
                aligned.append(merged.drop(columns=[self.id_column]))
            else:
                if len(frame) != len(labels):
                    raise ValueError(
                        "Feature table row count does not align with labels: "
                        f"{len(frame)} features vs {len(labels)} labels."
                    )
                aligned.append(frame.reset_index(drop=True))
        return pd.concat(aligned, axis=1)

    def _embedding_exists(self, model_name: str) -> bool:
        if self.embedding_cache is None:
            return False
        return (
            self.embedding_cache.model_entry(model_name, self.dataset_id).exists
            or self.embedding_cache.lookup(model_name, self.dataset_id).exists
        )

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

    def _load_embedding_matrix(
        self,
        path: Path,
        model_name: str,
        *,
        ids_path: Path | None,
    ) -> pd.DataFrame:
        if path.suffix == ".npy":
            array = np.load(path, allow_pickle=False)
            if array.ndim != 2:
                raise ValueError(
                    f"Expected a 2D embedding matrix in {path}, found shape {array.shape}."
                )
            frame = pd.DataFrame(
                array,
                columns=[f"{model_name}_embedding_{index}" for index in range(array.shape[1])],
            )
        else:
            frame = self._read_dataframe(path)
        if ids_path is not None and ids_path.exists() and self.id_column not in frame.columns:
            ids = pd.read_csv(ids_path)
            if self.id_column in ids.columns:
                if len(ids) != len(frame):
                    raise ValueError(
                        f"Embedding IDs in {ids_path} do not align with {path}: "
                        f"{len(ids)} ids vs {len(frame)} embeddings."
                    )
                frame.insert(0, self.id_column, ids[self.id_column].astype(str).to_numpy())
        return frame
