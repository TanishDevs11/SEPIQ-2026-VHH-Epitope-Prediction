"""Generate handcrafted sequence features from frozen labels data.

This module reads the processed ``labels.parquet`` dataset, attaches the
corresponding tail-stripped amino acid sequences, computes reusable classical
sequence features, and prints the resulting feature table summary to stdout.
It intentionally does not write feature outputs to disk.

``labels.parquet`` (Phase 2, `src/labels.py`) carries no `sequence` column by
design - it is a per-competitor label table keyed on clone ID, not a sequence
export. Sequences are joined back from `data/raw/` on `ID_COLUMN` via
`src.clustering.load_labeled_sequences_stripped()`, which also strips the
universal C-terminal 6xHis vector tail established in Phase 1.5
(`src/clustering.py::strip_vector_tail`) before any descriptor is computed.
Skipping this would silently contaminate every physicochemical descriptor
(molecular weight, pI, GRAVY, aromaticity, instability index) with a constant
6-residue vector artifact rather than real repertoire signal - the same
reasoning Phase 1.5 already established for clustering, reused here rather
than re-derived, per the project's single-source-of-truth convention.
"""

from pathlib import Path
from typing import Iterable

import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from src.clustering import ID_COLUMN, SEQUENCE_COLUMN, load_labeled_sequences_stripped


def get_labels_path() -> Path:
    """Return the expected frozen processed labels dataset path."""
    return (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "labels.parquet"
    )


def attach_stripped_sequences(labels: pd.DataFrame) -> pd.DataFrame:
    """Join tail-stripped sequences onto the labels frame by clone ID.

    Args:
        labels: Loaded ``labels.parquet`` frame (no ``sequence`` column).

    Returns:
        ``labels`` with a new ``sequence`` column: the tail-stripped amino
        acid sequence for each labeled clone.

    Raises:
        ValueError: If any row fails to find a matching sequence - would
            indicate ``labels.parquet`` and ``data/raw/`` have drifted out of
            alignment, which should never happen since both are keyed on the
            same labeled-clone definition (``binary_label`` not null).
    """
    sequences = load_labeled_sequences_stripped()
    merged = labels.merge(sequences, on=ID_COLUMN, how="left")
    missing = merged[SEQUENCE_COLUMN].isna().sum()
    if missing:
        raise ValueError(
            f"{missing} labeled clone(s) have no matching sequence in data/raw/ - "
            "labels.parquet and data/raw/ have drifted out of alignment."
        )
    return merged


def standard_amino_acids() -> tuple[str, ...]:
    """Return the 20 standard amino acids in stable feature-column order."""
    return (
        "A",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "I",
        "K",
        "L",
        "M",
        "N",
        "P",
        "Q",
        "R",
        "S",
        "T",
        "V",
        "W",
        "Y",
    )


def residue_groups() -> dict[str, set[str]]:
    """Return residue groups used for physicochemical count features."""
    return {
        "positive": {"H", "K", "R"},
        "negative": {"D", "E"},
        "aromatic": {"F", "W", "Y"},
        "hydrophobic": {"A", "I", "L", "M", "F", "W", "V", "Y"},
        "polar": {"C", "D", "E", "H", "K", "N", "Q", "R", "S", "T"},
    }


def load_labels(path: Path) -> pd.DataFrame:
    """Load the frozen processed labels dataset.

    Args:
        path: Path to ``labels.parquet``.

    Returns:
        The loaded labels dataframe.

    Raises:
        FileNotFoundError: If the expected labels dataset is absent.
    """
    if not path.exists():
        raise FileNotFoundError(
            "Processed labels dataset not found at "
            f"{path}. Run the earlier pipeline phases that create "
            "data/processed/labels.parquet before feature extraction."
        )
    return pd.read_parquet(path)


def validate_sequence_column(df: pd.DataFrame, column: str = "sequence") -> None:
    """Validate that a dataframe contains a usable sequence column.

    Args:
        df: Labels dataframe to validate.
        column: Expected sequence column name.

    Raises:
        KeyError: If the sequence column is absent.
        ValueError: If any sequences are missing or empty.
    """
    if column not in df.columns:
        available_columns = ", ".join(df.columns.astype(str))
        raise KeyError(
            f"Expected sequence column '{column}' in labels dataset. "
            f"Available columns: {available_columns}"
        )

    sequences = df[column]
    if sequences.isna().any():
        missing_count = int(sequences.isna().sum())
        raise ValueError(f"Found {missing_count:,} missing sequence values.")

    empty_mask = sequences.astype(str).str.strip().eq("")
    if empty_mask.any():
        empty_count = int(empty_mask.sum())
        raise ValueError(f"Found {empty_count:,} empty sequence values.")


def validate_standard_amino_acids(
    df: pd.DataFrame,
    column: str = "sequence",
) -> None:
    """Validate that all sequences use the 20 standard amino acids.

    Args:
        df: Labels dataframe containing sequences.
        column: Name of the sequence column.

    Raises:
        ValueError: If any sequence contains non-standard residue symbols.
    """
    allowed_residues = set(standard_amino_acids())
    invalid_residues = sorted(
        {
            residue
            for sequence in df[column].astype(str)
            for residue in normalize_sequence(sequence)
            if residue not in allowed_residues
        }
    )

    if invalid_residues:
        residues = ", ".join(invalid_residues)
        raise ValueError(
            "Found non-standard amino acid residues in sequence column: "
            f"{residues}"
        )


def normalize_sequence(sequence: str) -> str:
    """Return an uppercase amino acid sequence with whitespace removed."""
    return sequence.strip().upper()


def residue_frequencies(
    sequence: str,
    amino_acids: Iterable[str],
) -> dict[str, float]:
    """Compute normalized amino acid frequencies for one sequence.

    Args:
        sequence: Amino acid sequence.
        amino_acids: Residues to include as output features.

    Returns:
        Mapping from ``aa_<residue>_frequency`` to normalized frequency.
    """
    sequence_length = len(sequence)
    return {
        f"aa_{amino_acid}_frequency": sequence.count(amino_acid) / sequence_length
        for amino_acid in amino_acids
    }


def physicochemical_counts(
    sequence: str,
    groups: dict[str, set[str]],
) -> dict[str, int | float]:
    """Compute residue group counts and normalized fractions for one sequence.

    Args:
        sequence: Amino acid sequence.
        groups: Mapping of feature group names to residue sets.

    Returns:
        Mapping of count and fraction feature names to values.
    """
    sequence_length = len(sequence)
    features: dict[str, int | float] = {}

    for group_name, residues in groups.items():
        count = sum(1 for residue in sequence if residue in residues)
        features[f"{group_name}_residue_count"] = count
        features[f"{group_name}_residue_fraction"] = count / sequence_length

    return features


def basic_sequence_features(sequence: str) -> dict[str, int | float]:
    """Compute basic Biopython sequence descriptor features.

    Args:
        sequence: Amino acid sequence.

    Returns:
        Mapping of basic sequence feature names to values.
    """
    analysis = ProteinAnalysis(sequence)
    return {
        "sequence_length": len(sequence),
        "molecular_weight": analysis.molecular_weight(),
        "aromaticity": analysis.aromaticity(),
        "instability_index": analysis.instability_index(),
        "isoelectric_point": analysis.isoelectric_point(),
        "gravy_score": analysis.gravy(),
    }


def engineer_sequence_features(sequence: str) -> dict[str, int | float]:
    """Compute all handcrafted features for a single amino acid sequence.

    Args:
        sequence: Raw amino acid sequence.

    Returns:
        Mapping of engineered feature names to numeric values.
    """
    normalized_sequence = normalize_sequence(sequence)
    features = basic_sequence_features(normalized_sequence)
    features.update(residue_frequencies(normalized_sequence, standard_amino_acids()))
    features.update(physicochemical_counts(normalized_sequence, residue_groups()))
    return features


def build_feature_dataframe(
    df: pd.DataFrame,
    sequence_column: str = "sequence",
) -> pd.DataFrame:
    """Build a feature dataframe with one row per input sequence.

    Args:
        df: Labels dataframe containing sequences.
        sequence_column: Name of the sequence column.

    Returns:
        Dataframe containing only engineered feature columns.
    """
    validate_sequence_column(df, sequence_column)
    validate_standard_amino_acids(df, sequence_column)
    records = (
        engineer_sequence_features(str(sequence))
        for sequence in df[sequence_column].tolist()
    )
    return pd.DataFrame.from_records(records, index=df.index)


def print_feature_report(features: pd.DataFrame) -> None:
    """Print the required feature extraction report to stdout.

    Args:
        features: Engineered feature dataframe.
    """
    print("Feature Engineering Report")
    print("-" * 36)
    print(f"Total sequences: {len(features):,}")
    print(f"Total features: {features.shape[1]:,}")

    print("\nFirst five rows")
    print("-" * 36)
    print(features.head().to_string())

    print("\nSummary statistics")
    print("-" * 36)
    print(features.describe().to_string())


def main() -> None:
    """Run Phase 3 handcrafted sequence feature extraction."""
    labels = load_labels(get_labels_path())
    labels = attach_stripped_sequences(labels)
    features = build_feature_dataframe(labels)
    print_feature_report(features)


if __name__ == "__main__":
    main()
