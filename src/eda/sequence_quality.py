"""
Sequence Quality Audit
Phase 1 - Step 1

This script performs an initial inspection of the AVIDa-hHER2 dataset.
"""

from pathlib import Path
from typing import Any

import pandas as pd


def load_dataset() -> pd.DataFrame:
    """Load the raw dataset."""

    data_path = Path("data/raw/AVIDa-hHER2.csv")

    print(f"Loading dataset from:\n{data_path}\n")

    df = pd.read_csv(data_path, usecols=["sequence"])

    return df


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print basic information about the dataset."""

    print("=" * 60)
    print("DATASET SHAPE")
    print("=" * 60)
    print(df.shape)

    print("\n")

    print("=" * 60)
    print("COLUMN NAMES")
    print("=" * 60)
    print(df.columns.tolist())

    print("\n")

    print("=" * 60)
    print("DATA TYPES")
    print("=" * 60)
    print(df.dtypes)

    print("\n")

    print("=" * 60)
    print("FIRST FIVE ROWS")
    print("=" * 60)
    print(df.head())


def check_missing_values(df: pd.DataFrame) -> None:
    """Check for missing values in each column."""

    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)

    missing = df.isnull().sum()

    print(missing)

    print("\n")

    print("Columns containing missing values:")

    print(missing[missing > 0])


def _get_sequence_series(df: pd.DataFrame) -> pd.Series:
    """Return the sequence column as a string-compatible pandas Series."""

    if "sequence" not in df.columns:
        raise KeyError("The dataset must contain a 'sequence' column.")

    return df["sequence"]


def _get_non_missing_sequences(df: pd.DataFrame) -> pd.Series:
    """Return non-missing sequences as uppercase strings."""

    sequences = _get_sequence_series(df)
    return sequences.dropna().astype(str).str.upper()


def _get_allowed_amino_acids() -> set[str]:
    """Return the accepted one-letter amino acid alphabet."""

    return set("ACDEFGHIKLMNPQRSTVWY")


def _get_valid_sequence_pattern(allowed_amino_acids: set[str]) -> str:
    """Return a regular expression matching valid amino acid sequences."""

    return rf"^[{''.join(sorted(allowed_amino_acids))}]+$"


def _find_invalid_sequences(
    df: pd.DataFrame,
    allowed_amino_acids: set[str],
) -> pd.Series:
    """Return non-missing sequences containing invalid amino acid characters."""

    sequences = _get_non_missing_sequences(df)
    valid_sequence_pattern = _get_valid_sequence_pattern(allowed_amino_acids)

    return sequences[~sequences.str.fullmatch(valid_sequence_pattern)]


def check_duplicate_sequences(df: pd.DataFrame) -> dict[str, Any]:
    """Identify and summarize duplicate amino acid sequences."""

    print("\n" + "=" * 60)
    print("DUPLICATE SEQUENCES")
    print("=" * 60)

    sequences = _get_sequence_series(df).dropna()
    non_missing_count = len(sequences)
    duplicate_mask = sequences.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    duplicate_percentage = (
        (duplicate_count / non_missing_count) * 100
        if non_missing_count
        else 0.0
    )

    duplicated_sequences = (
        sequences[sequences.duplicated(keep=False)]
        .dropna()
        .drop_duplicates()
        .head()
    )

    print(f"Total duplicate sequences: {duplicate_count}")
    print(f"Duplicate percentage: {duplicate_percentage:.4f}%")
    print(
        "Note: this check detects exact sequence duplicates only; exact "
        "duplicates differ from clonal or sequence-similarity redundancy. "
        "Clonal redundancy is evaluated separately using clustering "
        "information, such as Cluster and Cluster_size."
    )
    print("\nFirst five duplicated sequences:")

    if duplicated_sequences.empty:
        print("No duplicated sequences found.")
    else:
        print(duplicated_sequences.to_string(index=False))

    return {
        "duplicate_count": duplicate_count,
        "duplicate_percentage": duplicate_percentage,
        "first_duplicated_sequences": duplicated_sequences.tolist(),
    }


def validate_amino_acid_sequences(df: pd.DataFrame) -> dict[str, Any]:
    """Validate sequences against the 20 standard amino acid characters."""

    print("\n" + "=" * 60)
    print("AMINO ACID SEQUENCE VALIDATION")
    print("=" * 60)

    allowed_amino_acids = _get_allowed_amino_acids()
    sequences = _get_non_missing_sequences(df)
    invalid_sequences = _find_invalid_sequences(df, allowed_amino_acids)
    invalid_characters = sorted(
        {
            character
            for sequence in invalid_sequences
            for character in sequence
            if character not in allowed_amino_acids
        }
    )

    valid_count = int(len(sequences) - len(invalid_sequences))
    invalid_count = int(len(invalid_sequences))

    print(f"Valid sequences: {valid_count}")
    print(f"Invalid sequences: {invalid_count}")
    print(f"Invalid characters found: {invalid_characters}")

    if invalid_sequences.empty:
        print("\nNo invalid sequences found.")
    else:
        print("\nFirst few invalid sequences:")
        print(invalid_sequences.head().to_string(index=False))

    return {
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "invalid_characters": invalid_characters,
        "first_invalid_sequences": invalid_sequences.head().tolist(),
    }


def sequence_length_statistics(df: pd.DataFrame) -> dict[str, float | int | str]:
    """Compute and print descriptive statistics for sequence lengths."""

    print("\n" + "=" * 60)
    print("SEQUENCE LENGTH STATISTICS")
    print("=" * 60)

    sequences = _get_non_missing_sequences(df)
    lengths = sequences.str.len()

    if lengths.empty:
        print("No non-missing sequences available for length analysis.")
        return {
            "minimum_length": 0,
            "maximum_length": 0,
            "mean_length": 0.0,
            "median_length": 0.0,
            "standard_deviation": 0.0,
            "percentile_25": 0.0,
            "percentile_75": 0.0,
            "shortest_sequence": "",
            "longest_sequence": "",
        }

    shortest_sequence = sequences.loc[lengths.idxmin()]
    longest_sequence = sequences.loc[lengths.idxmax()]

    statistics: dict[str, float | int | str] = {
        "minimum_length": int(lengths.min()),
        "maximum_length": int(lengths.max()),
        "mean_length": float(lengths.mean()),
        "median_length": float(lengths.median()),
        "standard_deviation": float(lengths.std()),
        "percentile_25": float(lengths.quantile(0.25)),
        "percentile_75": float(lengths.quantile(0.75)),
        "shortest_sequence": shortest_sequence,
        "longest_sequence": longest_sequence,
    }

    print(f"Minimum length: {statistics['minimum_length']}")
    print(f"Maximum length: {statistics['maximum_length']}")
    print(f"Mean length: {statistics['mean_length']:.4f}")
    print(f"Median length: {statistics['median_length']:.4f}")
    print(f"Standard deviation: {statistics['standard_deviation']:.4f}")
    print(f"25th percentile: {statistics['percentile_25']:.4f}")
    print(f"75th percentile: {statistics['percentile_75']:.4f}")
    print(f"\nShortest sequence: {shortest_sequence}")
    print(f"Longest sequence: {longest_sequence}")

    return statistics


def generate_quality_summary(df: pd.DataFrame) -> dict[str, int | float]:
    """Generate a concise sequence quality summary for the dataset."""

    print("\n" + "=" * 60)
    print("QUALITY SUMMARY")
    print("=" * 60)

    allowed_amino_acids = _get_allowed_amino_acids()
    sequences = _get_sequence_series(df)
    non_missing_sequences = _get_non_missing_sequences(df)
    invalid_sequences = _find_invalid_sequences(df, allowed_amino_acids)

    total_sequences = int(len(df))
    duplicate_sequences = int(sequences.dropna().duplicated(keep="first").sum())
    invalid_count = int(len(invalid_sequences))
    valid_count = int(len(non_missing_sequences) - invalid_count)
    missing_sequences = int(sequences.isna().sum())
    average_sequence_length = (
        float(non_missing_sequences.str.len().mean())
        if not non_missing_sequences.empty
        else 0.0
    )

    summary: dict[str, int | float] = {
        "total_sequences": total_sequences,
        "duplicate_sequences": duplicate_sequences,
        "valid_sequences": valid_count,
        "invalid_sequences": invalid_count,
        "missing_sequences": missing_sequences,
        "average_sequence_length": average_sequence_length,
    }

    print(f"Total sequences: {total_sequences}")
    print(f"Duplicate sequences: {duplicate_sequences}")
    print(f"Valid sequences: {valid_count}")
    print(f"Invalid sequences: {invalid_count}")
    print(f"Missing sequences: {missing_sequences}")
    print(f"Average sequence length: {average_sequence_length:.4f}")

    return summary


def main() -> None:
    """Run the Phase 1 sequence quality audit."""

    df = load_dataset()

    inspect_dataset(df)

    check_missing_values(df)

    check_duplicate_sequences(df)

    validate_amino_acid_sequences(df)

    sequence_length_statistics(df)

    generate_quality_summary(df)


if __name__ == "__main__":
    main()
