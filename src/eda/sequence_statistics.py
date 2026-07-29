"""Sequence statistics analysis for Phase 1 EDA.

This module summarizes length, amino acid composition, and sequence diversity
for the AVIDa-hHER2 VHH sequence dataset.
"""

from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "AVIDa-hHER2.csv"
ALLOWED_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
FREQUENCY_ATTR = "amino_acid_frequencies"
LENGTH_BINS = (
    ("<=105 aa", 0, 105),
    ("106-120 aa", 106, 120),
    ("121-140 aa", 121, 140),
    ("141-160 aa", 141, 160),
    (">160 aa", 161, None),
)


def _format_count(value: int | float) -> str:
    """Format a count-like value with thousands separators."""
    return f"{int(value):,}"


def _format_percentage(value: float) -> str:
    """Format a percentage value with two decimal places."""
    return f"{value:.2f}%"


def load_sequences(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load non-missing VHH sequences from the raw dataset.

    Args:
        path: CSV file path containing a ``sequence`` column.

    Returns:
        A dataframe containing only non-missing values from the ``sequence``
        column.
    """
    df = pd.read_csv(path, usecols=["sequence"])
    return df.dropna(subset=["sequence"]).reset_index(drop=True)


def _sequence_lengths(df: pd.DataFrame) -> pd.Series:
    """Return sequence lengths as a pandas series."""
    return df["sequence"].str.len()


def _length_bin_counts(lengths: pd.Series) -> pd.DataFrame:
    """Count sequences in predefined biologically relevant length bins."""
    total_sequences = len(lengths)
    rows: list[dict[str, int | float | str]] = []

    for label, lower, upper in LENGTH_BINS:
        if upper is None:
            count = int((lengths >= lower).sum())
        else:
            count = int(((lengths >= lower) & (lengths <= upper)).sum())

        percentage = (count / total_sequences * 100) if total_sequences else 0.0
        rows.append(
            {
                "length_range": label,
                "count": count,
                "percentage": percentage,
            }
        )

    return pd.DataFrame(rows)


def _amino_acid_frequency_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return amino acid counts and percentages sorted by frequency."""
    concatenated_sequences = df["sequence"].str.cat(sep="")
    counts_by_amino_acid = {
        amino_acid: concatenated_sequences.count(amino_acid)
        for amino_acid in ALLOWED_AMINO_ACIDS
    }

    counts = pd.Series(counts_by_amino_acid, name="count")
    total_amino_acids = int(counts.sum())
    frequencies = counts.reset_index()
    frequencies.columns = ["amino_acid", "count"]
    frequencies["percentage"] = (
        frequencies["count"] / total_amino_acids * 100
        if total_amino_acids
        else 0.0
    )
    return frequencies.sort_values(
        by=["count", "amino_acid"],
        ascending=[False, True],
    ).reset_index(drop=True)


def sequence_length_distribution(df: pd.DataFrame) -> dict[str, float | pd.DataFrame]:
    """Compute and print summary statistics for sequence lengths.

    Args:
        df: Dataframe containing a ``sequence`` column.

    Returns:
        A dictionary containing scalar length statistics and a dataframe of
        length-bin counts.
    """
    lengths = _sequence_lengths(df)
    stats: dict[str, float | pd.DataFrame] = {
        "min": float(lengths.min()),
        "max": float(lengths.max()),
        "mean": float(lengths.mean()),
        "median": float(lengths.median()),
        "std": float(lengths.std()),
        "variance": float(lengths.var()),
        "25th_percentile": float(lengths.quantile(0.25)),
        "75th_percentile": float(lengths.quantile(0.75)),
        "95th_percentile": float(lengths.quantile(0.95)),
        "99th_percentile": float(lengths.quantile(0.99)),
        "length_bins": _length_bin_counts(lengths),
    }

    print("\nSequence Length Distribution")
    print("-" * 36)
    print(f"Minimum length: {_format_count(stats['min'])} aa")
    print(f"Maximum length: {_format_count(stats['max'])} aa")
    print(f"Mean length: {stats['mean']:.2f} aa")
    print(f"Median length: {stats['median']:.2f} aa")
    print(f"Standard deviation: {stats['std']:.2f} aa")
    print(f"Variance: {stats['variance']:.2f}")
    print(f"25th percentile: {stats['25th_percentile']:.2f} aa")
    print(f"75th percentile: {stats['75th_percentile']:.2f} aa")
    print(f"95th percentile: {stats['95th_percentile']:.2f} aa")
    print(f"99th percentile: {stats['99th_percentile']:.2f} aa")

    print("\nLength bins")
    length_bins = stats["length_bins"]
    if isinstance(length_bins, pd.DataFrame):
        for row in length_bins.itertuples(index=False):
            print(
                f"{row.length_range}: {_format_count(row.count)} "
                f"({_format_percentage(row.percentage)})"
            )

    return stats


def amino_acid_frequencies(df: pd.DataFrame) -> pd.DataFrame:
    """Count allowed amino acids across all sequences.

    Args:
        df: Dataframe containing a ``sequence`` column.

    Returns:
        A dataframe with amino acid counts and percentages sorted by frequency
        in descending order.
    """
    frequencies = _amino_acid_frequency_table(df)
    df.attrs[FREQUENCY_ATTR] = frequencies

    print("\nAmino Acid Frequencies")
    print("-" * 36)
    for row in frequencies.itertuples(index=False):
        print(
            f"{row.amino_acid}: {_format_count(row.count)} "
            f"({_format_percentage(row.percentage)})"
        )

    return frequencies


def rare_amino_acids(df: pd.DataFrame) -> pd.DataFrame:
    """Identify and print the rarest amino acids.

    Args:
        df: Dataframe containing a ``sequence`` column.

    Returns:
        The five least common amino acids with counts and percentages.
    """
    frequencies = df.attrs.get(FREQUENCY_ATTR)
    if frequencies is None:
        frequencies = _amino_acid_frequency_table(df)
    rarest = frequencies.sort_values(
        by=["count", "amino_acid"],
        ascending=[True, True],
    ).head(5).reset_index(drop=True)
    least_common = rarest.iloc[0]

    print("\nRare Amino Acids")
    print("-" * 36)
    print(
        "Least common amino acid: "
        f"{least_common['amino_acid']} "
        f"({_format_count(least_common['count'])}, "
        f"{_format_percentage(least_common['percentage'])})"
    )
    print("Five least common amino acids:")
    for row in rarest.itertuples(index=False):
        print(
            f"{row.amino_acid}: {_format_count(row.count)} "
            f"({_format_percentage(row.percentage)})"
        )

    return rarest


def sequence_diversity(df: pd.DataFrame) -> dict[str, int | float]:
    """Compute and print sequence diversity metrics.

    Args:
        df: Dataframe containing a ``sequence`` column.

    Returns:
        A dictionary with total sequences, unique sequences, and uniqueness
        percentage.
    """
    total_sequences = len(df)
    unique_sequences = int(df["sequence"].nunique())
    uniqueness_percentage = (
        unique_sequences / total_sequences * 100 if total_sequences else 0.0
    )
    diversity = {
        "total_sequences": total_sequences,
        "unique_sequences": unique_sequences,
        "uniqueness_percentage": uniqueness_percentage,
    }

    print("\nSequence Diversity")
    print("-" * 36)
    print(f"Total sequences: {_format_count(total_sequences)}")
    print(f"Unique sequences: {_format_count(unique_sequences)}")
    print(f"Uniqueness: {_format_percentage(uniqueness_percentage)}")
    print(
        "Interpretation: "
        f"{_format_percentage(uniqueness_percentage)} of rows are unique VHH "
        "sequences, indicating the level of redundancy in the dataset."
    )

    return diversity


def print_summary(
    length_stats: dict[str, float | pd.DataFrame],
    frequencies: pd.DataFrame,
    rarest: pd.DataFrame,
    diversity: dict[str, int | float],
) -> None:
    """Print a concise biological overview of the sequence dataset.

    Args:
        length_stats: Summary statistics from ``sequence_length_distribution``.
        frequencies: Amino acid frequency dataframe.
        rarest: Five least common amino acids dataframe.
        diversity: Sequence diversity metrics.
    """
    most_common = frequencies.iloc[0]
    least_common = rarest.iloc[0]

    print("\nSummary")
    print("-" * 36)
    print(f"Average sequence length: {length_stats['mean']:.2f} aa")
    print(f"Shortest sequence: {_format_count(length_stats['min'])} aa")
    print(f"Longest sequence: {_format_count(length_stats['max'])} aa")
    print(
        "Most common amino acid: "
        f"{most_common['amino_acid']} "
        f"({_format_percentage(most_common['percentage'])})"
    )
    print(
        "Least common amino acid: "
        f"{least_common['amino_acid']} "
        f"({_format_percentage(least_common['percentage'])})"
    )
    print(
        "Uniqueness percentage: "
        f"{_format_percentage(float(diversity['uniqueness_percentage']))}"
    )


def main() -> None:
    """Run the sequence statistics analysis."""
    df = load_sequences()
    length_stats = sequence_length_distribution(df)
    frequencies = amino_acid_frequencies(df)
    rarest = rare_amino_acids(df)
    diversity = sequence_diversity(df)
    print_summary(length_stats, frequencies, rarest, diversity)


if __name__ == "__main__":
    main()
