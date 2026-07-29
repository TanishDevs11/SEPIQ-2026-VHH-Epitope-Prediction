"""Label and enrichment score analysis for Phase 1 EDA.

This module summarizes label balance, IE score distributions, and read depth
for the AVIDa-hHER2 VHH epitope prediction dataset.
"""

from pathlib import Path

import pandas as pd


def _data_path() -> Path:
    """Return the raw AVIDa-hHER2 dataset path."""
    return Path(__file__).resolve().parents[2] / "data" / "raw" / "AVIDa-hHER2.csv"


def _required_columns() -> list[str]:
    """Return the minimum required columns for label analysis."""
    return [
        "label",
        "binary_label",
        "background_IE_score",
        "target_IE_score",
        "total",
    ]


def _format_count(value: int | float) -> str:
    """Format a count-like value with thousands separators."""
    return f"{int(value):,}"


def _format_percentage(value: float) -> str:
    """Format a percentage value with two decimal places."""
    return f"{value:.2f}%"


def _section(title: str) -> None:
    """Print a consistently formatted section heading."""
    print(f"\n{title}")
    print("-" * 36)


def _percentage(count: int | float, total: int | float) -> float:
    """Return count as a percentage of total, guarding against division by zero."""
    return (float(count) / float(total) * 100) if total else 0.0


def _label_counts(df: pd.DataFrame) -> dict[str, int]:
    """Return positive, negative, and labeled sequence counts."""
    if "binary_label" in df.columns:
        labels = pd.to_numeric(df["binary_label"], errors="coerce")
        positive_count = int((labels == 1).sum())
        negative_count = int((labels == 0).sum())
    else:
        labels = df["label"].astype(str).str.strip().str.lower()
        positive_count = int((labels == "yes").sum())
        negative_count = int((labels == "not").sum())

    return {
        "positive": positive_count,
        "negative": negative_count,
        "labeled": positive_count + negative_count,
    }


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a dataframe column converted to numeric values."""
    return pd.to_numeric(df[column], errors="coerce")


def load_dataset() -> pd.DataFrame:
    """Load only the columns required for label analysis.

    Returns:
        A dataframe containing label, IE score, and read-depth columns.
    """
    data_path = _data_path()
    return pd.read_csv(data_path, usecols=_required_columns())


def analyze_label_distribution(df: pd.DataFrame) -> dict[str, int | float]:
    """Print label counts, percentages, and class imbalance metrics.

    Args:
        df: Dataframe containing ``label`` and optionally ``binary_label``.

    Returns:
        A dictionary containing label count and percentage metrics.
    """
    counts = _label_counts(df)
    total_labeled = counts["labeled"]
    positive_count = counts["positive"]
    negative_count = counts["negative"]
    positive_percentage = _percentage(positive_count, total_labeled)
    negative_percentage = _percentage(negative_count, total_labeled)

    _section("Label Distribution")
    print(f"Total labeled sequences: {_format_count(total_labeled)}")
    print(f"Positive labels: {_format_count(positive_count)}")
    print(f"Negative labels: {_format_count(negative_count)}")
    print(f"Positive percentage: {_format_percentage(positive_percentage)}")
    print(f"Negative percentage: {_format_percentage(negative_percentage)}")

    missing_binary_labels = 0
    imbalance_ratio = float("inf") if positive_count == 0 else (
        negative_count / positive_count
    )

    if "binary_label" in df.columns:
        missing_binary_labels = int(df["binary_label"].isna().sum())
        print(f"Missing binary_label values: {_format_count(missing_binary_labels)}")
        if positive_count:
            print(f"Class imbalance ratio: {imbalance_ratio:.4f}:1 negative:positive")
        else:
            print("Class imbalance ratio: undefined, no positive labels found.")

    return {
        "total_labeled": total_labeled,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_percentage": positive_percentage,
        "negative_percentage": negative_percentage,
        "missing_binary_labels": missing_binary_labels,
        "imbalance_ratio": imbalance_ratio,
    }


def analyze_ie_scores(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Print descriptive statistics for background and target IE scores.

    Args:
        df: Dataframe containing IE score columns.

    Returns:
        Nested dictionaries containing statistics for each IE score column.
    """
    score_columns = ["background_IE_score", "target_IE_score"]
    score_stats: dict[str, dict[str, float]] = {}

    _section("IE Score Analysis")

    for column in score_columns:
        scores = _numeric_series(df, column)
        total_values = len(scores)
        missing_count = int(scores.isna().sum())
        zero_count = int((scores == 0).sum())
        stats = {
            "minimum": float(scores.min()),
            "maximum": float(scores.max()),
            "mean": float(scores.mean()),
            "median": float(scores.median()),
            "standard_deviation": float(scores.std()),
            "zero_percentage": _percentage(zero_count, total_values),
            "missing_percentage": _percentage(missing_count, total_values),
        }
        score_stats[column] = stats

        print(f"\n{column}")
        print(f"Minimum: {stats['minimum']:.4f}")
        print(f"Maximum: {stats['maximum']:.4f}")
        print(f"Mean: {stats['mean']:.4f}")
        print(f"Median: {stats['median']:.4f}")
        print(f"Standard deviation: {stats['standard_deviation']:.4f}")
        print(f"Zero values: {_format_percentage(stats['zero_percentage'])}")
        print(f"Missing values: {_format_percentage(stats['missing_percentage'])}")

    return score_stats


def analyze_read_depth(df: pd.DataFrame) -> dict[str, float | int]:
    """Print descriptive statistics and threshold counts for read depth.

    Args:
        df: Dataframe containing a ``total`` read-depth column.

    Returns:
        A dictionary containing read-depth statistics and threshold counts.
    """
    read_depth = _numeric_series(df, "total")
    stats: dict[str, float | int] = {
        "minimum": float(read_depth.min()),
        "maximum": float(read_depth.max()),
        "mean": float(read_depth.mean()),
        "median": float(read_depth.median()),
        "standard_deviation": float(read_depth.std()),
        "25th_percentile": float(read_depth.quantile(0.25)),
        "75th_percentile": float(read_depth.quantile(0.75)),
        "95th_percentile": float(read_depth.quantile(0.95)),
        "99th_percentile": float(read_depth.quantile(0.99)),
        "total_equals_zero": int((read_depth == 0).sum()),
        "total_less_than_10": int((read_depth < 10).sum()),
        "total_greater_than_1000": int((read_depth > 1000).sum()),
    }

    _section("Read Depth Analysis")
    print(f"Minimum: {_format_count(stats['minimum'])}")
    print(f"Maximum: {_format_count(stats['maximum'])}")
    print(f"Mean: {stats['mean']:.2f}")
    print(f"Median: {stats['median']:.2f}")
    print(f"Standard deviation: {stats['standard_deviation']:.2f}")
    print(f"25th percentile: {stats['25th_percentile']:.2f}")
    print(f"75th percentile: {stats['75th_percentile']:.2f}")
    print(f"95th percentile: {stats['95th_percentile']:.2f}")
    print(f"99th percentile: {stats['99th_percentile']:.2f}")
    print(f"Sequences with total == 0: {_format_count(stats['total_equals_zero'])}")
    print(f"Sequences with total < 10: {_format_count(stats['total_less_than_10'])}")
    print(
        "Sequences with total > 1000: "
        f"{_format_count(stats['total_greater_than_1000'])}"
    )

    return stats


def generate_label_summary(df: pd.DataFrame) -> dict[str, int | float]:
    """Print a concise label and score summary for the dataset.

    Args:
        df: Dataframe containing label, IE score, and read-depth columns.

    Returns:
        A dictionary containing the summary values printed to stdout.
    """
    counts = _label_counts(df)
    total_labeled = counts["labeled"]
    positive_count = counts["positive"]
    negative_count = counts["negative"]
    summary: dict[str, int | float] = {
        "total_sequences": int(len(df)),
        "positives": positive_count,
        "negatives": negative_count,
        "positive_percentage": _percentage(positive_count, total_labeled),
        "negative_percentage": _percentage(negative_count, total_labeled),
        "average_read_depth": float(_numeric_series(df, "total").mean()),
        "average_background_ie_score": float(
            _numeric_series(df, "background_IE_score").mean()
        ),
        "average_target_ie_score": float(_numeric_series(df, "target_IE_score").mean()),
    }

    _section("Label Summary")
    print(f"Total sequences: {_format_count(summary['total_sequences'])}")
    print(f"Positives: {_format_count(summary['positives'])}")
    print(f"Negatives: {_format_count(summary['negatives'])}")
    print(f"Positive percentage: {_format_percentage(summary['positive_percentage'])}")
    print(f"Negative percentage: {_format_percentage(summary['negative_percentage'])}")
    print(f"Average read depth: {summary['average_read_depth']:.2f}")
    print(
        "Average background IE score: "
        f"{summary['average_background_ie_score']:.4f}"
    )
    print(f"Average target IE score: {summary['average_target_ie_score']:.4f}")

    return summary


def main() -> None:
    """Run the label analysis workflow."""
    df = load_dataset()
    analyze_label_distribution(df)
    analyze_ie_scores(df)
    analyze_read_depth(df)
    generate_label_summary(df)


if __name__ == "__main__":
    main()
