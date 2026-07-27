"""
Sequence Quality Audit
Phase 1 - Step 1

This script performs an initial inspection of the AVIDa-hHER2 dataset.
"""

from pathlib import Path
import pandas as pd


def load_dataset():
    """Load the raw dataset."""

    data_path = Path("data/raw/AVIDa-hHER2.csv")

    print(f"Loading dataset from:\n{data_path}\n")

    df = pd.read_csv(data_path)

    return df


def inspect_dataset(df):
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


def check_missing_values(df):
    """Check for missing values in each column."""

    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)

    missing = df.isnull().sum()

    print(missing)

    print("\n")

    print("Columns containing missing values:")

    print(missing[missing > 0])


def main():
    df = load_dataset()

    inspect_dataset(df)

    check_missing_values(df)


if __name__ == "__main__":
    main()