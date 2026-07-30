"""ANARCI / IMGT numbering for VHH (antibody) variable domains.

This is the VHH-side counterpart to `src/her2_numbering.py`, which is the
single source of truth for the HER2 ANTIGEN's residue indexing (the G2a/G2b
submission-numbering decision) and must never be touched by antibody-side
logic - the two molecules are numbered independently, for different reasons,
by different schemes, and conflating them in one module is a category error
this project's Phase 0B design explicitly avoided by planning this module
separately (README.md S"Repository layout": `src/numbering.py` -
"ANARCI / IMGT for VHHs"). This module governs VHH numbering only and never
imports from or writes to `her2_numbering.py`.

STATUS: UNVERIFIED-PENDING-ANARCI. The `anarci` package (and its HMMER
dependency) is not installed in this environment as of this session -
`load_anarci()` returns `None` and `main()` degrades to a clear "not
installed" message rather than crashing. This module has therefore never
been run against real sequences and cannot yet be trusted to produce correct
IMGT numbering or CDR boundaries - the region-splitting logic below is
implemented against the standard IMGT numbering scheme (README.md S2.4:
IMGT, not Kabat/Chothia) but is unverified until ANARCI actually runs. Do not
treat any output from this module as ground truth until this note is
removed and a real run is logged.

Sequences are joined from `data/raw/` via
`src.clustering.load_labeled_sequences_stripped()` (tail-stripped, matching
Phase 1.5 preprocessing) rather than expected directly in `labels.parquet`,
which carries no `sequence` column by design (Phase 2 scope).
"""

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.clustering import ID_COLUMN, SEQUENCE_COLUMN, load_labeled_sequences_stripped

# IMGT unique numbering scheme boundaries for an antibody V-domain
# (framework/CDR1/framework/CDR2/framework/CDR3/framework), per the project's
# standing convention (README.md S2.4) - IMGT, not Kabat or Chothia.
REGIONS = (
    ("Framework 1", 1, 26),
    ("CDR1", 27, 38),
    ("Framework 2", 39, 55),
    ("CDR2", 56, 65),
    ("Framework 3", 66, 104),
    ("CDR3", 105, 117),
    ("Framework 4", 118, 128),
)


def get_labels_path() -> Path:
    """Return the expected processed labels dataset path."""
    return (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "labels.parquet"
    )


def load_labels_with_sequences(path: Path) -> pd.DataFrame:
    """Load the processed labels dataframe with tail-stripped sequences attached.

    Args:
        path: Path to ``labels.parquet``.

    Returns:
        Loaded labels dataframe with a ``sequence`` column joined from
        ``data/raw/`` (tail-stripped) - ``labels.parquet`` itself carries no
        sequence data.

    Raises:
        FileNotFoundError: If ``labels.parquet`` is absent.
        ValueError: If any labeled clone has no matching raw sequence.
    """
    if not path.exists():
        raise FileNotFoundError(
            "Processed labels dataset not found at "
            f"{path}. Run the earlier pipeline phases first."
        )
    labels = pd.read_parquet(path)
    sequences = load_labeled_sequences_stripped()
    merged = labels.merge(sequences, on=ID_COLUMN, how="left")
    missing = merged[SEQUENCE_COLUMN].isna().sum()
    if missing:
        raise ValueError(
            f"{missing} labeled clone(s) have no matching sequence in data/raw/."
        )
    return merged


def standard_amino_acids() -> set[str]:
    """Return the standard amino acid alphabet accepted for numbering."""
    return set("ACDEFGHIKLMNPQRSTVWY")


def normalize_sequence(sequence: str) -> str:
    """Return an uppercase sequence with all whitespace removed."""
    return "".join(str(sequence).split()).upper()


def validate_sequences(
    df: pd.DataFrame,
    sequence_column: str = SEQUENCE_COLUMN,
) -> List[str]:
    """Validate and normalize input amino acid sequences.

    Args:
        df: Labels dataframe with sequences attached.
        sequence_column: Name of the column containing VHH sequences.

    Returns:
        Normalized amino acid sequences.

    Raises:
        KeyError: If the sequence column is missing.
        ValueError: If sequences are missing, empty, or non-standard.
    """
    if sequence_column not in df.columns:
        available_columns = ", ".join(df.columns.astype(str))
        raise KeyError(
            f"Expected sequence column '{sequence_column}'. "
            f"Available columns: {available_columns}"
        )

    raw_sequences = df[sequence_column]
    if raw_sequences.isna().any():
        missing_count = int(raw_sequences.isna().sum())
        raise ValueError(f"Found {missing_count:,} missing sequences.")

    sequences = [normalize_sequence(sequence) for sequence in raw_sequences]
    empty_count = sum(1 for sequence in sequences if not sequence)
    if empty_count:
        raise ValueError(f"Found {empty_count:,} empty sequences.")

    allowed_residues = standard_amino_acids()
    invalid_residues = sorted(
        {
            residue
            for sequence in sequences
            for residue in sequence
            if residue not in allowed_residues
        }
    )
    if invalid_residues:
        residues = ", ".join(invalid_residues)
        raise ValueError(
            "Found non-standard amino acid residues in sequences: "
            f"{residues}"
        )

    return sequences


def load_anarci() -> Optional[Callable[..., Any]]:
    """Return the ANARCI callable if the dependency is installed."""
    try:
        from anarci import anarci
    except ImportError:
        return None
    return anarci


def extract_numbered_residues(
    numbering_result: Any,
) -> List[Tuple[int, str]]:
    """Extract IMGT residue positions and amino acids from one ANARCI result.

    Args:
        numbering_result: ANARCI numbering result for a single sequence.

    Returns:
        Ordered ``(position, residue)`` pairs for the first numbered domain.
    """
    if not numbering_result:
        return []

    first_domain = numbering_result[0]
    numbered_sequence = first_domain[0]
    residues: List[Tuple[int, str]] = []

    for position, residue in numbered_sequence:
        residue_number = position[0]
        if residue != "-" and isinstance(residue_number, int):
            residues.append((residue_number, residue))

    return residues


def split_regions(
    numbered_residues: List[Tuple[int, str]],
) -> Dict[str, str]:
    """Split numbered residues into framework and CDR regions.

    Args:
        numbered_residues: Ordered IMGT residue positions and amino acids.

    Returns:
        Mapping from region names to extracted sequence fragments.
    """
    regions: Dict[str, List[str]] = {name: [] for name, _, _ in REGIONS}

    for residue_number, residue in numbered_residues:
        for region_name, start, end in REGIONS:
            if start <= residue_number <= end:
                regions[region_name].append(residue)
                break

    return {
        region_name: "".join(residues)
        for region_name, residues in regions.items()
    }


def number_sequence(
    sequence: str,
    sequence_id: str,
    anarci_fn: Callable[..., Any],
) -> Optional[Dict[str, str]]:
    """Attempt ANARCI numbering for one input sequence.

    Args:
        sequence: Normalized VHH sequence.
        sequence_id: Stable identifier to pass to ANARCI.
        anarci_fn: Imported ANARCI callable.

    Returns:
        Region mapping, or ``None`` when numbering failed.
    """
    try:
        numbering, _, _ = anarci_fn([(sequence_id, sequence)], scheme="imgt")
        numbered_residues = extract_numbered_residues(numbering[0])
    except Exception:
        return None

    if not numbered_residues:
        return None

    return split_regions(numbered_residues)


def number_sequences(
    sequences: List[str],
    anarci_fn: Callable[..., Any],
) -> List[Optional[Dict[str, str]]]:
    """Attempt ANARCI numbering for every input sequence.

    Args:
        sequences: Normalized VHH sequences.
        anarci_fn: Imported ANARCI callable.

    Returns:
        Per-sequence region mappings, or ``None`` when numbering failed.
    """
    results: List[Optional[Dict[str, str]]] = []
    for index, sequence in enumerate(sequences):
        sequence_id = f"sequence_{index}"
        results.append(number_sequence(sequence, sequence_id, anarci_fn))

    return results


def length_distribution(
    numbered_regions: List[Dict[str, str]],
    region_name: str,
) -> "Counter[int]":
    """Return the length distribution for one numbered VHH region."""
    return Counter(len(regions[region_name]) for regions in numbered_regions)


def format_distribution(distribution: "Counter[int]") -> str:
    """Format a length distribution for stdout reporting."""
    if not distribution:
        return "no successfully numbered sequences"

    return ", ".join(
        f"{length}: {count}" for length, count in sorted(distribution.items())
    )


def print_numbering_report(
    total_sequences: int,
    numbered_regions: List[Dict[str, str]],
    failed_sequences: int,
) -> None:
    """Print numbering success and CDR length summaries to stdout."""
    successful_sequences = len(numbered_regions)
    success_percentage = (
        100.0 * successful_sequences / total_sequences
        if total_sequences
        else 0.0
    )

    print("ANARCI Numbering Report (VHH, IMGT scheme) - UNVERIFIED-PENDING-ANARCI")
    print("-" * 36)
    print(f"Total sequences: {total_sequences:,}")
    print(f"Successfully numbered sequences: {successful_sequences:,}")
    print(f"Failed sequences: {failed_sequences:,}")
    print(f"Success percentage: {success_percentage:.2f}%")

    print("\nCDR length distributions")
    print("-" * 36)
    for region_name in ("CDR1", "CDR2", "CDR3"):
        distribution = length_distribution(numbered_regions, region_name)
        print(f"{region_name}: {format_distribution(distribution)}")


def main() -> None:
    """Run VHH numbering preparation and print the report."""
    anarci_fn = load_anarci()
    if anarci_fn is None:
        print("ANARCI Numbering Report (VHH, IMGT scheme)")
        print("-" * 36)
        print(
            "Numbering cannot be performed because ANARCI is not installed in "
            "this environment. Install ANARCI + HMMER (README.md Quickstart: "
            "`conda install -c bioconda hmmer` then an ANARCI install) to "
            "generate real VHH numbering and CDR length summaries. Until then "
            "this module is UNVERIFIED-PENDING-ANARCI - its region-splitting "
            "logic has never been exercised against a real ANARCI result."
        )
        return

    try:
        labels = load_labels_with_sequences(get_labels_path())
        sequences = validate_sequences(labels)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print("ANARCI Numbering Report (VHH, IMGT scheme)")
        print("-" * 36)
        print(f"Input validation failed: {error}")
        return

    numbering_results = number_sequences(sequences, anarci_fn)
    numbered_regions = [
        regions for regions in numbering_results if regions is not None
    ]
    failed_sequences = len(sequences) - len(numbered_regions)

    print_numbering_report(
        total_sequences=len(sequences),
        numbered_regions=numbered_regions,
        failed_sequences=failed_sequences,
    )


if __name__ == "__main__":
    main()
