"""ANARCI / IMGT numbering for VHH (antibody) variable domains.

This is the VHH-side counterpart to `src/her2_numbering.py`, which is the
single source of truth for the HER2 ANTIGEN's residue indexing (the G2a/G2b
submission-numbering decision) and must never be touched by antibody-side
logic - the two molecules are numbered independently, for different reasons,
by different schemes, and conflating them in one module is a category error
this project's Phase 0B design explicitly avoided by planning this module
separately (README.md "Repository layout": `src/numbering.py` -
"ANARCI / IMGT for VHHs"). This module governs VHH numbering only and never
imports from or writes to `her2_numbering.py`.

Phase 3 status was UNVERIFIED-PENDING-ANARCI: the Windows-side `anarci`
package and HMMER dependency were not installed, so `load_anarci()` returned
`None` and `main()` degraded to a clear "not installed" message rather than
crashing. Those direct-import helper functions remain for backward
compatibility with Phase 3 code.

STATUS: VERIFIED (Phase 4, 2026-08-03). ANARCI's package and its HMMER
dependency have no native Windows build: bioconda, the only channel that
ships prebuilt ANARCI/HMMER, only publishes linux-64/osx-64/osx-arm64
packages. Both are installed instead in a WSL Ubuntu conda environment
(``conda create -n anarci -c conda-forge -c bioconda hmmer anarci
python=3.10``, via a user-space Miniforge install - no root/sudo required,
which matters because this environment does not have passwordless sudo).
This module calls that environment as a subprocess via `src/anarci_runner.py`
(a small script that runs *inside* the WSL `anarci` env) rather than
importing `anarci` in-process, since the Windows-side interpreter running the
rest of this pipeline can never import it directly.

Validated on 511 real tail-stripped sequences from this project's data
(random sample + all length-tail outliers, see
`docs/research_log_03_08_26.md` phase4 entry): 510/511 numbered
successfully (the one failure was the single shortest sequence in the
labeled set, 94 aa - too short for a confident domain hit), all 510
identified as heavy-chain-like (`chain_type == "H"`, expected: VHH has no
light chain), CDR3 lengths 5-29 aa (mean 14.7 - the long-CDR3 signature that
distinguishes camelid VHH from human VH), and the IMGT 37/44/45/47 hallmark
tetrad reproduces the textbook camelid substitutions (47=G in 97.3% of
sequences - the canonical W47G swap; 45=A in 84.9%; 44=Q in 95.9%).

Sequences are joined from `data/raw/` via
`src.clustering.load_labeled_sequences_stripped()` (tail-stripped, matching
Phase 1.5 preprocessing) rather than expected directly in `labels.parquet`,
which carries no `sequence` column by design (Phase 2 scope).
"""

from __future__ import annotations

import json
import shutil
import subprocess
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

# VHH hallmark tetrad (IMGT numbering) - the camelid substitutions at these
# four framework-2 positions are what let a VHH bind antigen without a light
# chain.
HALLMARK_POSITIONS = (37, 44, 45, 47)

ANARCI_CONDA_ENV = "anarci"
ANARCI_RUNNER_PATH = Path(__file__).resolve().with_name("anarci_runner.py")
DEFAULT_BATCH_SIZE = 2000
WSL_SUBPROCESS_TIMEOUT_SECONDS = 600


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
    """Return the direct ANARCI callable if the dependency is installed."""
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


def wsl_available() -> bool:
    """Return whether the ``wsl`` launcher is on PATH."""
    return shutil.which("wsl") is not None


def _to_wsl_path(windows_path: Path) -> str:
    """Translate a Windows path to its WSL-mounted equivalent."""
    result = subprocess.run(
        ["wsl", "wslpath", "-a", str(windows_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"wslpath failed for {windows_path}: {result.stderr}")
    return result.stdout.strip()


def _anarci_conda_command(inner_command: str) -> List[str]:
    """Build the ``wsl`` argv that activates the ANARCI conda env."""
    activation = (
        "source \"$HOME/miniforge3/etc/profile.d/conda.sh\" && "
        f"conda activate {ANARCI_CONDA_ENV} && {inner_command}"
    )
    return ["wsl", "-e", "bash", "-lc", activation]


def anarci_available() -> bool:
    """Return whether ANARCI can actually be invoked via the WSL bridge."""
    if not wsl_available():
        return False
    try:
        probe = subprocess.run(
            _anarci_conda_command("python3 -c \"import anarci\""),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def run_anarci_batch(
    ids: List[str],
    sequences: List[str],
) -> List[Optional[Dict[str, Any]]]:
    """Run ANARCI on one batch of sequences via the WSL bridge.

    Args:
        ids: Stable identifiers, one per sequence.
        sequences: Normalized VHH sequences, same length and order as ``ids``.

    Returns:
        Per-sequence results in input order: ``None`` when ANARCI found no
        domain, otherwise a dict with ``chain_type``, ``e_value``, and
        ``numbering`` (``(position, insertion, residue)`` triples for the
        first identified domain, in N-to-C order).

    Raises:
        RuntimeError: If the WSL subprocess itself fails (non-zero exit).
    """
    records = [
        {"id": seq_id, "sequence": sequence}
        for seq_id, sequence in zip(ids, sequences)
    ]
    script_path = _to_wsl_path(ANARCI_RUNNER_PATH)
    command = _anarci_conda_command(f"python3 '{script_path}'")
    result = subprocess.run(
        command,
        input=json.dumps(records),
        capture_output=True,
        text=True,
        timeout=WSL_SUBPROCESS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ANARCI WSL bridge failed: {result.stderr}")
    payload = json.loads(result.stdout)
    return [
        None
        if entry is None
        else {
            "chain_type": entry["chain_type"],
            "e_value": entry["e_value"],
            "numbering": [tuple(triple) for triple in entry["numbering"]],
        }
        for entry in payload
    ]


def number_sequences_wsl(
    ids: List[str],
    sequences: List[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> List[Optional[Dict[str, Any]]]:
    """Run ANARCI on every input sequence, batching WSL subprocess calls."""
    results: List[Optional[Dict[str, Any]]] = []
    for start in range(0, len(sequences), batch_size):
        batch_ids = ids[start : start + batch_size]
        batch_sequences = sequences[start : start + batch_size]
        results.extend(run_anarci_batch(batch_ids, batch_sequences))
    return results


def split_regions(
    numbered_residues: List[Tuple[int, str]],
) -> Dict[str, str]:
    """Split numbered residues into framework and CDR regions.

    Args:
        numbered_residues: Ordered IMGT ``(position, residue)`` pairs
            (insertion-code residues included in sequence order when present).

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
    """Attempt direct-import ANARCI numbering for one input sequence.

    This Phase 3 API is kept for backward compatibility. On Windows, prefer
    the Phase 4 WSL bridge through ``number_sequences(ids, sequences)``.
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
    ids_or_sequences: List[str],
    sequences_or_anarci_fn: List[str] | Callable[..., Any],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> List[Optional[Dict[str, Any]]]:
    """Number sequences using either the Phase 4 or Phase 3 calling convention.

    Phase 4:
        ``number_sequences(ids, sequences, batch_size=...)`` returns raw
        ANARCI records from the WSL bridge.

    Phase 3 compatibility:
        ``number_sequences(sequences, anarci_fn)`` returns region mappings
        using an in-process ANARCI callable.
    """
    if callable(sequences_or_anarci_fn):
        anarci_fn = sequences_or_anarci_fn
        sequences = ids_or_sequences
        results: List[Optional[Dict[str, Any]]] = []
        for index, sequence in enumerate(sequences):
            sequence_id = f"sequence_{index}"
            results.append(number_sequence(sequence, sequence_id, anarci_fn))
        return results

    return number_sequences_wsl(ids_or_sequences, sequences_or_anarci_fn, batch_size)


def hallmark_residues(
    numbered_residues: List[Tuple[int, str]],
    positions: Tuple[int, ...] = HALLMARK_POSITIONS,
) -> Dict[int, str]:
    """Extract the VHH hallmark-tetrad residues at given IMGT positions."""
    at_position = {position: residue for position, residue in numbered_residues}
    return {position: at_position.get(position, "?") for position in positions}


def numbering_to_pairs(numbering: List[Tuple[int, str, str]]) -> List[Tuple[int, str]]:
    """Drop the insertion code from raw ANARCI triples, keeping position order."""
    return [(position, residue) for position, _insertion, residue in numbering]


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
    chain_types: "Counter[str] | None" = None,
    hallmarks: List[Dict[int, str]] | None = None,
) -> None:
    """Print numbering success, chain-type, hallmark, and CDR summaries."""
    successful_sequences = len(numbered_regions)
    success_percentage = (
        100.0 * successful_sequences / total_sequences
        if total_sequences
        else 0.0
    )

    print("ANARCI Numbering Report (VHH, IMGT scheme)")
    print("-" * 36)
    print(f"Total sequences: {total_sequences:,}")
    print(f"Successfully numbered sequences: {successful_sequences:,}")
    print(f"Failed sequences: {failed_sequences:,}")
    print(f"Success percentage: {success_percentage:.2f}%")

    if chain_types is not None:
        print("\nChain type distribution")
        print("-" * 36)
        for chain_type, count in chain_types.most_common():
            print(f"{chain_type}: {count:,}")

    print("\nCDR length distributions")
    print("-" * 36)
    for region_name in ("CDR1", "CDR2", "CDR3"):
        distribution = length_distribution(numbered_regions, region_name)
        print(f"{region_name}: {format_distribution(distribution)}")

    if hallmarks is not None:
        print("\nHallmark tetrad distributions (IMGT 37/44/45/47)")
        print("-" * 36)
        for position in HALLMARK_POSITIONS:
            counts = Counter(entry[position] for entry in hallmarks)
            top = ", ".join(
                f"{residue}: {count}" for residue, count in counts.most_common(5)
            )
            print(f"{position}: {top}")


def main() -> None:
    """Run VHH numbering on the full labeled set and print the report."""
    if not anarci_available():
        print("ANARCI Numbering Report (VHH, IMGT scheme)")
        print("-" * 36)
        print(
            "Numbering cannot be performed: ANARCI is not reachable via the "
            "WSL bridge in this environment. See module docstring for the "
            "install recipe (WSL Ubuntu + user-space Miniforge + "
            "`conda create -n anarci -c conda-forge -c bioconda hmmer anarci`). "
            "The Phase 3 direct-import helpers (`load_anarci`, `number_sequence`) "
            "remain available for environments where ANARCI is importable."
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

    ids = labels[ID_COLUMN].astype(str).tolist()
    print(f"Running ANARCI on {len(sequences):,} sequences via WSL (batched)...")
    numbering_results = number_sequences(ids, sequences)

    numbered_regions: List[Dict[str, str]] = []
    hallmarks: List[Dict[int, str]] = []
    chain_types: "Counter[str]" = Counter()
    failed_sequences = 0

    for result in numbering_results:
        if result is None:
            failed_sequences += 1
            continue
        pairs = numbering_to_pairs(result["numbering"])
        numbered_regions.append(split_regions(pairs))
        hallmarks.append(hallmark_residues(pairs))
        chain_types[result["chain_type"]] += 1

    print_numbering_report(
        total_sequences=len(sequences),
        numbered_regions=numbered_regions,
        failed_sequences=failed_sequences,
        chain_types=chain_types,
        hallmarks=hallmarks,
    )


if __name__ == "__main__":
    main()
