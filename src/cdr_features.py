"""ANARCI/IMGT-derived CDR-region features for VHH sequences (Phase 4).

This is the untested-until-Phase-4 edge the project's plan always intended:
whole-sequence physicochemical descriptors (`src/features.py`) treat a VHH as
an unstructured bag of residues, but antigen contact is concentrated in the
three CDR loops - especially CDR3, which in camelid VHH is unusually long
(this project's real-data validation: mean 14.7 aa, up to 29) and does most
of the antigen-recognition work a light chain would otherwise share.

Numbering comes from `src/numbering.py` (ANARCI via the WSL bridge,
VERIFIED against this project's real data - see that module's docstring).
Sequences are the same tail-stripped ones every other Phase 2/3/4 module
uses, via `src.clustering.load_labeled_sequences_stripped()`.

Feature groups, CDR3-weighted as instructed (Phase 4 Task 2):
  - CDR1/2/3 lengths.
  - Per-CDR physicochemical aggregates (net charge at pH 7.4, GRAVY,
    aromaticity, fraction aromatic, fraction charged) for all three CDRs.
    Full 20-amino-acid composition is computed for CDR3 only - giving CDR3
    materially more feature resolution than CDR1/CDR2, consistent with it
    being the dominant antigen-contact loop, while keeping CDR1/CDR2 to
    compact summaries so per-competitor feature count doesn't run away
    relative to the ~500-800 usable training rows per competitor.
  - Hallmark tetrad (IMGT 37/44/45/47), one-hot over each position's most
    common residues (from this project's real full-dataset distribution)
    plus an "other" bucket.
  - Extra-cysteine features: VHH has 2 canonical Ig-fold cysteines: beyond
    that, extra cysteine pairs are the structural signature of the
    non-canonical CDR1-CDR3 (or CDR2-CDR3) disulfide bonds common in
    camelid nanobodies (Type 2/3 VHH). Counted, not positionally verified
    as paired - this is a presence signal, not a certified disulfide model.
  - CDR3-restricted 3-mers: presence/count of the top-N most frequent
    3-mers observed in this dataset's CDR3 regions. Framework and CDR1/2
    are deliberately not k-mer'd - the instruction is to test whether
    CDR3-local motifs carry signal, not to reproduce whole-sequence
    k-mer features under a different name.

Sequences ANARCI failed to number (see `src/numbering.py` - 2/19,367 in
this project's data, both extreme length-tail outliers) are flagged via
`numbering_success = False` rather than raising; every other Phase-4
feature column is NaN for those rows so a caller can decide whether to
impute or drop them, and no descriptor is silently computed on unnumbered
or partially-numbered sequences.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from src.clustering import ID_COLUMN
from src.numbering import (
    HALLMARK_POSITIONS,
    anarci_available,
    get_labels_path,
    hallmark_residues,
    load_labels_with_sequences,
    number_sequences,
    numbering_to_pairs,
    split_regions,
    validate_sequences,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NUMBERING_CACHE_PATH = REPO_ROOT / "data" / "interim" / "anarci_numbering_cache.parquet"

CDR_NAMES = ("CDR1", "CDR2", "CDR3")
CANONICAL_CYSTEINE_COUNT = 2  # the conserved Ig-fold intradomain disulfide pair
TOP_N_KMERS = 20
KMER_LENGTH = 3

# Most common residue observed at each hallmark position across this
# project's full 19,367-sequence labeled set (src/numbering.py validation
# run, 2026-08-03) - used as fixed one-hot categories so the encoding is
# stable across train/test splits rather than fit per-fold.
HALLMARK_TOP_CATEGORIES: Dict[int, Tuple[str, ...]] = {
    37: ("Y", "N", "S", "F", "D"),
    44: ("Q", "R", "E", "P", "H"),
    45: ("A", "T", "V", "G", "P"),
    47: ("G", "E", "R", "D", "A"),
}


def standard_amino_acids() -> Tuple[str, ...]:
    """Return the 20 standard amino acids in stable feature-column order."""
    return (
        "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
        "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
    )


def _physicochemical_aggregates(sequence: str, prefix: str) -> Dict[str, float]:
    """Compute the shared 5-value physicochemical aggregate block for one region.

    Args:
        sequence: Amino acid substring for one CDR (may be empty if ANARCI
            numbered zero residues in that region for this sequence).
        prefix: Feature name prefix, e.g. ``"cdr1"``.

    Returns:
        Mapping of ``{prefix}_{descriptor}`` to value. All values are 0.0 for
        an empty region rather than raising, since a zero-length CDR is a
        real (if rare) biological outcome, not an error.
    """
    if not sequence:
        return {
            f"{prefix}_net_charge_ph7_4": 0.0,
            f"{prefix}_gravy": 0.0,
            f"{prefix}_aromaticity": 0.0,
            f"{prefix}_fraction_aromatic": 0.0,
            f"{prefix}_fraction_charged": 0.0,
        }

    analysis = ProteinAnalysis(sequence)
    aromatic = set("FWY")
    charged = set("DEKR")
    length = len(sequence)
    return {
        f"{prefix}_net_charge_ph7_4": analysis.charge_at_pH(7.4),
        f"{prefix}_gravy": analysis.gravy(),
        f"{prefix}_aromaticity": analysis.aromaticity(),
        f"{prefix}_fraction_aromatic": sum(1 for r in sequence if r in aromatic) / length,
        f"{prefix}_fraction_charged": sum(1 for r in sequence if r in charged) / length,
    }


def _cdr3_composition(sequence: str) -> Dict[str, float]:
    """Full 20-amino-acid composition for CDR3 only (CDR3-weighted resolution)."""
    if not sequence:
        return {f"cdr3_aa_{aa}_frequency": 0.0 for aa in standard_amino_acids()}
    length = len(sequence)
    return {
        f"cdr3_aa_{aa}_frequency": sequence.count(aa) / length
        for aa in standard_amino_acids()
    }


def hallmark_one_hot(hallmarks: Dict[int, str]) -> Dict[str, int]:
    """One-hot encode the hallmark tetrad against fixed top categories + 'other'."""
    features: Dict[str, int] = {}
    for position in HALLMARK_POSITIONS:
        observed = hallmarks.get(position, "?")
        categories = HALLMARK_TOP_CATEGORIES[position]
        for category in categories:
            features[f"hallmark_{position}_{category}"] = int(observed == category)
        features[f"hallmark_{position}_other"] = int(
            observed not in categories and observed != "?"
        )
    return features


def extra_cysteine_features(
    full_sequence_pairs: List[Tuple[int, str]],
    regions: Dict[str, str],
) -> Dict[str, int]:
    """Count cysteines beyond the canonical Ig-fold pair.

    Args:
        full_sequence_pairs: Every numbered ``(position, residue)`` pair for
            one VHH domain (framework + CDR, in order).
        regions: This sequence's region-name -> substring mapping (from
            ``split_regions``), used to count CDR-restricted cysteines.

    Returns:
        Total, extra-beyond-canonical, and CDR-restricted cysteine counts,
        plus a binary flag for "has enough extra cysteines to plausibly pair
        into a non-canonical disulfide" (>= 2 extra).
    """
    total_cysteines = sum(1 for _position, residue in full_sequence_pairs if residue == "C")
    extra_cysteines = max(0, total_cysteines - CANONICAL_CYSTEINE_COUNT)
    cdr_cysteines = sum(regions[name].count("C") for name in CDR_NAMES)
    return {
        "total_cysteine_count": total_cysteines,
        "extra_cysteine_count": extra_cysteines,
        "cdr_cysteine_count": cdr_cysteines,
        "has_extra_disulfide_candidate": int(extra_cysteines >= 2),
    }


def top_cdr3_kmers(cdr3_sequences: List[str], top_n: int = TOP_N_KMERS, k: int = KMER_LENGTH) -> List[str]:
    """Return the ``top_n`` most frequent ``k``-mers across a corpus of CDR3 sequences."""
    counts: Counter[str] = Counter()
    for sequence in cdr3_sequences:
        if len(sequence) < k:
            continue
        counts.update(sequence[i : i + k] for i in range(len(sequence) - k + 1))
    return [kmer for kmer, _count in counts.most_common(top_n)]


def cdr3_kmer_features(cdr3_sequence: str, vocabulary: List[str], k: int = KMER_LENGTH) -> Dict[str, int]:
    """Count occurrences of each vocabulary k-mer within one sequence's CDR3."""
    if not cdr3_sequence or len(cdr3_sequence) < k:
        return {f"cdr3_kmer_{kmer}": 0 for kmer in vocabulary}
    observed: Counter[str] = Counter(
        cdr3_sequence[i : i + k] for i in range(len(cdr3_sequence) - k + 1)
    )
    return {f"cdr3_kmer_{kmer}": observed.get(kmer, 0) for kmer in vocabulary}


def build_or_load_numbering_cache(force_rebuild: bool = False) -> pd.DataFrame:
    """Return per-clone ANARCI numbering, building and caching it if needed.

    The cache lives under ``data/interim/`` (gitignored - regenerable from
    committed inputs plus ANARCI, same convention as every other interim
    artifact in this project) so repeated feature-building runs don't repay
    the ~3-minute WSL numbering cost every time.

    Args:
        force_rebuild: Recompute and overwrite the cache even if present.

    Returns:
        One row per labeled clone: ``ID_COLUMN``, ``numbering_success``,
        ``chain_type``, CDR region substrings (``cdr1``/``cdr2``/``cdr3``),
        hallmark residues, and the full ordered ``(position, residue)``
        numbering (as a list column, framework included) for cysteine
        counting.

    Raises:
        RuntimeError: If the cache is missing/stale and ANARCI is not
            reachable via the WSL bridge (see ``src.numbering.anarci_available``).
    """
    if NUMBERING_CACHE_PATH.exists() and not force_rebuild:
        return pd.read_parquet(NUMBERING_CACHE_PATH)

    if not anarci_available():
        raise RuntimeError(
            "ANARCI is not reachable via the WSL bridge and no numbering "
            f"cache exists at {NUMBERING_CACHE_PATH}. See src/numbering.py's "
            "module docstring for the install recipe."
        )

    labels = load_labels_with_sequences(get_labels_path())
    sequences = validate_sequences(labels)
    ids = labels[ID_COLUMN].astype(str).tolist()

    print(f"Building ANARCI numbering cache for {len(sequences):,} sequences via WSL...")
    raw_results = number_sequences(ids, sequences)

    rows = []
    for clone_id, result in zip(ids, raw_results):
        if result is None:
            rows.append(
                {
                    ID_COLUMN: clone_id,
                    "numbering_success": False,
                    "chain_type": None,
                    "cdr1": "",
                    "cdr2": "",
                    "cdr3": "",
                    "hallmark_37": "?",
                    "hallmark_44": "?",
                    "hallmark_45": "?",
                    "hallmark_47": "?",
                    "numbering_positions": [],
                    "numbering_residues": [],
                }
            )
            continue

        pairs = numbering_to_pairs(result["numbering"])
        regions = split_regions(pairs)
        hallmarks = hallmark_residues(pairs)
        rows.append(
            {
                ID_COLUMN: clone_id,
                "numbering_success": True,
                "chain_type": result["chain_type"],
                "cdr1": regions["CDR1"],
                "cdr2": regions["CDR2"],
                "cdr3": regions["CDR3"],
                "hallmark_37": hallmarks[37],
                "hallmark_44": hallmarks[44],
                "hallmark_45": hallmarks[45],
                "hallmark_47": hallmarks[47],
                "numbering_positions": [position for position, _residue in pairs],
                "numbering_residues": [residue for _position, residue in pairs],
            }
        )

    cache = pd.DataFrame(rows)
    NUMBERING_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache.to_parquet(NUMBERING_CACHE_PATH)
    n_failed = int((~cache["numbering_success"]).sum())
    print(
        f"Numbering cache written to {NUMBERING_CACHE_PATH} "
        f"({len(cache) - n_failed:,}/{len(cache):,} numbered successfully)."
    )
    return cache


def _build_feature_record(row: Dict, cdr3_vocabulary: List[str]) -> Dict:
    """Build one CDR feature record from a numbering result, shared by the
    cache-backed (training corpus) and direct (arbitrary new sequences)
    paths below so the two can never silently drift apart in schema.

    Args:
        row: Mapping with ``numbering_success`` and, if True, ``cdr1``/
            ``cdr2``/``cdr3``, ``hallmark_37/44/45/47``, and
            ``numbering_positions``/``numbering_residues``.
        cdr3_vocabulary: Fixed k-mer vocabulary (must come from the TRAINING
            corpus for any row that will be fed to an already-fit model, so
            column identity matches - see ``build_cdr_features_for_sequences``).
    """
    if not row["numbering_success"]:
        record = {"numbering_success": False}
        for name in ("cdr1", "cdr2", "cdr3"):
            record.update(_physicochemical_aggregates("", name))
        record["cdr1_length"] = 0
        record["cdr2_length"] = 0
        record["cdr3_length"] = 0
        record.update(_cdr3_composition(""))
        record.update(hallmark_one_hot({}))
        record.update(
            {
                "total_cysteine_count": 0,
                "extra_cysteine_count": 0,
                "cdr_cysteine_count": 0,
                "has_extra_disulfide_candidate": 0,
            }
        )
        record.update(cdr3_kmer_features("", cdr3_vocabulary))
        return record

    regions = {"CDR1": row["cdr1"], "CDR2": row["cdr2"], "CDR3": row["cdr3"]}
    full_pairs = list(zip(row["numbering_positions"], row["numbering_residues"]))

    record = {"numbering_success": True}
    record["cdr1_length"] = len(row["cdr1"])
    record["cdr2_length"] = len(row["cdr2"])
    record["cdr3_length"] = len(row["cdr3"])
    record.update(_physicochemical_aggregates(row["cdr1"], "cdr1"))
    record.update(_physicochemical_aggregates(row["cdr2"], "cdr2"))
    record.update(_physicochemical_aggregates(row["cdr3"], "cdr3"))
    record.update(_cdr3_composition(row["cdr3"]))
    record.update(
        hallmark_one_hot(
            {
                37: row["hallmark_37"],
                44: row["hallmark_44"],
                45: row["hallmark_45"],
                47: row["hallmark_47"],
            }
        )
    )
    record.update(extra_cysteine_features(full_pairs, regions))
    record.update(cdr3_kmer_features(row["cdr3"], cdr3_vocabulary))
    return record


def build_cdr_feature_dataframe(
    labels: pd.DataFrame,
    numbering_cache: Optional[pd.DataFrame] = None,
    cdr3_vocabulary: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build the CDR-region feature arm for a labels frame with an ID column.

    Args:
        labels: Any dataframe containing ``ID_COLUMN`` (does not need a
            ``sequence`` column - numbering is looked up from the cache).
        numbering_cache: Pre-loaded numbering cache; built/loaded via
            ``build_or_load_numbering_cache()`` if omitted.
        cdr3_vocabulary: Fixed CDR3 k-mer vocabulary. If omitted (the
            default, matching prior behavior), it is derived from this
            call's own numbered rows - correct for building a training
            arm, but callers scoring new sequences against an already-fit
            model must pass the TRAINING call's vocabulary explicitly so
            columns line up (see ``build_cdr_features_for_sequences``).

    Returns:
        One row per input row (same order, same index), with a
        ``numbering_success`` column plus all CDR-derived feature columns.
        Rows where ANARCI failed to number the sequence have
        ``numbering_success == False`` and every other feature column 0.0 -
        callers should check this column before trusting a row's CDR
        features, rather than assuming zero means "no signal."
    """
    if numbering_cache is None:
        numbering_cache = build_or_load_numbering_cache()

    merged = labels[[ID_COLUMN]].merge(numbering_cache, on=ID_COLUMN, how="left")
    if merged["numbering_success"].isna().any():
        missing = int(merged["numbering_success"].isna().sum())
        raise ValueError(
            f"{missing} row(s) have no matching entry in the ANARCI numbering "
            "cache - rebuild it with build_or_load_numbering_cache(force_rebuild=True)."
        )

    if cdr3_vocabulary is None:
        cdr3_vocabulary = top_cdr3_kmers(
            merged.loc[merged["numbering_success"], "cdr3"].tolist()
        )

    records = [_build_feature_record(row, cdr3_vocabulary) for _, row in merged.iterrows()]
    return pd.DataFrame.from_records(records, index=labels.index)


def build_cdr_features_for_sequences(
    ids: List[str],
    sequences: List[str],
    cdr3_vocabulary: List[str],
) -> pd.DataFrame:
    """Build CDR features for arbitrary new sequences (not the labeled corpus).

    Runs ANARCI directly via the WSL bridge (``src.numbering.number_sequences``)
    rather than reading the training-corpus cache, since these sequences (e.g.
    the blind scored targets) were never added to it. ``cdr3_vocabulary`` MUST
    be the vocabulary produced when building the TRAINING feature arm, or the
    returned columns will not align with an already-fit model's expected
    input - this function never derives its own vocabulary for that reason.

    Args:
        ids: Stable identifiers, one per sequence (for error messages only).
        sequences: Normalized VHH amino acid sequences.
        cdr3_vocabulary: Fixed k-mer vocabulary from the training arm.

    Returns:
        One row per input sequence, same schema as ``build_cdr_feature_dataframe``.
    """
    from src.numbering import number_sequences, numbering_to_pairs

    raw_results = number_sequences(ids, sequences)

    rows = []
    for result in raw_results:
        if result is None:
            rows.append({"numbering_success": False})
            continue
        pairs = numbering_to_pairs(result["numbering"])
        regions = split_regions(pairs)
        hallmarks = hallmark_residues(pairs)
        rows.append(
            {
                "numbering_success": True,
                "cdr1": regions["CDR1"],
                "cdr2": regions["CDR2"],
                "cdr3": regions["CDR3"],
                "hallmark_37": hallmarks[37],
                "hallmark_44": hallmarks[44],
                "hallmark_45": hallmarks[45],
                "hallmark_47": hallmarks[47],
                "numbering_positions": [p for p, _r in pairs],
                "numbering_residues": [r for _p, r in pairs],
            }
        )

    records = [_build_feature_record(row, cdr3_vocabulary) for row in rows]
    return pd.DataFrame.from_records(records)


def print_feature_report(features: pd.DataFrame) -> None:
    """Print a concise CDR feature extraction report to stdout."""
    n_success = int(features["numbering_success"].sum())
    print("CDR Feature Extraction Report (Phase 4)")
    print("-" * 36)
    print(f"Total sequences: {len(features):,}")
    print(f"Numbered successfully: {n_success:,}")
    print(f"Numbering failed (flagged, zero-filled): {len(features) - n_success:,}")
    print(f"Total CDR feature columns: {features.shape[1] - 1:,}")
    print("\nCDR3 length summary (numbered rows only)")
    print("-" * 36)
    print(features.loc[features["numbering_success"], "cdr3_length"].describe().to_string())


def main() -> None:
    """Build CDR features for the frozen labeled set and print the report."""
    labels = load_labels_with_sequences(get_labels_path())
    features = build_cdr_feature_dataframe(labels[[ID_COLUMN]])
    print_feature_report(features)


if __name__ == "__main__":
    main()
