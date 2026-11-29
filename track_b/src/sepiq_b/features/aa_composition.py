"""Amino-acid composition, dipeptide composition, and physico-chemical features.

All three are computed from the sequence string alone, which is the only
inference-time-available column in the corpus (SPEC.md section 3). Nothing
here can see a label, an IE-score or a read count, by construction: these
functions take a sequence iterable, not a DataFrame.

Scales used, with sources, because an undocumented hydrophobicity scale is an
unreproducible feature:

* **Kyte-Doolittle hydropathy** (J Mol Biol 157:105-132, 1982) -- the standard
  hydropathy scale.
* **Monoisotopic residue masses** for molecular weight.
* **Side-chain pKa values** (Lehninger) for the isoelectric-point estimate.

The dipeptide block is 400 columns of mostly-zero counts for a ~120-aa
sequence, so it is returned sparse. At 1.8M rows a dense 400-column float64
matrix would be ~5.8 GB; sparse CSR is a few hundred MB.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(ALPHABET)}

# Kyte & Doolittle (1982) hydropathy index.
HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Monoisotopic residue masses (Da), i.e. free amino acid minus water.
RESIDUE_MASS = {
    "A": 71.03711, "C": 103.00919, "D": 115.02694, "E": 129.04259,
    "F": 147.06841, "G": 57.02146, "H": 137.05891, "I": 113.08406,
    "K": 128.09496, "L": 113.08406, "M": 131.04049, "N": 114.04293,
    "P": 97.05276, "Q": 128.05858, "R": 156.10111, "S": 87.03203,
    "T": 101.04768, "V": 99.06841, "W": 186.07931, "Y": 163.06333,
}
WATER_MASS = 18.01056

AROMATIC = set("FWY")
# Residues with a charged side chain at physiological pH.
POSITIVE = set("KR")
NEGATIVE = set("DE")
# Histidine is partially protonated at pH 7.4; counted at a fractional weight
# rather than as a full positive, which would overstate net charge.
HISTIDINE_FRACTION = 0.1

POLAR = set("STNQCYH")
TINY = set("AGCS")
ALIPHATIC = set("AVLIM")

# Side-chain pKa values plus the terminal pKas, for the pI estimate.
PKA_SIDE = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07, "H": 6.00, "K": 10.53, "R": 12.48}
PKA_N_TERM = 9.69
PKA_C_TERM = 2.34

PHYSCHEM_NAMES = (
    "length",
    "mean_hydropathy",
    "hydropathy_std",
    "max_hydrophobic_window5",
    "net_charge_ph7",
    "fraction_positive",
    "fraction_negative",
    "fraction_aromatic",
    "fraction_polar",
    "fraction_tiny",
    "fraction_aliphatic",
    "molecular_weight",
    "isoelectric_point",
    "cysteine_count",
    "proline_count",
    "glycine_count",
    "sequence_entropy",
)


def _clean(sequence: str) -> str:
    """Drop non-canonical characters.

    G1 already quarantines and *reports* rows containing them; by the time a
    sequence reaches here, dropping a stray character is the right behaviour
    rather than a silent data loss, because the row has been accounted for.
    """
    return "".join(c for c in sequence.upper() if c in AA_INDEX)


# ---------------------------------------------------------------------------
# Amino-acid composition (20 features)
# ---------------------------------------------------------------------------


def aa_composition(sequences: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    """Fraction of each canonical amino acid. Rows sum to 1 (or 0 if empty)."""
    sequences = list(sequences)
    matrix = np.zeros((len(sequences), len(ALPHABET)), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        cleaned = _clean(str(sequence))
        if not cleaned:
            continue
        counts = np.zeros(len(ALPHABET), dtype=np.float32)
        for char in cleaned:
            counts[AA_INDEX[char]] += 1.0
        matrix[row] = counts / len(cleaned)
    return matrix, [f"aac_{aa}" for aa in ALPHABET]


# ---------------------------------------------------------------------------
# Dipeptide composition (400 features, sparse)
# ---------------------------------------------------------------------------


def dipeptide_composition(
    sequences: Iterable[str],
) -> tuple[sparse.csr_matrix, list[str]]:
    """Fraction of each of the 400 ordered amino-acid pairs.

    Returned sparse: a ~120-aa sequence has at most 119 non-zero pairs out of
    400, so the matrix is >70% zeros even before scaling to 1.8M rows.
    """
    sequences = list(sequences)
    n_features = len(ALPHABET) ** 2
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []

    for sequence in sequences:
        cleaned = _clean(str(sequence))
        if len(cleaned) < 2:
            indptr.append(len(indices))
            continue
        counts: dict[int, float] = {}
        for i in range(len(cleaned) - 1):
            key = AA_INDEX[cleaned[i]] * len(ALPHABET) + AA_INDEX[cleaned[i + 1]]
            counts[key] = counts.get(key, 0.0) + 1.0
        total = float(len(cleaned) - 1)
        for key in sorted(counts):
            indices.append(key)
            data.append(counts[key] / total)
        indptr.append(len(indices))

    matrix = sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(sequences), n_features),
    )
    names = [f"dpc_{a}{b}" for a in ALPHABET for b in ALPHABET]
    return matrix, names


# ---------------------------------------------------------------------------
# Physico-chemical summary (17 features)
# ---------------------------------------------------------------------------


def _net_charge(sequence: str, ph: float = 7.0) -> float:
    """Henderson-Hasselbalch net charge, used by the pI bisection."""
    charge = 0.0
    # Termini.
    charge += 1.0 / (1.0 + 10.0 ** (ph - PKA_N_TERM))
    charge -= 1.0 / (1.0 + 10.0 ** (PKA_C_TERM - ph))
    for residue, pka in PKA_SIDE.items():
        count = sequence.count(residue)
        if not count:
            continue
        if residue in ("K", "R", "H"):
            charge += count / (1.0 + 10.0 ** (ph - pka))
        else:
            charge -= count / (1.0 + 10.0 ** (pka - ph))
    return charge


def isoelectric_point(sequence: str, tolerance: float = 0.01) -> float:
    """pH at which net charge is zero, by bisection on :func:`_net_charge`.

    Bisection rather than a lookup table because net charge is monotonically
    decreasing in pH, so bisection is exact to the tolerance and needs no
    calibration data.
    """
    if not sequence:
        return 7.0
    low, high = 0.0, 14.0
    for _ in range(100):
        mid = (low + high) / 2.0
        charge = _net_charge(sequence, mid)
        if abs(charge) < tolerance or (high - low) < tolerance:
            return mid
        if charge > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _shannon_entropy(sequence: str) -> float:
    """Composition entropy, in bits. Low values flag low-complexity regions."""
    if not sequence:
        return 0.0
    _, counts = np.unique(list(sequence), return_counts=True)
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def physicochemical(sequences: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    """Seventeen interpretable scalars per sequence.

    Interpretability is the point: when LightGBM's SHAP values say
    ``mean_hydropathy`` matters, that is a statement a biologist can check
    against paratope chemistry. A 4096-dimensional hashed k-mer block cannot
    produce a statement like that.
    """
    sequences = list(sequences)
    matrix = np.zeros((len(sequences), len(PHYSCHEM_NAMES)), dtype=np.float32)

    for row, raw in enumerate(sequences):
        cleaned = _clean(str(raw))
        length = len(cleaned)
        if length == 0:
            continue

        hydropathy = np.array([HYDROPATHY[c] for c in cleaned], dtype=np.float64)
        # Most hydrophobic 5-residue window: a crude proxy for a buried or
        # membrane-interacting stretch, which a mean over 120 residues hides.
        if length >= 5:
            window = np.convolve(hydropathy, np.ones(5) / 5.0, mode="valid")
            max_window = float(window.max())
        else:
            max_window = float(hydropathy.mean())

        n_positive = sum(1 for c in cleaned if c in POSITIVE)
        n_negative = sum(1 for c in cleaned if c in NEGATIVE)
        n_histidine = cleaned.count("H")

        values = (
            float(length),
            float(hydropathy.mean()),
            float(hydropathy.std()),
            max_window,
            float(n_positive + HISTIDINE_FRACTION * n_histidine - n_negative),
            n_positive / length,
            n_negative / length,
            sum(1 for c in cleaned if c in AROMATIC) / length,
            sum(1 for c in cleaned if c in POLAR) / length,
            sum(1 for c in cleaned if c in TINY) / length,
            sum(1 for c in cleaned if c in ALIPHATIC) / length,
            float(sum(RESIDUE_MASS[c] for c in cleaned) + WATER_MASS),
            isoelectric_point(cleaned),
            float(cleaned.count("C")),
            float(cleaned.count("P")),
            float(cleaned.count("G")),
            _shannon_entropy(cleaned),
        )
        matrix[row] = values

    return matrix, list(PHYSCHEM_NAMES)


def feature_names() -> dict[str, Sequence[str]]:
    """Block name -> feature names, for callers that need the layout only."""
    return {
        "aac": [f"aac_{aa}" for aa in ALPHABET],
        "dpc": [f"dpc_{a}{b}" for a in ALPHABET for b in ALPHABET],
        "physchem": list(PHYSCHEM_NAMES),
    }
