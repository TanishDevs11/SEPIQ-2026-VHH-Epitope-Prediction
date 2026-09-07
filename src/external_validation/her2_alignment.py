"""Phase 7 external validation, Task 3: HER2 residue-numbering alignment.

**Why this module exists, a real finding, not a hypothetical.** The frozen
HER2 pipeline's "provisional" residue numbering
(`src/her2_numbering.py::PROVISIONAL_RESIDUE_IDS`, 1-630) is not an
abstract index - it IS 1N8Z chain C's own author residue numbering
(`src/priors.py` builds the composite prior directly from 1N8Z/1S78's
author-numbered contacts). Checking directly rather than assuming: 9MTE and
9MTX's HER2 antigen chains use a DIFFERENT author numbering than 1N8Z for
the identical sequence - 1N8Z chain C residue 2 ('Q') is 9MTE chain C
residue 24 ('Q'), a uniform +22 offset for that entry (verified by
sequence, not by ID subtraction, since a uniform offset cannot be assumed
correct without checking - and 9MTX's chain carries a couple of amino-acid
differences from 1N8Z on top of a similar offset, so a single constant
would not be exactly right there either). Comparing "true epitope residue
400" (9MTE's own numbering) against "predicted footprint at residue 400"
(1N8Z's numbering) without correcting for this would silently compare
unrelated residues. This module performs a real pairwise sequence
alignment (Biopython's `PairwiseAligner`, BLOSUM62, affine gaps) between
each external HER2 chain and 1N8Z chain C, and returns an explicit
residue-id mapping - built once, checked for sanity, then reused by
`claim_b.py` for every comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import PDBParser

from src.external_validation.structures import _chain_sequence, _heavy_atom_ca_residues

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_PDB_PATH = REPO_ROOT / "data" / "reference" / "pdb" / "1N8Z.pdb"
REFERENCE_CHAIN_ID = "C"


def load_reference_her2_chain() -> Tuple[List[int], str]:
    """1N8Z chain C's own author residue IDs + sequence - the numbering
    every frozen prior/footprint/classifier prediction in this project is
    indexed against."""
    structure = PDBParser(QUIET=True).get_structure("1N8Z", str(REFERENCE_PDB_PATH))
    chain = structure[0][REFERENCE_CHAIN_ID]
    residue_ids, _coords = _heavy_atom_ca_residues(chain)
    sequence = _chain_sequence(chain)
    return residue_ids, sequence


def align_residue_ids_to_reference(
    query_residue_ids: List[int],
    query_sequence: str,
    reference_residue_ids: List[int],
    reference_sequence: str,
) -> Tuple[Dict[int, int], float]:
    """Map query chain residue_id -> 1N8Z-equivalent residue_id, for every
    position that aligns (substitutions included, insertions/deletions on
    either side dropped - there is no equivalent reference residue for
    those by definition)."""
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.mode = "global"

    alignment = aligner.align(query_sequence, reference_sequence)[0]
    query_blocks, reference_blocks = alignment.aligned

    mapping: Dict[int, int] = {}
    n_mismatches = 0
    n_matched = 0
    for (q_start, q_end), (r_start, r_end) in zip(query_blocks, reference_blocks):
        for offset in range(q_end - q_start):
            q_pos, r_pos = q_start + offset, r_start + offset
            mapping[query_residue_ids[q_pos]] = reference_residue_ids[r_pos]
            n_matched += 1
            if query_sequence[q_pos] != reference_sequence[r_pos]:
                n_mismatches += 1

    identity = 1.0 - n_mismatches / n_matched if n_matched else 0.0
    return mapping, identity


def build_her2_mapping(query_residue_ids: List[int], query_sequence: str) -> Tuple[Dict[int, int], float]:
    ref_ids, ref_seq = load_reference_her2_chain()
    return align_residue_ids_to_reference(query_residue_ids, query_sequence, ref_ids, ref_seq)
