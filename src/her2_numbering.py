"""
Single source of truth for HER2 residue identity used across this repository.

PROVISIONAL MODULE. Nothing in here is a real, resolved residue numbering yet.
The real HER2 sequence/construct and the real scored residue set depend on
challenge gate G2 (numbering scheme: signal-peptide vs. mature vs. construct
coordinates) and are NOT yet known. Everything below is a placeholder that
lets the rest of the pipeline (and the submission format) be exercised
end-to-end before G2 is answered. Every other module MUST go through
get_residue_ids() / n_residues() instead of importing constants directly, so
that resolving G2 only requires editing this one file.
"""

HER2_UNIPROT = "P04626"  # reference accession; sequence to be filled in Phase 0A

NUMBERING_SCHEME = "PROVISIONAL"  # TODO(G2): resolve to signal-peptide/mature/construct numbering

# TODO(G2): PLACEHOLDER residue set. Replace with real ECD numbering once G2 is answered.
PROVISIONAL_RESIDUE_IDS = list(range(1, 631))


def get_residue_ids() -> list[int]:
    """Return the current (provisional) list of scored HER2 residue IDs."""
    return list(PROVISIONAL_RESIDUE_IDS)


def n_residues() -> int:
    """Return the number of currently defined (provisional) residue IDs."""
    return len(PROVISIONAL_RESIDUE_IDS)
