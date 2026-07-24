"""
Single source of truth for HER2 residue identity used across this repository.

PROVISIONAL MODULE, STILL BLOCKED as of 2026-07-25 (checked against the
SEPIQ 2026 training data release and the SEPIQ 2026 Challenge HF Space).
See docs/gates.md, gate G2/G2b, for the full evidence trail. Short version:
no submission format, template, or example file has been published yet —
the Space states verbatim that "exact submission formats, file templates,
and platform-specific instructions are still being finalized" and
"submission templates: to be added." There is nothing to resolve G2
against yet, so the numbering below is deliberately left provisional
rather than guessed. Re-check the challenge Space before writing any
modelling code that depends on residue indices.

Every other module MUST go through get_residue_ids() / n_residues() instead
of importing constants directly, so that resolving G2 only requires editing
this one file.
"""

HER2_UNIPROT = "P04626"  # reference accession; sequence to be filled in Phase 0A

NUMBERING_SCHEME = "PROVISIONAL"  # BLOCKED(G2b): no submission spec published yet; see docs/gates.md

# BLOCKED(G2b): PLACEHOLDER residue set. The dataset's own antigen reagent has
# no stated construct/domain boundary either (docs/gates.md, G10) - both the
# submission numbering AND the biological construct are open. Do not replace
# this until a real submission spec or example file exists to check it against.
PROVISIONAL_RESIDUE_IDS = list(range(1, 631))


def get_residue_ids() -> list[int]:
    """Return the current (provisional) list of scored HER2 residue IDs."""
    return list(PROVISIONAL_RESIDUE_IDS)


def n_residues() -> int:
    """Return the number of currently defined (provisional) residue IDs."""
    return len(PROVISIONAL_RESIDUE_IDS)
