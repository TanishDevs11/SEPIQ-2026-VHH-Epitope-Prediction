"""
Single source of truth for HER2 residue identity used across this repository.

G2b RESOLVED 2026-08-16. The organizers emailed the exact HER2 antigen
construct used for the challenge (full-length UniProt P04626 numbering,
signal peptide INCLUDED, ECD + C-terminal 6xHis purification tag). See
docs/gates.md, gate G2b, and reports/g2b_closure.md for the full evidence
trail, the offset audit against 1N8Z/1S78, and what changed.

Every other module MUST go through get_residue_ids() / n_residues() instead
of importing constants directly, so that any future numbering change only
requires editing this one file.
"""

HER2_UNIPROT = "P04626"

NUMBERING_SCHEME = "P04626_full_length"  # G2b CLOSED 2026-08-16, organizer email; signal peptide included

# Provenance: organizer email, 2026-08-16. Verbatim HER2 antigen construct
# sequence used for the challenge (ECD + C-terminal 6xHis tag). Verified
# this session to match P04626[0:624] (full-length UniProt numbering,
# residues 1-624, signal peptide 1-22 included) EXACTLY, followed by a
# 6-residue "HHHHHH" tag that is NOT native HER2 sequence - it stands in for
# native P04626 residues 625-652 (the C-terminal 28 aa of the ECD, right up
# to the transmembrane boundary at 653), which are simply absent from this
# construct.
OFFICIAL_CONSTRUCT_SEQUENCE = (
    "MELAALCRWGLLLALLPPGAASTQVCTGTDMKLRLPASPETHLDMLRHLYQGCQVVQGNLELTYLPTNASL"
    "SFLQDIQEVQGYVLIAHNQVRQVPLQRLRIVRGTQLFEDNYALAVLDNGDPLNNTTPVTGASPGGLRELQL"
    "RSLTEILKGGVLIQRNPQLCYQDTILWKDIFHKNNQLALTLIDTNRSRACHPCSPMCKGSRCWGESSEDC"
    "QSLTRTVCAGGCARCKGPLPTDCCHEQCAAGCTGPKHSDCLACLHFNHSGICELHCPALVTYNTDTFESM"
    "PNPEGRYTFGASCVTACPYNYLSTDVGSCTLVCPLHNQEVTAEDGTQRCEKCSKPCARVCYGLGMEHLRE"
    "VRAVTSANIQEFAGCKKIFGSLAFLPESFDGDPASNTAPLQPEQLQVFETLEEITGYLYISAWPDSLPDL"
    "SVFQNLQVIRGRILHNGAYSLTLQGLGISWLGLRSLRELGSGLALIHHNTHLCFVHTVPWDQLFRNPHQA"
    "LLHTANRPEDECVGEGLACHQLCARGHCWGPGPTQCVNCSQFLRGQECVEECRVLQGLPREYVNARHCL"
    "PCHPECQPQNGSVTCFGPEADQCVACAHYKDPPFCVARCPSGVKPDLSYMPIWKFPDEEGACQHHHHHH"
)

HIS_TAG_SEQUENCE = "HHHHHH"
HIS_TAG_LENGTH = 6

# The HER2-native span of the construct, in P04626 full-length numbering.
# residues 1-22: signal peptide (organizer explicitly said "including the
# signal peptide"). residues 23-624: mature ECD, truncated 28 residues short
# of the natural ECD/TM boundary at 652 - the remainder of the ECD is
# replaced by the His tag.
CONSTRUCT_HER2_RESIDUE_RANGE = (1, 624)

# DECISION (documented, not assumed): the 6xHis tag is a purification
# handle, not HER2 sequence - it is EXCLUDED from the scored residue set.
# It also needs no numbering scheme of its own: because it replaces rather
# than extends the native chain (positions 625-630 of the raw construct
# stand in for native 625-652), there is no non-arbitrary P04626 index to
# assign it. Any submission format that scores per-residue epitope
# probability against "HER2 residues" should mean native HER2 residues
# only, so this repository never emits rows for the tag.
HIS_TAG_EXCLUDED_FROM_SCORING = True

# The real scored residue set: P04626 full-length residues 1-624 inclusive,
# His tag excluded per the decision above. Diffed against the prior
# PROVISIONAL_RESIDUE_IDS = range(1, 631) this session (docs/gates.md G2b,
# reports/g2b_closure.md): same start (1), shorter end (624 vs 630, -6
# residues) - but the raw endpoint similarity is misleading on its own. The
# provisional 630-length range was never actually full-length numbering in
# practice: src/priors.py built the composite prior directly from 1N8Z/1S78
# PDB author-numbered contacts (MATURE numbering, offset -22 from
# full-length), and used those numbers unmodified as if they were the final
# scored index. That silent mismatch is fixed in src/priors.py as part of
# this same closure (see its module docstring and reports/g2b_closure.md
# for the before/after footprint audit).
REAL_RESIDUE_IDS = list(range(1, 625))


def get_residue_ids() -> list[int]:
    """Return the current (P04626 full-length, His-tag-excluded) scored HER2 residue IDs."""
    return list(REAL_RESIDUE_IDS)


def n_residues() -> int:
    """Return the number of currently defined scored residue IDs."""
    return len(REAL_RESIDUE_IDS)
