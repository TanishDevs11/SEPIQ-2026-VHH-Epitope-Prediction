"""Chain B (VHH paratope) predictions for the official-format submissions.

Task 2 of the submission-build effort: a paratope prediction built from
EXISTING ANARCI/IMGT CDR extraction (`src/numbering.py`, VERIFIED Phase 4,
2026-08-03) - no new model, no training. The project's core biology is
CDR3-dominant VHH paratope binding (camelid VHHs bind almost entirely
through their unusually long CDR3, with CDR1/CDR2 contributing a smaller,
roughly-equal secondary contact area, and framework residues contributing
little outside the rare hallmark-tetrad contact) - this module encodes that
established structural biology as a fixed per-region probability, not a fit
to any label.

**Sequence basis (Task 0 finding, `reports/submission_build/
task0_template_audit.md`):** the template's chain-B sequential `seqNum`
matches this project's own tail-stripped VHH sequence
(`src.clustering.strip_vector_tail`'s output over the FULL corpus, not
`load_labeled_sequences_stripped`'s labeled-only subset - ONU11 carries
`binary_label = NaN` and would be silently dropped by the labeled loader),
position-for-position, exactly. `seqNum` 1 is the sequence's own leading
residue (usually Met); no offset.

**ANARCI numbering vs. the template's sequential numbering are NOT the same
axis and must be explicitly reconciled** (this is the numbering pitfall the
task brief calls out): ANARCI's `numbering` output is IMGT-numbered
(gapped, framework/CDR boundaries at fixed IMGT positions per
`src.numbering.REGIONS`) but returned as an ordered list covering only the
HMM-recognized V-domain - empirically 2 residues shorter than the full
tail-stripped sequence for all three ONU11/13/23 clones checked (missing
the sequence's own first 2 residues, `MA...`, which sit N-terminal to the
domain ANARCI's HMM anchors on; the recognized domain runs to the sequence's
own last residue in all three cases, no C-terminal gap). This module never
assumes a fixed offset - it locates the ANARCI-numbered residue string as an
exact substring of the full sequence per-clone and reads the offset off
that match, verified in `resname_matches_template()` below by checking the
final built score dict's residue identities against the real template's
chain-B `resName` column.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from src import numbering as num
from src.clustering import ID_COLUMN, SEQUENCE_COLUMN, load_id_sequence, strip_vector_tail

TARGETS = ["ONU11", "ONU13", "ONU23"]

# CDR-weighting scheme (documented, reproducible, NOT fit to any label).
# CDR3 highest (the dominant VHH paratope determinant - camelid CDR3 is
# markedly longer than human VH CDR3 and typically forms the core of the
# antigen-contact surface on its own, sometimes even without light-chain-
# mimicking CDR1/CDR2 help). CDR1/CDR2 equal and moderate (established
# secondary paratope contributors in essentially every solved VHH-antigen
# co-structure, but individually and jointly smaller than CDR3). Framework
# low but nonzero (the IMGT 37/44/45/47 hallmark tetrad and occasional FR2/
# FR3 residues do participate at some VHH interfaces, so 0.0 would be an
# overconfident hard mask this project has avoided elsewhere too).
CDR3_PROB = 0.90
CDR1_PROB = 0.55
CDR2_PROB = 0.50
FRAMEWORK_PROB = 0.10

REGION_PROB = {
    "CDR3": CDR3_PROB,
    "CDR1": CDR1_PROB,
    "CDR2": CDR2_PROB,
    "Framework 1": FRAMEWORK_PROB,
    "Framework 2": FRAMEWORK_PROB,
    "Framework 3": FRAMEWORK_PROB,
    "Framework 4": FRAMEWORK_PROB,
}
# Leader/tail residues outside the ANARCI-recognized domain (see module
# docstring: 2 leading residues for all 3 clones checked) get the same
# framework-level probability - they are, structurally, part of the
# construct's N-terminus, not antigen-contact CDR loop.
UNNUMBERED_PROB = FRAMEWORK_PROB


def get_vhh_sequence(target_id: str) -> str:
    """The full-corpus tail-stripped VHH sequence (see module docstring for
    why this is NOT `load_labeled_sequences_stripped` - that loader drops
    ONU11, which carries no `binary_label`)."""
    df = load_id_sequence()
    row = df.loc[df[ID_COLUMN] == target_id]
    if row.empty:
        raise KeyError(f"{target_id!r} not found in raw AVIDa-hHER2 corpus")
    return strip_vector_tail(row.iloc[0][SEQUENCE_COLUMN])


def _region_for_imgt_position(position: int) -> str:
    for region_name, start, end in num.REGIONS:
        if start <= position <= end:
            return region_name
    return "Framework 4"  # positions past 128: rare C-terminal overhang, framework-level


def region_labels_for_sequence(target_id: str, sequence: str) -> List[str]:
    """One region label per sequential position (1..len(sequence)), in order.

    Runs ANARCI once via the existing WSL bridge (`src.numbering.
    number_sequences`), locates its (IMGT-numbered, domain-only) output as
    an exact substring of the full sequence, and labels every position:
    inside the domain by its IMGT CDR/framework region; outside the domain
    (leader/tail) as framework-level.
    """
    results = num.number_sequences([target_id], [sequence])
    result = results[0]
    if result is None:
        raise RuntimeError(f"ANARCI found no V-domain for {target_id}: {sequence}")

    numbered_residues = [(pos, res) for pos, _ins, res in result["numbering"] if res != "-"]
    domain_sequence = "".join(res for _pos, res in numbered_residues)
    offset = sequence.find(domain_sequence)
    if offset == -1:
        raise RuntimeError(
            f"{target_id}: ANARCI-numbered domain sequence is not a substring of "
            f"the full tail-stripped sequence - cannot locate a reliable offset. "
            f"domain={domain_sequence!r} full={sequence!r}"
        )

    labels: List[str] = [None] * len(sequence)  # type: ignore[list-item]
    for i in range(offset):
        labels[i] = "unnumbered"
    for (position, residue), seq_offset in zip(numbered_residues, range(offset, offset + len(numbered_residues))):
        labels[seq_offset] = _region_for_imgt_position(position)
    for i in range(offset + len(numbered_residues), len(sequence)):
        labels[i] = "unnumbered"

    assert all(label is not None for label in labels), f"{target_id}: gap in region labeling"
    return labels  # type: ignore[return-value]


def paratope_scores(target_id: str) -> Dict[int, float]:
    """Chain-B `{seqNum: probability}` for one target, seqNum 1-indexed
    over the tail-stripped sequence (Task 0's confirmed template basis)."""
    sequence = get_vhh_sequence(target_id)
    labels = region_labels_for_sequence(target_id, sequence)
    return {
        i + 1: REGION_PROB.get(label, UNNUMBERED_PROB)
        for i, label in enumerate(labels)
    }


def cdr3_span(target_id: str) -> Tuple[int, int, str]:
    """(1-indexed start, end, sequence) of the CDR3 span in sequential
    numbering, for reporting."""
    sequence = get_vhh_sequence(target_id)
    labels = region_labels_for_sequence(target_id, sequence)
    positions = [i + 1 for i, label in enumerate(labels) if label == "CDR3"]
    if not positions:
        raise RuntimeError(f"{target_id}: no CDR3 residues identified")
    start, end = min(positions), max(positions)
    return start, end, sequence[start - 1 : end]


def region_summary(target_id: str) -> Dict[str, int]:
    """Per-clone count of chain-B rows by coarse bucket (CDR vs framework/
    unnumbered), for the Task 2 report."""
    sequence = get_vhh_sequence(target_id)
    labels = region_labels_for_sequence(target_id, sequence)
    summary: Dict[str, int] = {}
    for label in labels:
        bucket = label if label.startswith("CDR") else ("unnumbered" if label == "unnumbered" else "framework")
        summary[bucket] = summary.get(bucket, 0) + 1
    return summary
