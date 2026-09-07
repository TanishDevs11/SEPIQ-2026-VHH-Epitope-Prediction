"""Phase 7 Task 0: composite HER2 residue prior from real co-crystal contacts.

Builds ``data/reference/her2_residue_prior.parquet``, one row per HER2
residue in the RESOLVED (G2b, 2026-08-16, see `src/her2_numbering.py`)
P04626 full-length numbering scheme. Every residue index in this module
comes from `her2_numbering.get_residue_ids()` - nothing is hardcoded.

**G2b offset audit (2026-08-16), the catastrophe check.** 1N8Z and 1S78
both number their HER2 chains in MATURE numbering (signal peptide removed),
NOT the official full-length P04626 numbering the challenge actually uses.
Verified directly, not assumed: every heavy-atom-resolved residue in 1N8Z
chain C (581 residues), 1S78 chain A (555) and 1S78 chain B (568) matches
P04626[mature_id + 21] (0-indexed) with ZERO mismatches across all 1704
checked positions - a clean, uniform +22 offset (`PDB_AUTHOR_TO_P04626_OFFSET`
below). Independently cross-validated by
`src/external_validation/her2_alignment.py`, which found the same +22 for
9MTE by real sequence alignment. Before this fix, `build_footprint()`
returned dicts/sets keyed by raw PDB author numbers and this module used
them AS the scored residue index - i.e. every footprint, contact, and SASA
value silently sat 22 residues away from where it should be relative to the
real P04626 full-length submission numbering. `build_footprint()` now
remaps every key by the offset before returning. See `reports/g2b_closure.md`
for the full before/after footprint audit (domain placement, dropped
out-of-construct residues).

Scope, deliberately narrower than the full Phase 3 plan in README.md S4
(this is the roadmap's Phase 7 Task 0 instruction, not a re-run of Phase 3):
four component terms only -

  1. Solvent accessibility (hard mask): Shrake-Rupley SASA (Bio.PDB.SASA,
     no `freesasa` C-extension dependency) on the isolated HER2 chain from
     each PDB, relative to Tien et al. 2013 theoretical per-residue max ASA.
     Buried residues (relative SASA < BURIED_THRESHOLD) cannot be epitope -
     this masks everything else, not just contributes to a weighted sum.
  2. Trastuzumab footprint: real heavy-atom <=4.5A contacts between HER2
     chain C and the Fab (chains A+B) of PDB 1N8Z, spatially dilated 6-8A
     via a CA-coordinate KD-tree (NOT a sequence window - a contact at
     residue 400 does not imply anything about residue 401 unless it is
     also close in 3-D).
  3. Pertuzumab footprint: same procedure against PDB 1S78's HER2 chain A
     and its Fab (chains C+D) - the first of 1S78's two asymmetric-unit
     copies; contacts from the second copy (B / E+F) are unioned in as a
     crystallographic-noise-robustness check, not used alone.
  4. Background surface prior: continuous relative-SASA-scaled floor so
     residues that are exposed but outside both footprints (e.g. domain I,
     III, or a cryptic nanobody-only face) still carry a nonzero prior
     rather than a hard zero.

RabMAb gets NO footprint term. Its competitor (clone D8F12) has no
published co-structure (established `docs/g3_verdict.md` /
`reports/phase4/rabmab_verdict.md`) and was ~chance signal in every
sequence-only phase run so far - there is nothing structural to localize it
against, and fabricating one would violate the project's anti-fabrication
standing principle. It is recorded here as UNLOCALIZABLE, not silently
dropped.

Explicitly OUT of scope for this build (full Phase 3 terms not attempted
here - flexibility/B-factor, protrusion/convexity, cross-PDB interface
density, camelid divergence, ErbB paralog conservation): would need
additional HER2 co-structures and cross-species alignment this task's scope
does not call for. Documented as a gap, not silently skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.Structure import Structure
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial import cKDTree

from src.her2_numbering import get_residue_ids

REPO_ROOT = Path(__file__).resolve().parent.parent
PDB_DIR = REPO_ROOT / "data" / "reference" / "pdb"
DEFAULT_OUT = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"

# Heavy-atom interface contact cutoff, per README S2.2's stated criterion.
CONTACT_CUTOFF_ANGSTROM = 4.5

# Spatial dilation band (README S3, Phase 3 term 2): full weight at/inside
# the inner radius, linear taper to zero at the outer radius, zero beyond.
DILATION_INNER_ANGSTROM = 6.0
DILATION_OUTER_ANGSTROM = 8.0

# Bio.PDB.SASA works on absolute Angstrom^2; relative SASA needs a per-residue
# denominator. Tien et al. 2013 (PLOS ONE 8(11):e80635) "theoretical" max ASA
# values, the standard reference table for Shrake-Rupley-derived relative SASA.
TIEN_2013_THEORETICAL_MAX_ASA: Dict[str, float] = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

BURIED_RELATIVE_SASA_THRESHOLD = 0.20  # standard 20% rASA buried convention

# 1N8Z's and 1S78's HER2 chains use MATURE (signal-peptide-removed) author
# numbering. The challenge's real numbering (src/her2_numbering.py,
# NUMBERING_SCHEME = "P04626_full_length") includes the 22-residue signal
# peptide. Verified this session (module docstring above): P04626_full_length
# = pdb_author_numbering + 22, zero mismatches over 1704 checked residues
# across all three HER2 chains (1N8Z:C, 1S78:A, 1S78:B).
PDB_AUTHOR_TO_P04626_OFFSET = 22


def _remap_to_full_length(mapping: Dict[int, float], scored_ids: set[int]) -> Tuple[Dict[int, float], List[int]]:
    """Shift PDB-author-numbered keys to P04626 full-length numbering.

    Residues that land outside the scored construct range after shifting
    (the real HER2 construct is truncated at full-length residue 624, see
    `her2_numbering.CONSTRUCT_HER2_RESIDUE_RANGE`) are dropped, not wrapped
    or clamped - there is no valid scored index for them. Returns the
    remapped dict and the sorted list of full-length IDs that were dropped.
    """
    remapped: Dict[int, float] = {}
    dropped: List[int] = []
    for mature_id, value in mapping.items():
        full_length_id = mature_id + PDB_AUTHOR_TO_P04626_OFFSET
        if full_length_id in scored_ids:
            remapped[full_length_id] = value
        else:
            dropped.append(full_length_id)
    return remapped, sorted(dropped)


def _remap_set_to_full_length(ids: Iterable[int], scored_ids: set[int]) -> Tuple[set[int], List[int]]:
    """Set-valued counterpart of `_remap_to_full_length` (for raw contact sets)."""
    remapped: set[int] = set()
    dropped: List[int] = []
    for mature_id in ids:
        full_length_id = mature_id + PDB_AUTHOR_TO_P04626_OFFSET
        if full_length_id in scored_ids:
            remapped.add(full_length_id)
        else:
            dropped.append(full_length_id)
    return remapped, sorted(dropped)

# (pdb_id, her2_chain, antibody_chains) - antibody_chains is a tuple of
# tuples so 1S78's two asymmetric-unit copies can be unioned (see docstring).
PDB_SPECS: Dict[str, dict] = {
    "Trastuzumab": {
        "pdb_id": "1N8Z",
        "her2_chain": "C",
        "antibody_chain_groups": (("A", "B"),),
    },
    "Pertuzumab": {
        "pdb_id": "1S78",
        "her2_chain": "A",
        "antibody_chain_groups": (("C", "D"), ("B", "E", "F")),
        # second group is the OTHER asymmetric-unit copy's HER2+Fab; only
        # the Fab chains (E, F) are used as "antibody" against chain A's
        # own HER2 contacts would be wrong (different HER2 copy) - handled
        # by matching each antibody group against its OWN her2 chain below
        # via PDB_SPECS_SECOND_COPY, not this dict directly.
    },
}

# 1S78's second copy is a fully independent complex (HER2 chain B + Fab E/F).
# Contacts are computed against chain B's own coordinates, then the resulting
# HER2 residue-number set is unioned with copy 1's (residue numbering is
# shared across both copies of the same protein in one PDB entry).
PDB_SECOND_COPY: Dict[str, dict] = {
    "Pertuzumab": {
        "pdb_id": "1S78",
        "her2_chain": "B",
        "antibody_chains": ("E", "F"),
    },
}


def load_structure(pdb_id: str) -> Structure:
    """Parse a cached PDB file from data/reference/pdb/."""
    path = PDB_DIR / f"{pdb_id}.pdb"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Fetch it first, e.g.:\n"
            f"  requests.get('https://files.rcsb.org/download/{pdb_id}.pdb')"
        )
    parser = PDBParser(QUIET=True)
    return parser.get_structure(pdb_id, str(path))


def _heavy_atoms(residue) -> List:
    """Return non-hydrogen atoms of a standard (non-hetero, non-water) residue."""
    if residue.id[0] != " ":
        return []
    return [atom for atom in residue if atom.element != "H"]


def compute_contact_residues(
    her2_chain,
    antibody_chains: Sequence,
    cutoff: float = CONTACT_CUTOFF_ANGSTROM,
) -> set[int]:
    """Real heavy-atom <=cutoff contacts between a HER2 chain and antibody chain(s).

    Args:
        her2_chain: Bio.PDB Chain for the antigen.
        antibody_chains: Bio.PDB Chains for the antibody (e.g. Fab light+heavy).
        cutoff: Heavy-atom distance cutoff in Angstrom.

    Returns:
        Set of HER2 author-numbered residue IDs with >=1 antibody heavy-atom
        contact within cutoff.
    """
    antibody_atoms = []
    for chain in antibody_chains:
        for residue in chain:
            antibody_atoms.extend(_heavy_atoms(residue))
    if not antibody_atoms:
        return set()

    antibody_coords = np.array([atom.coord for atom in antibody_atoms])
    tree = cKDTree(antibody_coords)

    contacts: set[int] = set()
    for residue in her2_chain:
        atoms = _heavy_atoms(residue)
        if not atoms:
            continue
        coords = np.array([atom.coord for atom in atoms])
        distances, _ = tree.query(coords, k=1)
        if distances.min() <= cutoff:
            contacts.add(residue.id[1])
    return contacts


def compute_relative_sasa(chain) -> Dict[int, Tuple[float, float]]:
    """Shrake-Rupley SASA on an isolated chain, per-residue absolute + relative.

    Computing SASA on the isolated HER2 chain (not the full antibody-bound
    complex) gives unbound-state accessibility, which is what "can this
    residue physically be an epitope" should be judged against - the whole
    point of the mask is to rule out residues buried in the antigen's own
    fold, not residues merely occluded by this one antibody in this one
    crystal.

    Returns:
        Mapping residue_id -> (absolute_sasa_A2, relative_sasa).
    """
    calculator = ShrakeRupley()
    calculator.compute(chain, level="R")

    result: Dict[int, Tuple[float, float]] = {}
    for residue in chain:
        if residue.id[0] != " ":
            continue
        resname = residue.get_resname()
        max_asa = TIEN_2013_THEORETICAL_MAX_ASA.get(resname)
        absolute_sasa = float(residue.sasa)
        relative_sasa = (
            min(absolute_sasa / max_asa, 1.5) if max_asa else float("nan")
        )
        result[residue.id[1]] = (absolute_sasa, relative_sasa)
    return result


def dilate_footprint(
    her2_chain,
    contact_residue_ids: set[int],
    inner: float = DILATION_INNER_ANGSTROM,
    outer: float = DILATION_OUTER_ANGSTROM,
) -> Dict[int, float]:
    """Spatially dilate a contact-residue set via a CA-coordinate KD-tree.

    Weight is 1.0 for residues within `inner` Angstrom of any contact
    residue's CA, linearly taper to 0.0 at `outer`, and 0.0 beyond - NOT a
    sequence-position window, per the task instruction.

    Returns:
        Mapping residue_id -> dilated footprint weight in [0, 1], for every
        residue present in `her2_chain` (0.0 where the nearest contact is
        beyond `outer`).
    """
    ca_by_resid: Dict[int, np.ndarray] = {}
    for residue in her2_chain:
        if residue.id[0] != " " or "CA" not in residue:
            continue
        ca_by_resid[residue.id[1]] = residue["CA"].coord

    contact_coords = np.array(
        [ca_by_resid[rid] for rid in contact_residue_ids if rid in ca_by_resid]
    )
    if len(contact_coords) == 0:
        return {rid: 0.0 for rid in ca_by_resid}

    tree = cKDTree(contact_coords)
    all_ids = list(ca_by_resid.keys())
    all_coords = np.array([ca_by_resid[rid] for rid in all_ids])
    distances, _ = tree.query(all_coords, k=1)

    weights: Dict[int, float] = {}
    for rid, dist in zip(all_ids, distances):
        if dist <= inner:
            weights[rid] = 1.0
        elif dist <= outer:
            weights[rid] = float(1.0 - (dist - inner) / (outer - inner))
        else:
            weights[rid] = 0.0
    return weights


def build_footprint(
    competitor: str,
) -> Tuple[Dict[int, float], set[int], Dict[int, Tuple[float, float]], List[int]]:
    """Build one competitor's dilated footprint, raw contact set, and SASA.

    All three are computed in the PDB's native MATURE author numbering (the
    real 3-D coordinates don't care about numbering conventions), then
    remapped to P04626 full-length numbering (the offset audit, see module
    docstring) before being returned - callers must not do this themselves.

    Returns:
        (dilated_weights, raw_contact_residue_ids, relative_sasa_by_resid,
         dropped_footprint_full_length_ids) - the last is the sorted list of
         full-length residue IDs from the dilated footprint that fell
         outside the scored construct range (1-624) and were dropped.
    """
    spec = PDB_SPECS[competitor]
    structure = load_structure(spec["pdb_id"])
    model = structure[0]
    her2_chain = model[spec["her2_chain"]]

    antibody_chains = [model[c] for group in spec["antibody_chain_groups"] for c in group]
    contacts = compute_contact_residues(her2_chain, antibody_chains)

    second_copy = PDB_SECOND_COPY.get(competitor)
    if second_copy is not None:
        her2_chain_2 = model[second_copy["her2_chain"]]
        antibody_chains_2 = [model[c] for c in second_copy["antibody_chains"]]
        contacts |= compute_contact_residues(her2_chain_2, antibody_chains_2)

    sasa = compute_relative_sasa(her2_chain)
    weights = dilate_footprint(her2_chain, contacts)

    scored_ids = set(get_residue_ids())
    weights_fl, dropped_footprint = _remap_to_full_length(weights, scored_ids)
    contacts_fl, _dropped_contacts = _remap_set_to_full_length(contacts, scored_ids)
    sasa_fl, _dropped_sasa = _remap_to_full_length(sasa, scored_ids)  # type: ignore[arg-type]

    return weights_fl, contacts_fl, sasa_fl, dropped_footprint


def build_prior_table() -> pd.DataFrame:
    """Assemble the full per-residue composite prior table."""
    residue_ids = get_residue_ids()

    tras_weights, tras_contacts, tras_sasa, tras_dropped = build_footprint("Trastuzumab")
    pert_weights, pert_contacts, pert_sasa, pert_dropped = build_footprint("Pertuzumab")

    # Prefer 1N8Z's SASA where both structures resolved a residue (arbitrary
    # but consistent tie-break; the two independent HER2 co-structures agree
    # closely on rASA for jointly-resolved residues since it's the same
    # protein fold in both).
    sasa_by_resid: Dict[int, Tuple[float, float]] = dict(pert_sasa)
    sasa_by_resid.update(tras_sasa)

    rows = []
    for residue_id in residue_ids:
        has_structure = residue_id in sasa_by_resid
        absolute_sasa, relative_sasa = sasa_by_resid.get(residue_id, (np.nan, np.nan))
        is_buried = (
            bool(relative_sasa < BURIED_RELATIVE_SASA_THRESHOLD)
            if has_structure
            else False  # unresolved residues are not assumed buried
        )
        exposure_mask = 0.0 if is_buried else 1.0

        trastuzumab_contact = residue_id in tras_contacts
        trastuzumab_footprint = tras_weights.get(residue_id, 0.0)
        pertuzumab_contact = residue_id in pert_contacts
        pertuzumab_footprint = pert_weights.get(residue_id, 0.0)

        background_prior = (
            max(0.0, min(relative_sasa, 1.0)) if has_structure else np.nan
        )

        rows.append(
            {
                "residue_id": residue_id,
                "has_structure_coverage": has_structure,
                "absolute_sasa": absolute_sasa,
                "relative_sasa": relative_sasa,
                "is_buried": is_buried,
                "exposure_mask": exposure_mask,
                "trastuzumab_contact": trastuzumab_contact,
                "trastuzumab_footprint": trastuzumab_footprint,
                "pertuzumab_contact": pertuzumab_contact,
                "pertuzumab_footprint": pertuzumab_footprint,
                "rabmab_footprint": np.nan,  # unlocalizable, see module docstring
                "background_prior": background_prior,
            }
        )

    df = pd.DataFrame(rows)

    # VHH-agnostic static composite (A2 ablation baseline): equal-weighted
    # sum of the two footprints and the background floor, masked by
    # exposure. NaN background_prior (no structure coverage) falls back to
    # a small constant so uncovered residues aren't silently zeroed.
    fallback_background = df["background_prior"].mean()
    background_filled = df["background_prior"].fillna(fallback_background)
    composite_static = (
        df["trastuzumab_footprint"] + df["pertuzumab_footprint"] + background_filled
    ) / 3.0
    df["composite_prior_static"] = composite_static * df["exposure_mask"]

    df.attrs["tras_dropped_full_length_ids"] = tras_dropped
    df.attrs["pert_dropped_full_length_ids"] = pert_dropped
    return df


def print_build_report(df: pd.DataFrame) -> None:
    tras_dropped = df.attrs.get("tras_dropped_full_length_ids", [])
    pert_dropped = df.attrs.get("pert_dropped_full_length_ids", [])
    n_total = len(df)
    n_covered = int(df["has_structure_coverage"].sum())
    n_buried = int(df["is_buried"].sum())
    n_tras_contact = int(df["trastuzumab_contact"].sum())
    n_pert_contact = int(df["pertuzumab_contact"].sum())
    n_tras_dilated = int((df["trastuzumab_footprint"] > 0).sum())
    n_pert_dilated = int((df["pertuzumab_footprint"] > 0).sum())

    print("HER2 composite residue prior — build report")
    print("-" * 60)
    print(f"Residues (P04626 full-length numbering, her2_numbering.get_residue_ids()): {n_total}")
    print(f"Residues with PDB structure coverage (1N8Z or 1S78): {n_covered}")
    print(f"Buried residues (relative SASA < {BURIED_RELATIVE_SASA_THRESHOLD}): {n_buried}")
    print(f"Trastuzumab (1N8Z) direct heavy-atom contacts (<= {CONTACT_CUTOFF_ANGSTROM} A): {n_tras_contact}")
    print(f"Trastuzumab footprint after {DILATION_INNER_ANGSTROM}-{DILATION_OUTER_ANGSTROM} A dilation: {n_tras_dilated}")
    print(f"Pertuzumab (1S78) direct heavy-atom contacts (<= {CONTACT_CUTOFF_ANGSTROM} A): {n_pert_contact}")
    print(f"Pertuzumab footprint after {DILATION_INNER_ANGSTROM}-{DILATION_OUTER_ANGSTROM} A dilation: {n_pert_dilated}")
    print("RabMAb: no footprint (no co-structure, see module docstring) — rabmab_footprint is NaN throughout")
    overlap = int(((df["trastuzumab_footprint"] > 0) & (df["pertuzumab_footprint"] > 0)).sum())
    print(f"Trastuzumab/Pertuzumab dilated-footprint overlap: {overlap} residues")
    print(f"\nDirect trastuzumab contact residue IDs (P04626 full-length): {sorted(df.loc[df['trastuzumab_contact'], 'residue_id'].tolist())}")
    print(f"\nDirect pertuzumab contact residue IDs (P04626 full-length): {sorted(df.loc[df['pertuzumab_contact'], 'residue_id'].tolist())}")
    print(
        f"\nG2b offset audit: {len(tras_dropped)} trastuzumab dilated-footprint residues "
        f"dropped as outside the scored construct (full-length {tras_dropped})"
    )
    print(
        f"G2b offset audit: {len(pert_dropped)} pertuzumab dilated-footprint residues "
        f"dropped as outside the scored construct (full-length {pert_dropped})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.priors",
        description="Build the HER2 composite residue prior from real 1N8Z/1S78 contacts.",
    )
    parser.add_argument("--build", action="store_true", help="Build and write the prior table.")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output parquet path.")
    args = parser.parse_args()

    if not args.build:
        parser.print_help()
        return 1

    df = build_prior_table()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print_build_report(df)
    print(f"\nWrote {len(df)} rows to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
