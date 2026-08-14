"""Fetch and parse real SAbDab-nano co-complex structures for external validation.

Reuses `src.priors.compute_contact_residues` (already antigen-agnostic - it
takes arbitrary Bio.PDB chain objects) for true-epitope extraction and
`src.priors.compute_relative_sasa` for the generic (antigen-agnostic)
solvent-accessibility restraint used in place of the HER2-specific
trastuzumab/pertuzumab footprint (there is no competition-assay analog for
an arbitrary external antigen - see the module docstring in
`src/external_validation/harness.py` for why SASA is the substitute).

Structures are downloaded once into a gitignored cache
(`data/external/structures/`) and never committed - only derived, small
per-structure results (epitope residue sets, scorability verdicts) go into
`reports/phase7_external/`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Structure import Structure

from src.priors import CONTACT_CUTOFF_ANGSTROM, compute_contact_residues, compute_relative_sasa

REPO_ROOT = Path(__file__).resolve().parents[2]
STRUCTURE_CACHE_DIR = REPO_ROOT / "data" / "external" / "structures"

RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb4}.pdb"
RCSB_CIF_URL = "https://files.rcsb.org/download/{pdb4}.cif"
DOWNLOAD_TIMEOUT_S = 60
MIN_SCORABLE_EPITOPE_RESIDUES = 3
MIN_VHH_CA_RESIDUES = 80  # a near-complete V-domain is ~110-130 residues


def sabdab_pdb_field_to_pdb4(pdb_field: str) -> str:
    """'pdb_000010zo' -> '10ZO' (SAbDab2's extended-ID convention)."""
    import re

    m = re.match(r"pdb_0000([0-9a-zA-Z]{4})$", pdb_field)
    if not m:
        raise ValueError(f"unexpected PDB field format: {pdb_field}")
    return m.group(1).upper()


def fetch_structure_file(pdb4: str, session: Optional[requests.Session] = None) -> Tuple[Path, str]:
    """Download (or reuse cached) coordinates for `pdb4`. Returns (path, format).

    Tries legacy PDB format first (smaller, faster to parse); falls back to
    mmCIF for entries too large for the legacy format (RCSB returns 404 for
    those). Raises on genuine failure (never fabricates a placeholder file).
    """
    STRUCTURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pdb_path = STRUCTURE_CACHE_DIR / f"{pdb4}.pdb"
    cif_path = STRUCTURE_CACHE_DIR / f"{pdb4}.cif"
    if pdb_path.exists():
        return pdb_path, "pdb"
    if cif_path.exists():
        return cif_path, "cif"

    sess = session or requests
    resp = sess.get(RCSB_PDB_URL.format(pdb4=pdb4), timeout=DOWNLOAD_TIMEOUT_S)
    if resp.status_code == 200 and resp.content:
        pdb_path.write_bytes(resp.content)
        return pdb_path, "pdb"

    resp = sess.get(RCSB_CIF_URL.format(pdb4=pdb4), timeout=DOWNLOAD_TIMEOUT_S)
    if resp.status_code == 200 and resp.content:
        cif_path.write_bytes(resp.content)
        return cif_path, "cif"

    raise RuntimeError(f"Could not download structure for {pdb4} (tried .pdb and .cif)")


def load_structure(pdb4: str, path: Path, fmt: str) -> Structure:
    if fmt == "pdb":
        return PDBParser(QUIET=True).get_structure(pdb4, str(path))
    if fmt == "cif":
        return MMCIFParser(QUIET=True).get_structure(pdb4, str(path))
    raise ValueError(f"unknown format {fmt!r}")


def _ca_resolved_residues(chain) -> List:
    """Standard (non-hetero) residues with a resolved CA atom, in chain order.

    The single shared walk both `_heavy_atom_ca_residues` and
    `_chain_sequence` build from - deliberately factored out so the
    resulting CA-coordinate array and sequence string are ALWAYS the same
    length, in the same order, residue-for-residue. This matters beyond
    tidiness: the DockQ-style scoring in `harness.py` relies on positional
    correspondence between an NBB2 model folded from this exact sequence
    string and this real chain's CA coordinates (see that module's
    docstring) - if a standard residue lacked a resolved CA and the
    sequence walk didn't also skip it, the two arrays would silently
    desynchronize by one position with no error raised.
    """
    return [r for r in chain if r.id[0] == " " and "CA" in r]


def _heavy_atom_ca_residues(chain) -> Tuple[List[int], np.ndarray]:
    """CA coordinates of standard (non-hetero) residues in a chain, in order."""
    residues = _ca_resolved_residues(chain)
    residue_ids = [r.id[1] for r in residues]
    coords = [r["CA"].coord.astype(float) for r in residues]
    return residue_ids, np.array(coords) if coords else np.empty((0, 3))


def _chain_sequence(chain) -> str:
    from Bio.PDB.Polypeptide import index_to_one, three_to_index

    letters = []
    for residue in _ca_resolved_residues(chain):
        try:
            letters.append(index_to_one(three_to_index(residue.get_resname())))
        except KeyError:
            letters.append("X")
    return "".join(letters)


class ExternalComplex:
    """One real nanobody-antigen co-complex, parsed and ready to score."""

    def __init__(
        self,
        pdb4: str,
        structure: Structure,
        antigen_chain_id: str,
        vhh_chain_id: str,
    ):
        self.pdb4 = pdb4
        self.structure = structure
        model = structure[0]
        self.antigen_chain = model[antigen_chain_id]
        self.vhh_chain = model[vhh_chain_id]

        self.antigen_residue_ids, self.antigen_ca_coords = _heavy_atom_ca_residues(self.antigen_chain)
        self.vhh_residue_ids, self.vhh_ca_coords = _heavy_atom_ca_residues(self.vhh_chain)
        self.vhh_sequence = _chain_sequence(self.vhh_chain)

    def true_epitope(self, cutoff: float = CONTACT_CUTOFF_ANGSTROM) -> set[int]:
        """Real heavy-atom <=cutoff contact residues on the antigen (author numbering)."""
        return compute_contact_residues(self.antigen_chain, [self.vhh_chain], cutoff=cutoff)

    def antigen_relative_sasa(self) -> Dict[int, float]:
        """Generic (antigen-agnostic) solvent-accessibility restraint source."""
        sasa = compute_relative_sasa(self.antigen_chain)
        return {rid: rel for rid, (_abs, rel) in sasa.items() if not np.isnan(rel)}

    def is_scorable(self) -> Tuple[bool, str]:
        if len(self.vhh_ca_coords) < MIN_VHH_CA_RESIDUES:
            return False, f"VHH chain too fragmentary ({len(self.vhh_ca_coords)} CA residues resolved)"
        if len(self.antigen_ca_coords) < 30:
            return False, f"antigen chain too fragmentary ({len(self.antigen_ca_coords)} CA residues resolved)"
        epitope = self.true_epitope()
        if len(epitope) < MIN_SCORABLE_EPITOPE_RESIDUES:
            return False, f"true epitope too small/undefined ({len(epitope)} contact residues at {CONTACT_CUTOFF_ANGSTROM} A)"
        return True, "OK"


def build_complex(
    pdb4: str,
    antigen_chain_id: str,
    vhh_chain_id: str,
    session: Optional[requests.Session] = None,
) -> ExternalComplex:
    path, fmt = fetch_structure_file(pdb4, session=session)
    structure = load_structure(pdb4, path, fmt)
    return ExternalComplex(pdb4, structure, antigen_chain_id, vhh_chain_id)
