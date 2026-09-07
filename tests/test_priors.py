"""Tests for the pure geometry helpers in src/priors.py.

Built on tiny synthetic Bio.PDB structures assembled in memory - no network
fetch and no dependency on the real 1N8Z/1S78 files being present, so these
run in any environment.
"""

import numpy as np
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue

from src.priors import compute_contact_residues, dilate_footprint


def _make_residue(resname: str, resseq: int, ca_coord) -> Residue:
    residue = Residue((" ", resseq, " "), resname, " ")
    atom = Atom("CA", np.array(ca_coord, dtype=float), 1.0, 1.0, " ", "CA", resseq * 10, element="C")
    residue.add(atom)
    return residue


def _make_chain(chain_id: str, residues) -> Chain:
    chain = Chain(chain_id)
    for residue in residues:
        chain.add(residue)
    return chain


def test_compute_contact_residues_finds_close_residue():
    her2_chain = _make_chain(
        "H",
        [
            _make_residue("ALA", 1, (0, 0, 0)),  # within 4.5A of antibody atom
            _make_residue("ALA", 2, (100, 0, 0)),  # far away
        ],
    )
    antibody_chain = _make_chain("Ab", [_make_residue("ALA", 1, (2, 0, 0))])

    contacts = compute_contact_residues(her2_chain, [antibody_chain], cutoff=4.5)
    assert contacts == {1}


def test_compute_contact_residues_empty_antibody_is_empty():
    her2_chain = _make_chain("H", [_make_residue("ALA", 1, (0, 0, 0))])
    contacts = compute_contact_residues(her2_chain, [], cutoff=4.5)
    assert contacts == set()


def test_dilate_footprint_full_weight_within_inner_radius():
    her2_chain = _make_chain(
        "H",
        [
            _make_residue("ALA", 1, (0, 0, 0)),  # the contact residue itself
            _make_residue("ALA", 2, (5, 0, 0)),  # 5A away, inside inner=6
        ],
    )
    weights = dilate_footprint(her2_chain, {1}, inner=6.0, outer=8.0)
    assert weights[1] == 1.0
    assert weights[2] == 1.0


def test_dilate_footprint_zero_beyond_outer_radius():
    her2_chain = _make_chain(
        "H",
        [
            _make_residue("ALA", 1, (0, 0, 0)),
            _make_residue("ALA", 2, (20, 0, 0)),  # far beyond outer=8
        ],
    )
    weights = dilate_footprint(her2_chain, {1}, inner=6.0, outer=8.0)
    assert weights[2] == 0.0


def test_dilate_footprint_linear_taper_in_band():
    her2_chain = _make_chain(
        "H",
        [
            _make_residue("ALA", 1, (0, 0, 0)),
            _make_residue("ALA", 2, (7, 0, 0)),  # midway in the 6-8A taper band
        ],
    )
    weights = dilate_footprint(her2_chain, {1}, inner=6.0, outer=8.0)
    assert 0.0 < weights[2] < 1.0
    assert abs(weights[2] - 0.5) < 1e-9


def test_dilate_footprint_no_contacts_is_all_zero():
    her2_chain = _make_chain("H", [_make_residue("ALA", 1, (0, 0, 0))])
    weights = dilate_footprint(her2_chain, set(), inner=6.0, outer=8.0)
    assert weights[1] == 0.0
