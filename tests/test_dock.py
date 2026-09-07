"""Tests for the pure geometry helpers in src/structure/dock.py.

No PDB files, no WSL, no docking run - just the rigid-body math, so these
run in any environment.
"""

import numpy as np
from scipy.spatial import cKDTree

from src.structure.dock import (
    CLASH_RADIUS_A,
    CONTACT_RADIUS_A,
    _place_and_score,
    random_rotation_about_axis,
    rotation_aligning,
)


def test_rotation_aligning_maps_a_onto_b():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    R = rotation_aligning(a, b)
    result = R @ a
    assert np.allclose(result, b, atol=1e-8)


def test_rotation_aligning_identity_for_parallel_vectors():
    a = np.array([1.0, 2.0, 3.0])
    R = rotation_aligning(a, a)
    assert np.allclose(R, np.eye(3), atol=1e-8)


def test_rotation_aligning_handles_antiparallel_vectors():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([-1.0, 0.0, 0.0])
    R = rotation_aligning(a, b)
    result = R @ a
    assert np.allclose(result, b, atol=1e-6)


def test_rotation_aligning_output_is_a_valid_rotation():
    a = np.array([0.3, 0.7, -0.2])
    b = np.array([-0.1, 0.4, 0.9])
    R = rotation_aligning(a, b)
    # Orthonormal with determinant +1 (a proper rotation, not a reflection).
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)


def test_random_rotation_about_axis_preserves_axis():
    rng = np.random.default_rng(0)
    axis = np.array([0.0, 0.0, 1.0])
    R = random_rotation_about_axis(axis, rng)
    # A rotation about `axis` must leave `axis` itself unchanged.
    assert np.allclose(R @ axis, axis, atol=1e-8)


def test_random_rotation_about_axis_is_orthonormal():
    rng = np.random.default_rng(1)
    axis = np.array([1.0, 1.0, 1.0])
    R = random_rotation_about_axis(axis, rng)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)


def test_place_and_score_finds_clash_free_placement():
    # A receptor as a small cluster of points near the origin.
    receptor_coords = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    tree = cKDTree(receptor_coords)
    ligand_centered = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    anchor = np.array([0.0, 0.0, 0.0])
    outward = np.array([0.0, 0.0, 1.0])

    result = _place_and_score(ligand_centered, anchor, outward, tree)
    assert result is not None
    placed, n_contacts = result
    dists, _ = tree.query(placed, k=1)
    assert dists.min() >= CLASH_RADIUS_A - 1e-6
    assert n_contacts >= 0


def test_place_and_score_closer_receptor_yields_more_contacts_at_small_offset():
    # Two receptor points very close together should be easy to contact
    # simultaneously once clash-free, giving a nonzero contact count.
    receptor_coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    tree = cKDTree(receptor_coords)
    ligand_centered = np.zeros((3, 3))  # a tiny ligand at its own centroid
    anchor = np.array([0.0, 0.0, 0.0])
    outward = np.array([0.0, 1.0, 0.0])

    result = _place_and_score(ligand_centered, anchor, outward, tree)
    assert result is not None
    _placed, n_contacts = result
    assert n_contacts >= 1
