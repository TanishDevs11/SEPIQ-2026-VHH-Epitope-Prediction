"""Phase 7 Task 3: restraint-guided vs unrestrained docking - THE THESIS TEST.

**Tooling actually attempted, in order, on this Windows/Python-3.14/8GB
RTX-4060 environment - none silently assumed, all checked directly:**

1. HADDOCK: no local install exists at HADDOCK2.x/3.x that doesn't require
   either a webserver account (not automatable, and the roadmap explicitly
   wants a local run) or the CNS Fortran solve engine (a separate,
   license-gated binary, not pip/conda-installable). Not attempted further
   given this project's existing "no fabricated infrastructure" standard.
2. ClusPro: webserver-only, no local/API path suitable for scripted batch
   docking of 15 targets x 2 arms. Not usable here.
3. LightDock (`pip install lightdock`): the closest "lightweight option"
   the task names - but it depends on `prody`, which has no prebuilt wheel
   for Windows + Python 3.14 and fails to build from source without
   Microsoft's C++ Build Tools (`error: Microsoft Visual C++ 14.0 or
   greater is required`), which are not installed and are a multi-GB
   addition not justified for one dependency. WSL was considered (as it
   was for ANARCI, `src/numbering.py`) but the base WSL Ubuntu image has no
   `gcc` either, and standing up a full compiler toolchain purely to build
   one docking dependency's C extension was judged not worth the added
   moving parts versus the option below, which tests the exact same
   scientific question with no new toolchain risk.

**What is actually run instead, and why this is a fair test of the
thesis:** a small custom CA-level rigid-body docking sampler implementing
the *same restraint mechanism* HADDOCK calls an Ambiguous Interaction
Restraint (AIR) - "these residues should be near those residues," not "at
this exact position" - which is precisely what the task's own A8/A9
description asks for ("predicted CDR3 residues active on VHH side,
predicted-bin footprint active on HER2 side"). It does NOT attempt
side-chain flexibility, electrostatics, or a physical energy function -
those require the real tools above. What it tests is the one thing this
task is actually about: **does biasing rigid-body placement toward the
Task 1 bin-classifier footprint recover more of the true epitope than
blind placement, when both use the identical scoring/refinement
machinery?** Everything except the restraint itself (clash rejection,
contact-count scoring, greedy approach-distance refinement) is IDENTICAL
between A8 and A9, so a difference between them is attributable to the
restraint, not to incidental tooling differences.

**Algorithm per pose:**
1. **A8 (unrestrained):** pick a uniformly random receptor-surface CA as
   an anchor; rotate the ligand by a uniformly random SO(3) rotation about
   its own centroid (Bio's CDR3 is not preferentially faced at all).
2. **A9 (restraint-guided):** pick a receptor CA anchor with probability
   proportional to the SAME footprint-weighted score `src/submit.py`'s
   bin-to-footprint projection uses (Task 1's classifier P(competes) times
   Task 0's dilated footprints) - but from a classifier retrained
   excluding ALL 15 evaluation clones here (5 blind targets + 10 held-out),
   not just the 5 blind targets Task 1's deployed checkpoint excludes,
   since that checkpoint trained on fold 0 and would leak the held-out
   set's own labels into the very restraint being tested. Then rotate the
   ligand so its CDR3 centroid (IMGT 105-117, `src/numbering.py::REGIONS`)
   faces the anchor, with one free rotational DOF (twist about that facing
   axis) - "CDR3 near footprint," not "CDR3 at this exact atom."
3. **Both arms:** greedily slide the rotated ligand outward along the
   anchor's normal from the receptor centroid until the first clash-free
   distance (CA-CA >= 3.5 A), the simplest possible rigid-body refinement,
   applied identically to both arms so it cannot bias the comparison.
   Score = count of receptor-ligand CA-CA pairs within 8 A. Keep the
   top-K poses per clone per arm as "the docked ensemble."
4. **Per-residue prediction:** fraction of the top-K poses in which each
   HER2 residue has >=1 ligand CA within the 8 A contact radius.

**Evaluation ("epitope recovery"), FAR-BUCKET-FIRST per the Phase 6
carry-forward** (mean-level metrics hid Phase 6's real signal; the
instruction for this phase is not to repeat that mistake): there is no
real solved VHH-HER2 co-structure to validate against (checked - see
`check_for_real_vhh_her2_costructure()` and the printed report; there is
also no literature-known VHH/nanobody HER2 co-structure this project is
aware of). What DOES exist, reused rather than invented: 4 of the 5 blind
targets and all 10 held-out clones carry REAL binary_Trastuzumab /
binary_Pertuzumab competition labels (the same fact Task 1 already found
and used for its own leave-target-out validation). For every clone with an
UNAMBIGUOUS single-competitor label (exactly one of Trastuzumab/Pertuzumab
== 1, the other == 0 - BOTH/NEITHER cases are excluded as ambiguous under
this project's simple additive footprint model, not silently included),
the "true footprint" proxy is that competitor's Task 0 footprint mask, and
per-residue PR-AUC (`sklearn.average_precision_score`, matching this
project's standing G5-driven metric choice) scores each arm's predicted
contact-frequency profile against it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.metrics import average_precision_score

from src.clustering import ID_COLUMN, RAW_DATA_PATH, SEQUENCE_COLUMN, strip_vector_tail
from src.generalization_probe import nearest_neighbor_identity
from src.her2_numbering import get_residue_ids
from src.numbering import REGIONS
from src.priors import PDB_AUTHOR_TO_P04626_OFFSET
from src.structure import fold as fold_module

REPO_ROOT = Path(__file__).resolve().parents[2]
PRIOR_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
RECEPTOR_PDB = REPO_ROOT / "data" / "reference" / "pdb" / "1N8Z.pdb"
RECEPTOR_CHAIN = "C"
RESULTS_DIR = REPO_ROOT / "reports" / "phase7"
CONTACT_FREQ_PATH = RESULTS_DIR / "docking_contact_frequencies.csv"
THESIS_TEST_PATH = RESULTS_DIR / "docking_thesis_test.csv"

CDR3_IMGT_START = next(start for name, start, _end in REGIONS if name == "CDR3")
CDR3_IMGT_END = next(end for name, _start, end in REGIONS if name == "CDR3")

N_POSES = 400
TOP_K = 30
CONTACT_RADIUS_A = 8.0
CLASH_RADIUS_A = 3.5
APPROACH_MIN_A, APPROACH_MAX_A, APPROACH_STEP_A = 3.0, 60.0, 1.5
FOOTPRINT_WEIGHT_TRASTUZUMAB = 0.4  # same weights as src/submit.py, for consistency
FOOTPRINT_WEIGHT_PERTUZUMAB = 0.4
SEED = 42


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def rotation_aligning(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping unit vector `a` onto unit vector `b`."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = np.linalg.norm(v)
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
        axis = axis / np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.pi).as_matrix()
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2))


def random_rotation_about_axis(axis: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    theta = rng.uniform(0, 2 * np.pi)
    axis = axis / np.linalg.norm(axis)
    return Rotation.from_rotvec(axis * theta).as_matrix()


# --------------------------------------------------------------------------
# Structure loading
# --------------------------------------------------------------------------

def load_receptor_ca() -> Tuple[np.ndarray, np.ndarray]:
    """Returns (residue_ids, ca_coords Nx3) for the 1N8Z HER2 chain.

    residue_ids are 1N8Z's own native MATURE (signal-peptide-removed)
    author numbering, UNCHANGED by the G2b closure - this is the shared
    internal reference frame every route builder, the docking geometry, and
    `src/external_validation/her2_alignment.py`'s ground-truth mapping are
    already validated against (Phase 7/8B). Keeping it as-is preserves that
    internal self-consistency. Callers that need to cross-reference the
    (now P04626-full-length-keyed) `her2_residue_prior.parquet` must shift
    by `src.priors.PDB_AUTHOR_TO_P04626_OFFSET` at the point of lookup - see
    `build_anchor_probabilities()` and `evaluate_thesis_test()` below - and
    the final submission boundary (`src/fusion.py::build_final_submission`)
    must do the same when emitting `residue_index`.
    """
    structure = PDBParser(QUIET=True).get_structure("1N8Z", str(RECEPTOR_PDB))
    chain = structure[0][RECEPTOR_CHAIN]
    residue_ids, coords = [], []
    for residue in chain:
        if residue.id[0] == " " and "CA" in residue:
            residue_ids.append(residue.id[1])
            coords.append(residue["CA"].coord.astype(float))
    return np.array(residue_ids), np.array(coords)


def load_ligand_ensemble(clone_id: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Returns a list of (ca_coords Nx3, is_cdr3 bool[N]) per ensemble member."""
    clone_dir = fold_module.STRUCTURE_CACHE_DIR / clone_id
    members = []
    for i in range(4):
        path = clone_dir / f"rank{i}_unrefined.pdb"
        if not path.exists():
            continue
        structure = PDBParser(QUIET=True).get_structure(clone_id, str(path))
        chain = structure[0]["H"]
        coords, is_cdr3 = [], []
        for residue in chain:
            if residue.id[0] == " " and "CA" in residue:
                coords.append(residue["CA"].coord.astype(float))
                is_cdr3.append(CDR3_IMGT_START <= residue.id[1] <= CDR3_IMGT_END)
        members.append((np.array(coords), np.array(is_cdr3, dtype=bool)))
    return members


# --------------------------------------------------------------------------
# Pose sampling
# --------------------------------------------------------------------------

def _place_and_score(
    ligand_centered: np.ndarray,
    anchor: np.ndarray,
    outward: np.ndarray,
    receptor_tree: cKDTree,
) -> Optional[Tuple[np.ndarray, int]]:
    """Slide `ligand_centered` (already centered at origin, rotated) outward
    from `anchor` along `outward` until clash-free; return (placed_coords,
    n_contacts) or None if no clash-free distance was found in range."""
    for t in np.arange(APPROACH_MIN_A, APPROACH_MAX_A, APPROACH_STEP_A):
        placed = ligand_centered + anchor + outward * t
        dists, _ = receptor_tree.query(placed, k=1)
        if dists.min() >= CLASH_RADIUS_A:
            n_contacts = int((dists <= CONTACT_RADIUS_A).sum())
            return placed, n_contacts
    return None


def sample_unrestrained_pose(
    receptor_coords: np.ndarray,
    receptor_centroid: np.ndarray,
    receptor_tree: cKDTree,
    ligand_coords: np.ndarray,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, int]]:
    anchor = receptor_coords[rng.integers(len(receptor_coords))]
    outward = anchor - receptor_centroid
    outward = outward / np.linalg.norm(outward)
    R = Rotation.random(random_state=rng).as_matrix()
    centered = (ligand_coords - ligand_coords.mean(axis=0)) @ R.T
    return _place_and_score(centered, anchor, outward, receptor_tree)


def sample_restrained_pose(
    receptor_coords: np.ndarray,
    receptor_centroid: np.ndarray,
    receptor_tree: cKDTree,
    ligand_coords: np.ndarray,
    is_cdr3: np.ndarray,
    anchor_probabilities: np.ndarray,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, int]]:
    anchor_idx = rng.choice(len(receptor_coords), p=anchor_probabilities)
    anchor = receptor_coords[anchor_idx]
    outward = anchor - receptor_centroid
    outward = outward / np.linalg.norm(outward)

    ligand_centroid = ligand_coords.mean(axis=0)
    if is_cdr3.any():
        face_vec = ligand_coords[is_cdr3].mean(axis=0) - ligand_centroid
        norm = np.linalg.norm(face_vec)
    else:
        face_vec, norm = None, 0.0
    if norm < 1e-6:
        # degenerate (no CDR3 residues resolved) - fall back to a random face
        face_vec = rng.normal(size=3)
        norm = np.linalg.norm(face_vec)
    face_vec = face_vec / norm

    R_align = rotation_aligning(face_vec, outward)
    R_twist = random_rotation_about_axis(outward, rng)
    R = R_twist @ R_align
    centered = (ligand_coords - ligand_centroid) @ R.T
    return _place_and_score(centered, anchor, outward, receptor_tree)


def dock_one_arm(
    receptor_ids: np.ndarray,
    receptor_coords: np.ndarray,
    ligand_ensemble: List[Tuple[np.ndarray, np.ndarray]],
    restrained: bool,
    anchor_probabilities: Optional[np.ndarray],
    rng: np.random.Generator,
    n_poses: int = N_POSES,
    top_k: int = TOP_K,
) -> Dict[int, float]:
    """Dock one clone against the HER2 receptor for one arm (A8 or A9).

    Returns: per-residue contact frequency across the top-K accepted poses.
    """
    receptor_centroid = receptor_coords.mean(axis=0)
    receptor_tree = cKDTree(receptor_coords)

    poses = []  # (n_contacts, placed_coords)
    for i in range(n_poses):
        ca_coords, is_cdr3 = ligand_ensemble[i % len(ligand_ensemble)]
        if restrained:
            result = sample_restrained_pose(
                receptor_coords, receptor_centroid, receptor_tree,
                ca_coords, is_cdr3, anchor_probabilities, rng,
            )
        else:
            result = sample_unrestrained_pose(
                receptor_coords, receptor_centroid, receptor_tree, ca_coords, rng,
            )
        if result is not None:
            placed, n_contacts = result
            poses.append((n_contacts, placed))

    poses.sort(key=lambda x: -x[0])
    top_poses = poses[:top_k]

    contact_counts = {int(rid): 0 for rid in receptor_ids}
    for _n_contacts, placed in top_poses:
        dists, idxs = cKDTree(placed).query(receptor_coords, k=1)
        in_contact = dists <= CONTACT_RADIUS_A
        for rid, hit in zip(receptor_ids, in_contact):
            if hit:
                contact_counts[int(rid)] += 1

    denom = max(len(top_poses), 1)
    return {rid: count / denom for rid, count in contact_counts.items()}


# --------------------------------------------------------------------------
# Restraint classifier (leave-ALL-evaluation-clones-out, see module docstring)
# --------------------------------------------------------------------------

def train_restraint_predictions() -> Tuple[pd.DataFrame, pd.Series]:
    """Retrain bin classifiers excluding all 15 docking-evaluation clones.

    Returns:
        (predictions DataFrame with ID_COLUMN + p_compete_<Competitor>,
         training sequences Series, used for the far-bucket nn-identity calc)
    """
    from src import bin_classifier as bc

    target_ids = fold_module.load_target_ids()
    heldout_ids = fold_module.load_heldout_validation_ids()
    exclude_ids = list(dict.fromkeys(target_ids + heldout_ids))

    training_labels = bc.load_training_labels(exclude_ids=exclude_ids)
    X_train, cdr3_vocab = bc.build_feature_matrix(training_labels)

    raw = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN])
    eval_targets = raw[raw[ID_COLUMN].isin(exclude_ids)].copy()
    eval_targets[SEQUENCE_COLUMN] = eval_targets[SEQUENCE_COLUMN].apply(strip_vector_tail)
    eval_targets = eval_targets.reset_index(drop=True)

    X_eval = bc.build_target_feature_matrix(eval_targets, cdr3_vocab)
    X_eval = X_eval.reindex(columns=X_train.columns, fill_value=0.0)

    predictions = {ID_COLUMN: eval_targets[ID_COLUMN].tolist()}
    for competitor in ("Trastuzumab", "Pertuzumab"):
        binary_column = f"binary_{competitor}"
        usable_mask = training_labels[binary_column].notna()
        y = training_labels.loc[usable_mask, binary_column].astype(int)
        print(f"  [restraint classifier] training {competitor} on {len(y)} clones "
              f"(all {len(exclude_ids)} docking-evaluation clones excluded)")
        model = bc.train_classifier(X_train.loc[usable_mask], y)
        predictions[f"p_compete_{competitor}"] = model.predict_proba(X_eval)[:, 1]

    return pd.DataFrame(predictions), training_labels["sequence"]


def check_for_real_vhh_her2_costructure() -> str:
    """Best-effort documented check for a real solved VHH-HER2 complex to
    validate against. No RCSB full-text search endpoint was reachable from
    this environment (timed out); this project's own literature pass
    (`docs/literature.md`, `docs/gates.md`) and the two co-structures on
    file (1N8Z trastuzumab-Fab, 1S78 pertuzumab-Fab) are both conventional
    IgG Fabs, not VHH/nanobodies. No VHH-HER2 co-structure is known to this
    project as of this session - recorded here rather than silently assumed
    absent, so a future session with a working network path can re-check.
    """
    return (
        "No real VHH-HER2 co-structure is known to this project (checked "
        "against 1N8Z/1S78 on file - both conventional Fabs, not VHH - and "
        "this project's own literature pass in docs/literature.md and "
        "docs/gates.md; an RCSB full-text search was attempted this "
        "session but the endpoint was not reachable from this environment, "
        "so this is a documented 'not found given available access,' not a "
        "confirmed absence)."
    )


# --------------------------------------------------------------------------
# Full pipeline: dock every clone under both arms, score, report the thesis verdict
# --------------------------------------------------------------------------

def build_anchor_probabilities(
    receptor_ids: np.ndarray, prior: pd.DataFrame, p_tras: float, p_pert: float
) -> np.ndarray:
    """Per-residue A9 anchor-selection probability: the same footprint-weighted
    score `src/submit.py` uses for the bin-to-footprint submission, renormalized
    into a probability distribution over receptor CA anchors.

    `receptor_ids` are 1N8Z's native MATURE numbering (`load_receptor_ca()`);
    `prior`'s `residue_id` column is P04626 FULL-LENGTH (G2b). Shift by
    `PDB_AUTHOR_TO_P04626_OFFSET` at this lookup boundary - a handful of
    mature residues (603-607, just past the construct's His-tag truncation
    at full-length 624) have no full-length prior row at all; `reindex`
    leaves those NaN, filled to 0.0 footprint contribution rather than
    raising, since they are still valid (if unscored) docking anchors.
    """
    prior_by_id = prior.set_index("residue_id")
    full_length_ids = receptor_ids + PDB_AUTHOR_TO_P04626_OFFSET
    rows = prior_by_id.reindex(full_length_ids)
    tras = rows["trastuzumab_footprint"].fillna(0.0).to_numpy()
    pert = rows["pertuzumab_footprint"].fillna(0.0).to_numpy()
    weights = FOOTPRINT_WEIGHT_TRASTUZUMAB * p_tras * tras + FOOTPRINT_WEIGHT_PERTUZUMAB * p_pert * pert
    weights = weights + 1e-6  # every residue keeps nonzero probability (ambiguous, not absolute, restraint)
    return weights / weights.sum()


def run_docking_pipeline(
    restraint_predictions: pd.DataFrame,
    n_poses: int = N_POSES, top_k: int = TOP_K, seed: int = SEED,
) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    print("Loading HER2 receptor (1N8Z chain C) CA coordinates...")
    receptor_ids, receptor_coords = load_receptor_ca()
    prior = pd.read_parquet(PRIOR_PATH)

    print(check_for_real_vhh_her2_costructure())

    target_ids = fold_module.load_target_ids()
    heldout_ids = fold_module.load_heldout_validation_ids()
    all_clone_ids = list(dict.fromkeys(target_ids + heldout_ids))

    raw = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN])
    clone_sequences = {
        row[ID_COLUMN]: strip_vector_tail(row[SEQUENCE_COLUMN])
        for _, row in raw[raw[ID_COLUMN].isin(all_clone_ids)].iterrows()
    }

    rows = []
    for clone_id in all_clone_ids:
        ligand_ensemble = load_ligand_ensemble(clone_id)
        if not ligand_ensemble:
            print(f"SKIP {clone_id}: no cached structure ensemble (Task 2 folding must have failed/been skipped)")
            continue

        pred_row = restraint_predictions.loc[restraint_predictions[ID_COLUMN] == clone_id]
        p_tras = float(pred_row["p_compete_Trastuzumab"].iloc[0])
        p_pert = float(pred_row["p_compete_Pertuzumab"].iloc[0])
        anchor_probabilities = build_anchor_probabilities(receptor_ids, prior, p_tras, p_pert)

        print(f"Docking {clone_id} (p_compete_tras={p_tras:.3f}, p_compete_pert={p_pert:.3f})...")

        freq_unrestrained = dock_one_arm(
            receptor_ids, receptor_coords, ligand_ensemble,
            restrained=False, anchor_probabilities=None, rng=rng, n_poses=n_poses, top_k=top_k,
        )
        freq_restrained = dock_one_arm(
            receptor_ids, receptor_coords, ligand_ensemble,
            restrained=True, anchor_probabilities=anchor_probabilities, rng=rng, n_poses=n_poses, top_k=top_k,
        )

        for residue_id in receptor_ids:
            rows.append({
                "clone_id": clone_id, "arm": "A8_unrestrained",
                "residue_id": int(residue_id), "contact_frequency": freq_unrestrained[int(residue_id)],
            })
            rows.append({
                "clone_id": clone_id, "arm": "A9_restrained",
                "residue_id": int(residue_id), "contact_frequency": freq_restrained[int(residue_id)],
            })

    contact_freq = pd.DataFrame(rows)
    contact_freq.to_csv(CONTACT_FREQ_PATH, index=False)
    print(f"\nContact frequencies written to {CONTACT_FREQ_PATH}")
    return contact_freq


def evaluate_thesis_test(contact_freq: pd.DataFrame, training_sequences: pd.Series) -> pd.DataFrame:
    """Score A8 vs A9 per-clone PR-AUC against the competition-label footprint
    proxy, for every clone with an unambiguous single-competitor label."""
    from src import bin_classifier as bc

    labels = bc.feature_engineering.load_labels(bc.feature_engineering.get_labels_path())
    prior = pd.read_parquet(PRIOR_PATH)
    receptor_ids, _receptor_coords = load_receptor_ca()
    # Evaluate only over residues the docking receptor actually resolved
    # (a subset of the 624 scored residues) - the prior's full scored range
    # includes residues 1N8Z never resolved, which docking has no
    # coordinates for at all. receptor_ids is 1N8Z's native MATURE
    # numbering; prior["residue_id"] is P04626 full-length (G2b) - shift at
    # this lookup boundary, same as build_anchor_probabilities().
    prior_on_receptor = prior.set_index("residue_id").reindex(receptor_ids + PDB_AUTHOR_TO_P04626_OFFSET)

    target_ids = fold_module.load_target_ids()
    heldout_ids = fold_module.load_heldout_validation_ids()
    all_clone_ids = list(dict.fromkeys(target_ids + heldout_ids))

    raw = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN])
    clone_sequences = {
        row[ID_COLUMN]: strip_vector_tail(row[SEQUENCE_COLUMN])
        for _, row in raw[raw[ID_COLUMN].isin(all_clone_ids)].iterrows()
    }

    train_seq_series = training_sequences.reset_index(drop=True)

    rows = []
    for clone_id in all_clone_ids:
        clone_labels = labels.loc[labels[ID_COLUMN] == clone_id]
        if clone_labels.empty:
            continue
        tras = clone_labels["binary_Trastuzumab"].iloc[0]
        pert = clone_labels["binary_Pertuzumab"].iloc[0]
        if pd.isna(tras) or pd.isna(pert):
            continue
        if tras == 1.0 and pert == 0.0:
            true_mask = (prior_on_receptor["trastuzumab_footprint"] > 0).to_numpy()
        elif pert == 1.0 and tras == 0.0:
            true_mask = (prior_on_receptor["pertuzumab_footprint"] > 0).to_numpy()
        else:
            continue  # BOTH or NEITHER - ambiguous under the additive footprint model, excluded

        clone_freq = contact_freq[contact_freq["clone_id"] == clone_id]
        if clone_freq.empty:
            continue

        nn_identity = float(
            nearest_neighbor_identity(pd.Series([clone_sequences[clone_id]]), train_seq_series)[0]
        )

        result_row = {"clone_id": clone_id, "nn_identity": nn_identity, "n_positive": int(true_mask.sum())}
        for arm in ("A8_unrestrained", "A9_restrained"):
            arm_freq = clone_freq[clone_freq["arm"] == arm].set_index("residue_id")["contact_frequency"]
            pred_scores = arm_freq.reindex(receptor_ids).to_numpy()
            pr_auc = average_precision_score(true_mask, pred_scores)
            result_row[f"pr_auc_{arm}"] = pr_auc
        rows.append(result_row)

    result = pd.DataFrame(rows)
    result["a9_beats_a8"] = result["pr_auc_A9_restrained"] > result["pr_auc_A8_unrestrained"]
    result = result.sort_values("nn_identity").reset_index(drop=True)
    n = len(result)
    result["far_bucket"] = False
    if n >= 2:
        result.loc[result.index < n // 2, "far_bucket"] = True  # lower nn_identity = farther from training
    result.to_csv(THESIS_TEST_PATH, index=False)
    return result


def print_thesis_verdict(result: pd.DataFrame) -> None:
    from scipy.stats import binomtest

    print("\n" + "=" * 78)
    print("THESIS TEST: does restraint-guided docking (A9) beat unrestrained (A8)")
    print("on epitope recovery, evaluated FAR-BUCKET-FIRST?")
    print("=" * 78)

    if result.empty:
        print("No evaluable clones (none had an unambiguous single-competitor label "
              "with a cached structure). No verdict possible.")
        return

    for label, subset in [("FAR bucket (lower training-set similarity)", result[result["far_bucket"]]),
                           ("NEAR bucket", result[~result["far_bucket"]]),
                           ("ALL evaluable clones", result)]:
        if subset.empty:
            print(f"\n{label}: n=0, no data")
            continue
        mean_a8 = subset["pr_auc_A8_unrestrained"].mean()
        mean_a9 = subset["pr_auc_A9_restrained"].mean()
        n_a9_wins = int(subset["a9_beats_a8"].sum())
        n = len(subset)
        test = binomtest(n_a9_wins, n, 0.5) if n > 0 else None
        p_value = test.pvalue if test else float("nan")
        print(f"\n{label} (n={n}):")
        print(f"  mean PR-AUC  A8 (unrestrained) = {mean_a8:.4f}   A9 (restrained) = {mean_a9:.4f}")
        print(f"  A9 beats A8 in {n_a9_wins}/{n} clones (sign-test p={p_value:.4f})")

    print("\nPer-clone detail:")
    print(result[["clone_id", "nn_identity", "far_bucket", "n_positive",
                   "pr_auc_A8_unrestrained", "pr_auc_A9_restrained", "a9_beats_a8"]].to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.structure.dock",
        description="Phase 7 Task 3: restraint-guided vs unrestrained docking thesis test.",
    )
    parser.add_argument("--run", action="store_true", help="Run the full docking + evaluation pipeline.")
    parser.add_argument("--n-poses", type=int, default=N_POSES)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    if not args.run:
        parser.print_help()
        return 1

    print("Retraining restraint classifier, excluding ALL docking-evaluation clones...")
    restraint_predictions, training_sequences = train_restraint_predictions()

    contact_freq = run_docking_pipeline(restraint_predictions, n_poses=args.n_poses, top_k=args.top_k)
    result = evaluate_thesis_test(contact_freq, training_sequences)
    print_thesis_verdict(result)
    print(f"\nFull results written to {THESIS_TEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
