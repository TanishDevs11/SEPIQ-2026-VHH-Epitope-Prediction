"""Phase 7 external validation, Task 1: epitope-recovery harness.

For each scorable cluster representative (Task 0's output): fold the REAL
VHH sequence (extracted directly from the resolved co-complex chain, not
looked up elsewhere) with NanoBodyBuilder2, then dock the folded ensemble
against the REAL antigen structure using the exact same CA-level rigid-body
sampler `src/structure/dock.py` already validated on HER2
(`sample_restrained_pose`/`sample_unrestrained_pose`, imported directly -
not reimplemented, so a difference in results is attributable to the input
data, not to a second docking implementation drifting from the first).

**Restraint substitution, documented per the task instruction.** The HER2
pipeline's A9 (restrained) arm anchors toward a footprint built from real
competition-assay data (trastuzumab/pertuzumab dilated contact zones,
`src/priors.py`). No competition-assay analog exists for an arbitrary
external antigen - there is no "does this VHH compete with a known binder"
signal to project. The substitute used here is the OTHER real per-residue
signal `src/priors.py` already computes for HER2 and treats as a first-class
prior term: relative solvent accessibility (Shrake-Rupley SASA,
`compute_relative_sasa`, reused unmodified). This is a genuine, general
antibody-epitope propensity (epitopes overwhelmingly sit on solvent-exposed
surface, not buried core) but it is antigen-structure-derived, not
antibody-repertoire-derived - a fundamentally different (and weaker) kind of
restraint than HER2's competition-assay footprint. CLAIM A below tests
whether even this weaker, generic restraint beats blind placement across a
large diverse set - it does NOT test the competition-assay bridge itself
(CLAIM C, stated as untestable here in `reports/phase7_external/README.md`).

**DockQ-style scoring.** No prior session built the DockQ harness the
project's own plan called for at Phase 0C (`README.md`'s Phase 0C row:
"not started"), and the `DockQ` PyPI package is not installed (checked: not
found). Rather than adding a new, unvetted dependency this late, this module
computes the standard published CAPRI/DockQ combination formula (Basu &
Wallner 2016, `DockQ = (fnat + 1/(1+(iRMS/1.5)^2) + 1/(1+(LRMS/8.5)^2)) / 3`)
directly from geometry this harness already has, with one simplification
that is actually an *advantage* of this specific setup: the docking
receptor IS the real antigen structure, in its real coordinate frame - so
there is no separate "superpose predicted receptor onto native receptor"
step DockQ normally needs first; the frame is already shared by
construction. Ligand correspondence between the NBB2 model and the real
crystallized VHH is by direct sequence position (NBB2 is folded from the
exact resolved-residue sequence `structures.py` extracts from the real
chain, in the same order - see that module's `_ca_resolved_residues`
docstring), not a structural alignment. Two honest deviations from the
official DockQ tool, stated rather than hidden: (1) contacts (for fnat) are
defined at the CA-CA level with this project's standing 8 A contact radius
(`dock.py::CONTACT_RADIUS_A`), not the CAPRI-standard 5 A heavy-atom
convention, matching the CA-only sampler used throughout this pipeline;
(2) iRMS is approximated as ligand-side-interface-residue RMSD only (no
separate interface backbone superposition), since the shared receptor frame
already removes the need for one. This is called "DockQ-style" throughout,
never "DockQ", to keep the distinction visible.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from sklearn.metrics import average_precision_score

from src.external_validation.structures import ExternalComplex, build_complex, sabdab_pdb_field_to_pdb4
from src.priors import CONTACT_CUTOFF_ANGSTROM
from src.structure import dock as dock_module
from src.structure import fold as fold_module

REPO_ROOT = Path(__file__).resolve().parents[2]
VHH_FOLD_CACHE_DIR = REPO_ROOT / "data" / "external" / "structures_vhh_fold"
RESULTS_DIR = REPO_ROOT / "reports" / "phase7_external"
HARNESS_RESULTS_PATH = RESULTS_DIR / "external_epitope_recovery.csv"
CLUSTER_REPS_PATH = RESULTS_DIR / "scorable_cluster_representatives.csv"

CDR3_IMGT_START = dock_module.CDR3_IMGT_START
CDR3_IMGT_END = dock_module.CDR3_IMGT_END
N_POSES = dock_module.N_POSES
TOP_K = dock_module.TOP_K
CONTACT_RADIUS_A = dock_module.CONTACT_RADIUS_A
SEED = dock_module.SEED

DOCKQ_IRMS_SCALE = 1.5
DOCKQ_LRMS_SCALE = 8.5


# --------------------------------------------------------------------------
# NBB2 folding (separate cache dir from the frozen SEPIQ-clone structures)
# --------------------------------------------------------------------------

def get_predictor():
    from ImmuneBuilder import NanoBodyBuilder2

    fold_module._patch_immunebuilder_numbering()
    return NanoBodyBuilder2()


def fold_external_vhh(predictor, external_id: str, sequence: str, force: bool = False) -> Tuple[Path, bool]:
    """Fold one external VHH sequence, cached separately from SEPIQ clones.

    Returns (clone_dir, was_cached).
    """
    clone_dir = VHH_FOLD_CACHE_DIR / external_id
    if clone_dir.exists() and not force and (clone_dir / "final_model.pdb").exists():
        return clone_dir, True
    nanobody = predictor.predict({"H": sequence})
    nanobody.save_all(dirname=str(clone_dir))
    return clone_dir, False


def load_external_ligand_ensemble(external_id: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Returns [(ca_coords Nx3, is_cdr3 bool[N]), ...] per ensemble member,
    residue order matching the input sequence 1:1 (NBB2 folds a contiguous
    model the length of the input string)."""
    clone_dir = VHH_FOLD_CACHE_DIR / external_id
    members = []
    for i in range(4):
        path = clone_dir / f"rank{i}_unrefined.pdb"
        if not path.exists():
            continue
        structure = PDBParser(QUIET=True).get_structure(external_id, str(path))
        chain = structure[0]["H"]
        coords, is_cdr3 = [], []
        for residue in chain:
            if residue.id[0] == " " and "CA" in residue:
                coords.append(residue["CA"].coord.astype(float))
                is_cdr3.append(CDR3_IMGT_START <= residue.id[1] <= CDR3_IMGT_END)
        members.append((np.array(coords), np.array(is_cdr3, dtype=bool)))
    return members


# --------------------------------------------------------------------------
# Generic (antigen-agnostic) restraint: relative-SASA anchor probabilities
# --------------------------------------------------------------------------

def sasa_anchor_probabilities(residue_ids: np.ndarray, relative_sasa: Dict[int, float]) -> np.ndarray:
    weights = np.array([max(relative_sasa.get(int(rid), 0.0), 0.0) for rid in residue_ids]) + 1e-3
    return weights / weights.sum()


# --------------------------------------------------------------------------
# Docking with best-pose retention (dock.py's own dock_one_arm discards the
# raw poses after aggregating contact frequency; DockQ-style scoring needs
# the single best-scoring pose's placed coordinates, so this local loop
# reuses dock.py's pose-sampling primitives directly rather than modifying
# the frozen dock.py module)
# --------------------------------------------------------------------------

def dock_one_arm_with_best_pose(
    receptor_ids: np.ndarray,
    receptor_coords: np.ndarray,
    ligand_ensemble: List[Tuple[np.ndarray, np.ndarray]],
    restrained: bool,
    anchor_probabilities: Optional[np.ndarray],
    rng: np.random.Generator,
    n_poses: int = N_POSES,
    top_k: int = TOP_K,
) -> Tuple[Dict[int, float], Optional[np.ndarray]]:
    from scipy.spatial import cKDTree

    receptor_centroid = receptor_coords.mean(axis=0)
    receptor_tree = cKDTree(receptor_coords)

    poses = []  # (n_contacts, placed_coords)
    for i in range(n_poses):
        ca_coords, is_cdr3 = ligand_ensemble[i % len(ligand_ensemble)]
        if restrained:
            result = dock_module.sample_restrained_pose(
                receptor_coords, receptor_centroid, receptor_tree,
                ca_coords, is_cdr3, anchor_probabilities, rng,
            )
        else:
            result = dock_module.sample_unrestrained_pose(
                receptor_coords, receptor_centroid, receptor_tree, ca_coords, rng,
            )
        if result is not None:
            placed, n_contacts = result
            poses.append((n_contacts, placed))

    if not poses:
        return {int(rid): 0.0 for rid in receptor_ids}, None

    poses.sort(key=lambda x: -x[0])
    top_poses = poses[:top_k]
    best_pose_coords = top_poses[0][1]

    contact_counts = {int(rid): 0 for rid in receptor_ids}
    for _n_contacts, placed in top_poses:
        dists, _ = cKDTree(placed).query(receptor_coords, k=1)
        in_contact = dists <= dock_module.CONTACT_RADIUS_A
        for rid, hit in zip(receptor_ids, in_contact):
            if hit:
                contact_counts[int(rid)] += 1

    denom = max(len(top_poses), 1)
    freq = {rid: count / denom for rid, count in contact_counts.items()}
    return freq, best_pose_coords


# --------------------------------------------------------------------------
# DockQ-style scoring (see module docstring for the two documented deviations)
# --------------------------------------------------------------------------

def dockq_style_score(
    best_pose_ligand_coords: Optional[np.ndarray],
    antigen_residue_ids: np.ndarray,
    antigen_coords: np.ndarray,
    true_vhh_coords: np.ndarray,
    true_vhh_residue_ids: np.ndarray,
    contact_radius: float = CONTACT_RADIUS_A,
) -> Optional[dict]:
    """DockQ-style (fnat, LRMS, iRMS-proxy, combined score) for the single
    best-scoring pose. Returns None if no pose was produced or ligand length
    doesn't match the true VHH's resolved-CA count (see module docstring on
    positional correspondence)."""
    if best_pose_ligand_coords is None:
        return None
    if len(best_pose_ligand_coords) != len(true_vhh_coords):
        return None

    from scipy.spatial import cKDTree

    # Native contact pairs (antigen_residue_id, vhh_index) at CA-CA <= contact_radius.
    antigen_tree = cKDTree(antigen_coords)
    native_neighbor_lists = antigen_tree.query_ball_point(true_vhh_coords, r=contact_radius)
    native_pairs = set()
    interface_vhh_idx = set()
    for vhh_i, neighbors in enumerate(native_neighbor_lists):
        for antigen_local_idx in neighbors:
            native_pairs.add((int(antigen_residue_ids[antigen_local_idx]), vhh_i))
            interface_vhh_idx.add(vhh_i)

    if not native_pairs:
        return None

    # Predicted contact pairs from the best pose, same definition.
    pred_neighbor_lists = antigen_tree.query_ball_point(best_pose_ligand_coords, r=contact_radius)
    predicted_pairs = set()
    for vhh_i, neighbors in enumerate(pred_neighbor_lists):
        for antigen_local_idx in neighbors:
            predicted_pairs.add((int(antigen_residue_ids[antigen_local_idx]), vhh_i))

    fnat = len(native_pairs & predicted_pairs) / len(native_pairs)

    lrms = float(np.sqrt(np.mean(np.sum((best_pose_ligand_coords - true_vhh_coords) ** 2, axis=1))))

    if interface_vhh_idx:
        idx = sorted(interface_vhh_idx)
        irms = float(np.sqrt(np.mean(np.sum((best_pose_ligand_coords[idx] - true_vhh_coords[idx]) ** 2, axis=1))))
    else:
        irms = lrms

    dockq_style = (
        fnat
        + 1.0 / (1.0 + (irms / DOCKQ_IRMS_SCALE) ** 2)
        + 1.0 / (1.0 + (lrms / DOCKQ_LRMS_SCALE) ** 2)
    ) / 3.0

    return {"fnat": fnat, "lrms_A": lrms, "irms_proxy_A": irms, "dockq_style": dockq_style}


# --------------------------------------------------------------------------
# Per-complex pipeline
# --------------------------------------------------------------------------

def score_one_complex(
    row: pd.Series,
    predictor,
    rng: np.random.Generator,
    n_poses: int = N_POSES,
    top_k: int = TOP_K,
) -> dict:
    pdb4 = row["pdb4"]
    external_id = f"EXT_{pdb4}"
    result = {
        "PDB": row["PDB"],
        "pdb4": pdb4,
        "cluster_representative_id": row.get("cluster_representative_id"),
        "cluster_size": row.get("cluster_size"),
        "antigen_name": row.get("antigen_name"),
        "resolution": row.get("resolution"),
    }
    try:
        cplx = build_complex(pdb4, row["antigen_chain"], row["vhh_chain"])
        t0 = time.time()
        _clone_dir, cached = fold_external_vhh(predictor, external_id, cplx.vhh_sequence)
        fold_seconds = time.time() - t0

        ligand_ensemble = load_external_ligand_ensemble(external_id)
        if not ligand_ensemble:
            result.update(status="FOLD_FAILED_NO_ENSEMBLE")
            return result

        receptor_ids = np.array(cplx.antigen_residue_ids)
        receptor_coords = cplx.antigen_ca_coords
        true_epitope = cplx.true_epitope()
        true_mask = np.isin(receptor_ids, list(true_epitope))
        if true_mask.sum() == 0:
            result.update(status="NO_TRUE_EPITOPE_ON_RECEPTOR")
            return result

        relative_sasa = cplx.antigen_relative_sasa()
        anchor_probabilities = sasa_anchor_probabilities(receptor_ids, relative_sasa)

        freq_unrestrained, best_pose_a8 = dock_one_arm_with_best_pose(
            receptor_ids, receptor_coords, ligand_ensemble,
            restrained=False, anchor_probabilities=None, rng=rng, n_poses=n_poses, top_k=top_k,
        )
        freq_restrained, best_pose_a9 = dock_one_arm_with_best_pose(
            receptor_ids, receptor_coords, ligand_ensemble,
            restrained=True, anchor_probabilities=anchor_probabilities, rng=rng, n_poses=n_poses, top_k=top_k,
        )

        pred_a8 = np.array([freq_unrestrained[int(rid)] for rid in receptor_ids])
        pred_a9 = np.array([freq_restrained[int(rid)] for rid in receptor_ids])
        pr_auc_a8 = average_precision_score(true_mask, pred_a8)
        pr_auc_a9 = average_precision_score(true_mask, pred_a9)

        k = int(true_mask.sum())
        top_k_a8 = set(receptor_ids[np.argsort(-pred_a8)[:k]].tolist())
        top_k_a9 = set(receptor_ids[np.argsort(-pred_a9)[:k]].tolist())
        true_set = set(receptor_ids[true_mask].tolist())
        precision_at_k_a8 = len(top_k_a8 & true_set) / k
        precision_at_k_a9 = len(top_k_a9 & true_set) / k

        dockq_a8 = dockq_style_score(
            best_pose_a8, receptor_ids, receptor_coords,
            cplx.vhh_ca_coords, np.array(cplx.vhh_residue_ids),
        )
        dockq_a9 = dockq_style_score(
            best_pose_a9, receptor_ids, receptor_coords,
            cplx.vhh_ca_coords, np.array(cplx.vhh_residue_ids),
        )

        result.update(
            status="OK",
            antigen_seq_len=len(receptor_ids),
            vhh_sequence=cplx.vhh_sequence,
            vhh_seq_len=len(cplx.vhh_sequence),
            n_true_epitope=int(true_mask.sum()),
            fold_cached=cached,
            fold_seconds=round(fold_seconds, 2),
            pr_auc_A8_unrestrained=pr_auc_a8,
            pr_auc_A9_restrained=pr_auc_a9,
            precision_at_k_A8=precision_at_k_a8,
            precision_at_k_A9=precision_at_k_a9,
            dockq_style_A8=dockq_a8["dockq_style"] if dockq_a8 else None,
            dockq_style_A9=dockq_a9["dockq_style"] if dockq_a9 else None,
            fnat_A8=dockq_a8["fnat"] if dockq_a8 else None,
            fnat_A9=dockq_a9["fnat"] if dockq_a9 else None,
            lrms_A8=dockq_a8["lrms_A"] if dockq_a8 else None,
            lrms_A9=dockq_a9["lrms_A"] if dockq_a9 else None,
        )
    except Exception as error:
        traceback.print_exc()
        result.update(status=f"{type(error).__name__}: {error}")
    return result


def run_harness(limit: Optional[int] = None, n_poses: int = N_POSES, top_k: int = TOP_K, seed: int = SEED) -> pd.DataFrame:
    reps = pd.read_csv(CLUSTER_REPS_PATH)
    if "resolution" not in reps.columns:
        candidates = pd.read_csv(REPO_ROOT / "data" / "external" / "clean_candidates_raw.csv")
        reps = reps.merge(candidates[["PDB", "resolution"]], on="PDB", how="left")
    if limit:
        reps = reps.head(limit)

    print("Loading NanoBodyBuilder2...")
    predictor = get_predictor()
    rng = np.random.default_rng(seed)

    rows = []
    t0 = time.time()
    for i, (_, row) in enumerate(reps.iterrows()):
        row_result = score_one_complex(row, predictor, rng, n_poses=n_poses, top_k=top_k)
        rows.append(row_result)
        elapsed = time.time() - t0
        print(f"[{i + 1}/{len(reps)}] {row_result['pdb4']}: {row_result['status']} ({elapsed:.0f}s elapsed)")
        if (i + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(HARNESS_RESULTS_PATH, index=False)  # checkpoint

    result_df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(HARNESS_RESULTS_PATH, index=False)
    return result_df


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.external_validation.harness")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-poses", type=int, default=N_POSES)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    result = run_harness(limit=args.limit, n_poses=args.n_poses, top_k=args.top_k)
    print(f"\n{(result['status'] == 'OK').sum()}/{len(result)} complexes scored OK.")
    print(result["status"].value_counts().to_string())
    print(f"\nResults written to {HARNESS_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
