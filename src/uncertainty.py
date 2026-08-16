"""Phase 8B: uncertainty estimation, reframed by Phase 7's external audit.

Phase 7 established that structural supervision (1N8Z=domain IV,
1S78=domain II) covers only 2 of HER2's 4 domains. Of the 3 real HER2
VHHs with solved structure (9MTE/9MTX), 2 (27A05, 29E09) bind Domain
I/III - a region the pipeline has ZERO information about - and every
route sits at chance for them; the 1 covered case (47D05) is recovered
only by the VHH-agnostic composite prior, not by bin-to-footprint or
docking (`reports/phase7_external/README.md`).

This module's job is NOT to calibrate a confidence threshold - n=8
(5 blind + 3 real) is far too small to fit anything statistically, and
doing so would be the exact overfitting this project has avoided
throughout (see `sepiq-phase7-thesis-verdict` memory). Instead it:

1. Builds the same 4 per-residue routes (composite_prior, bin_to_footprint,
   docking_A8_unrestrained, docking_A9_restrained) for all 8 targets, reading
   FROZEN artifacts read-only (`data/reference/her2_residue_prior.parquet`,
   `models/checkpoints/`, `reports/phase7/docking_contact_frequencies.csv`,
   `reports/phase7_external/claim_b_her2_case_study_predictions.csv`) -
   nothing here retrains a classifier or re-runs docking's main pipeline.
2. Quantifies route DISAGREEMENT (Jensen-Shannon divergence + Spearman rank
   correlation between routes' per-residue distributions) as a candidate
   out-of-coverage detector, validated qualitatively against the 3 real
   cases whose true coverage status is known.
3. Extracts two cheaper corroborating signals: RandomForest per-tree
   predictive variance (a real deep-ensemble, already inside the frozen
   checkpoint - `n_estimators=300`, no retraining needed) and docking
   contact-frequency variance across the NBB2 4-member structural ensemble
   (re-running `src.structure.dock`'s own frozen pose-sampling primitives
   per single ligand member, not a new docking implementation).
4. Defines a REASONED routing rule (median split of an aggregate
   disagreement score across the full n=8 cohort - an unsupervised
   statistic that does not use the 3 known labels to set its cut point)
   and validates it qualitatively against the 3 real cases.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from src import bin_classifier as bc
from src.clustering import ID_COLUMN, RAW_DATA_PATH, SEQUENCE_COLUMN, strip_vector_tail
from src.external_validation import harness as harness_module
from src.external_validation.claim_b import HER2_CASES, score_external_target_from_checkpoints
from src.external_validation.structures import build_complex
from src.structure import dock as dock_module
from src.structure import fold as fold_module

REPO_ROOT = Path(__file__).resolve().parent.parent
PRIOR_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
DOCKING_FREQ_PATH = REPO_ROOT / "reports" / "phase7" / "docking_contact_frequencies.csv"
CLAIM_B_PREDICTIONS_PATH = REPO_ROOT / "reports" / "phase7_external" / "claim_b_her2_case_study_predictions.csv"
RESULTS_DIR = REPO_ROOT / "reports" / "phase8b"

BLIND_TARGETS = ["ONU11", "ONU13", "ONU23", "ONU24", "ONU429"]
REAL_TARGETS = [external_id for external_id, *_ in HER2_CASES]  # 27A05, 47D05, 29E09
ALL_TARGETS = BLIND_TARGETS + REAL_TARGETS
KNOWN_OUT_OF_COVERAGE = {"27A05", "29E09"}  # Domain I/III, no structural supervision
KNOWN_COVERED = {"47D05"}  # Domain II, weakly covered by the pertuzumab footprint

ROUTE_NAMES = ["composite_prior", "bin_to_footprint", "docking_A8_unrestrained", "docking_A9_restrained"]
TOP_K_OVERLAP = 19  # round(mean true-epitope size across the 3 real cases: 23,14,19 -> 18.7)

# Reuse src.submit's exact weights/clip constants so bin_to_footprint here
# is bit-for-bit the same formula as the deployed submission and claim_b.py.
from src import submit as submit_module  # noqa: E402

FOOTPRINT_WEIGHT_TRASTUZUMAB = submit_module.FOOTPRINT_WEIGHT_TRASTUZUMAB
FOOTPRINT_WEIGHT_PERTUZUMAB = submit_module.FOOTPRINT_WEIGHT_PERTUZUMAB
FOOTPRINT_WEIGHT_BACKGROUND = submit_module.FOOTPRINT_WEIGHT_BACKGROUND
EXPOSED_PROB_FLOOR = submit_module.EXPOSED_PROB_FLOOR
EXPOSED_PROB_CEILING = submit_module.EXPOSED_PROB_CEILING


# --------------------------------------------------------------------------
# Shared receptor/prior loading
# --------------------------------------------------------------------------

def load_receptor_and_prior() -> Tuple[np.ndarray, pd.DataFrame]:
    """(receptor_ids [581], prior indexed by residue_id) - the same 581
    1N8Z-resolved residues every route in this module is aligned to,
    matching `claim_b.py`'s own alignment choice.

    NOTE (G2b): receptor_ids is 1N8Z's native MATURE numbering; prior's
    `residue_id` column is P04626 full-length. Every lookup that crosses
    between them (`build_blind_routes` below) shifts by
    `dock_module.PDB_AUTHOR_TO_P04626_OFFSET` at the point of use - the two
    are NOT the same numbering space despite sharing this loader.
    """
    receptor_ids, _receptor_coords = dock_module.load_receptor_ca()
    prior = pd.read_parquet(PRIOR_PATH)
    return receptor_ids, prior


def real_target_sequences() -> Dict[str, str]:
    """VHH sequence for each of the 3 real HER2 cases, from the real solved
    co-structures (same extraction `claim_b.py` uses)."""
    sequences = {}
    for external_id, pdb4, antigen_chain, vhh_chain, _display in HER2_CASES:
        cplx = build_complex(pdb4, antigen_chain, vhh_chain)
        sequences[external_id] = cplx.vhh_sequence
    return sequences


def blind_target_sequences() -> Dict[str, str]:
    raw = pd.read_csv(RAW_DATA_PATH, usecols=[ID_COLUMN, SEQUENCE_COLUMN])
    subset = raw[raw[ID_COLUMN].isin(BLIND_TARGETS)]
    return {row[ID_COLUMN]: strip_vector_tail(row[SEQUENCE_COLUMN]) for _, row in subset.iterrows()}


# --------------------------------------------------------------------------
# Route builders (per target, aligned to receptor_ids order)
# --------------------------------------------------------------------------

def build_blind_routes(receptor_ids: np.ndarray, prior: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
    """4 per-residue routes for each blind target, from FROZEN checkpoints.

    `receptor_ids` is 1N8Z's native MATURE numbering; `prior`'s `residue_id`
    column is P04626 full-length (G2b). Shift at this lookup boundary and
    use `reindex` (not `.loc`) since a handful of mature residues (603-607,
    just past the construct's His-tag truncation at full-length 624) have
    no full-length prior row at all - those come back NaN, filled to 0.0
    (no scorable prior signal), not raised as a missing-key error.
    """
    receptor_ids_list = receptor_ids.tolist()
    full_length_ids = [rid + dock_module.PDB_AUTHOR_TO_P04626_OFFSET for rid in receptor_ids_list]
    prior_by_id = prior.set_index("residue_id").reindex(full_length_ids)
    composite = prior_by_id["composite_prior_static"].fillna(0.0).to_numpy()
    background_fallback = prior["background_prior"].mean()
    background_filled = prior_by_id["background_prior"].fillna(background_fallback).to_numpy()
    exposure_mask = prior_by_id["exposure_mask"].fillna(0.0).to_numpy()
    tras_footprint = prior_by_id["trastuzumab_footprint"].fillna(0.0).to_numpy()
    pert_footprint = prior_by_id["pertuzumab_footprint"].fillna(0.0).to_numpy()

    p_compete = bc.score_targets_from_checkpoints(target_ids=BLIND_TARGETS).set_index(ID_COLUMN)

    docking = pd.read_csv(DOCKING_FREQ_PATH)
    docking = docking[docking["clone_id"].isin(BLIND_TARGETS)]

    routes = {}
    for target_id in BLIND_TARGETS:
        p_tras = float(p_compete.loc[target_id, "p_compete_Trastuzumab"])
        p_pert = float(p_compete.loc[target_id, "p_compete_Pertuzumab"])
        raw_bin_footprint = (
            FOOTPRINT_WEIGHT_TRASTUZUMAB * p_tras * tras_footprint
            + FOOTPRINT_WEIGHT_PERTUZUMAB * p_pert * pert_footprint
            + FOOTPRINT_WEIGHT_BACKGROUND * background_filled
        )
        clipped = np.clip(raw_bin_footprint, EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING)
        bin_to_footprint = np.where(exposure_mask > 0, clipped, 0.0)

        target_dock = docking[docking["clone_id"] == target_id]
        a8 = target_dock[target_dock["arm"] == "A8_unrestrained"].set_index("residue_id")["contact_frequency"]
        a9 = target_dock[target_dock["arm"] == "A9_restrained"].set_index("residue_id")["contact_frequency"]

        routes[target_id] = {
            "composite_prior": composite,
            "bin_to_footprint": bin_to_footprint,
            "docking_A8_unrestrained": a8.reindex(receptor_ids_list).to_numpy(),
            "docking_A9_restrained": a9.reindex(receptor_ids_list).to_numpy(),
            "p_compete_trastuzumab": p_tras,
            "p_compete_pertuzumab": p_pert,
        }
    return routes


def build_real_routes(receptor_ids: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
    """4 per-residue routes for each real HER2 case, read from the FROZEN
    Phase 7 external-audit predictions CSV (`claim_b.py`'s own output) -
    same routes, same formulas, not recomputed here."""
    receptor_ids_list = receptor_ids.tolist()
    predictions = pd.read_csv(CLAIM_B_PREDICTIONS_PATH)

    routes = {}
    for external_id in REAL_TARGETS:
        rows = predictions[predictions["external_id"] == external_id].set_index("residue_id_1n8z")
        rows = rows.reindex(receptor_ids_list)
        routes[external_id] = {name: rows[name].to_numpy() for name in ROUTE_NAMES}
        routes[external_id]["true_epitope"] = rows["true_epitope"].fillna(False).to_numpy(dtype=bool)
    return routes


def build_all_routes() -> Dict[str, Dict[str, np.ndarray]]:
    receptor_ids, prior = load_receptor_and_prior()
    routes = {}
    routes.update(build_blind_routes(receptor_ids, prior))
    routes.update(build_real_routes(receptor_ids))
    return routes


# --------------------------------------------------------------------------
# Route disagreement
# --------------------------------------------------------------------------

def normalize_to_distribution(scores: np.ndarray) -> np.ndarray:
    """Per-residue prediction -> probability distribution over receptor
    residues, for JS-divergence comparison. Negative/NaN scores clipped to
    0; an all-zero vector (should not happen for these routes, but handled
    rather than dividing by zero) falls back to uniform."""
    s = np.nan_to_num(np.clip(scores, 0.0, None), nan=0.0)
    total = s.sum()
    if total <= 0:
        return np.full_like(s, 1.0 / len(s))
    return s / total


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon DIVERGENCE (bounded [0, 1] in base-2) - `jensenshannon`
    returns the DISTANCE (its square root), so this squares it back."""
    distance = jensenshannon(p, q, base=2)
    return float(distance ** 2) if np.isfinite(distance) else float("nan")


def top_k_overlap(a: np.ndarray, b: np.ndarray, k: int = TOP_K_OVERLAP) -> float:
    top_a = set(np.argsort(-a)[:k].tolist())
    top_b = set(np.argsort(-b)[:k].tolist())
    return len(top_a & top_b) / k


ROUTE_PAIRS = [
    ("bin_to_footprint", "composite_prior"),
    ("bin_to_footprint", "docking_A8_unrestrained"),
    ("composite_prior", "docking_A8_unrestrained"),
    ("bin_to_footprint", "docking_A9_restrained"),
    ("composite_prior", "docking_A9_restrained"),
]

# The 3 pairs used for the PRIMARY aggregate disagreement score. Not fully
# independent - bin_to_footprint and composite_prior share the same hard
# exposure mask and a 0.2-weighted background term, so their JS divergence
# is small and near-constant across targets (0.0002-0.055, checked
# empirically) - but docking_A9's anchor probabilities are built DIRECTLY
# FROM the bin_to_footprint score (`dock.py::build_anchor_probabilities`),
# a much stronger, purely mechanical coupling, so bf-vs-A9/prior-vs-A9 are
# excluded from the primary aggregate and reported separately as a
# corroborating (not primary) check. In practice the primary aggregate's
# real signal is carried almost entirely by the two docking_A8 (fully
# blind, unrestrained) comparisons, since bf-vs-prior sits near zero for
# every target regardless of coverage.
PRIMARY_ROUTE_PAIRS = [
    ("bin_to_footprint", "composite_prior"),
    ("bin_to_footprint", "docking_A8_unrestrained"),
    ("composite_prior", "docking_A8_unrestrained"),
]


def compute_disagreement_for_target(target_id: str, routes: Dict[str, np.ndarray]) -> dict:
    result = {"target_id": target_id}
    distributions = {name: normalize_to_distribution(routes[name]) for name in ROUTE_NAMES}

    for a, b in ROUTE_PAIRS:
        result[f"js_{a}_vs_{b}"] = js_divergence(distributions[a], distributions[b])
        rho, _p = spearmanr(routes[a], routes[b])
        result[f"spearman_{a}_vs_{b}"] = float(rho) if np.isfinite(rho) else float("nan")
        result[f"top{TOP_K_OVERLAP}_overlap_{a}_vs_{b}"] = top_k_overlap(routes[a], routes[b])

    result["route_disagreement_score"] = float(
        np.mean([result[f"js_{a}_vs_{b}"] for a, b in PRIMARY_ROUTE_PAIRS])
    )
    return result


def compute_all_disagreement(routes_by_target: Dict[str, Dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = [compute_disagreement_for_target(tid, routes) for tid, routes in routes_by_target.items()]
    df = pd.DataFrame(rows)
    df["known_coverage_status"] = df["target_id"].map(
        lambda t: "OUT_OF_COVERAGE" if t in KNOWN_OUT_OF_COVERAGE
        else ("COVERED" if t in KNOWN_COVERED else "unknown (blind target)")
    )
    return df.sort_values("route_disagreement_score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Signal 1: RandomForest per-tree predictive variance (deep ensemble, free)
# --------------------------------------------------------------------------

def build_multi_target_feature_matrix(checkpoints: dict, id_to_sequence: Dict[str, str]) -> pd.DataFrame:
    reference = checkpoints[bc.ALL_COMPETITORS[0]]
    targets = pd.DataFrame({ID_COLUMN: list(id_to_sequence.keys()), SEQUENCE_COLUMN: list(id_to_sequence.values())})
    X = bc.build_target_feature_matrix(targets, reference["cdr3_vocabulary"])
    X = X.reindex(columns=reference["feature_columns"], fill_value=0.0)
    X.index = targets[ID_COLUMN].to_numpy()
    return X


def compute_tree_variance(id_to_sequence: Dict[str, str]) -> pd.DataFrame:
    """Per-target, per-competitor mean +/- std of P(compete) across the 300
    trees inside each frozen RandomForest checkpoint - a real deep-ensemble
    signal already present in the checkpoint, no retraining."""
    checkpoints = bc.load_checkpoints()
    X = build_multi_target_feature_matrix(checkpoints, id_to_sequence)

    rows = []
    for target_id in X.index:
        x_row = X.loc[[target_id]]
        row = {"target_id": target_id}
        for competitor, payload in checkpoints.items():
            model = payload["model"]
            tree_probs = np.array([tree.predict_proba(x_row)[:, 1][0] for tree in model.estimators_])
            row[f"p_compete_{competitor.lower()}_mean"] = float(tree_probs.mean())
            row[f"p_compete_{competitor.lower()}_std"] = float(tree_probs.std())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Signal 2: docking contact-frequency variance across the NBB2 4-member ensemble
# --------------------------------------------------------------------------

def load_ligand_ensemble_for_target(target_id: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    if target_id in BLIND_TARGETS:
        return dock_module.load_ligand_ensemble(target_id)
    return harness_module.load_external_ligand_ensemble(f"HER2CASE_{target_id}")


def compute_docking_ensemble_spread(
    target_id: str,
    p_tras: float,
    p_pert: float,
    receptor_ids: np.ndarray,
    receptor_coords: np.ndarray,
    prior: pd.DataFrame,
    rng: np.random.Generator,
) -> dict:
    """Dock each of the 4 NBB2 ensemble members INDIVIDUALLY (A9-restrained
    arm, same restraint/anchor-probability mechanism as the deployed
    pipeline), then take the per-residue std across the 4 resulting
    contact-frequency profiles - the structural analog of the tree-variance
    signal above. Reuses `dock.py`'s own frozen `dock_one_arm` unmodified,
    just called once per member instead of once per pooled ensemble."""
    ligand_ensemble = load_ligand_ensemble_for_target(target_id)
    anchor_probabilities = dock_module.build_anchor_probabilities(receptor_ids, prior, p_tras, p_pert)

    per_member_freq = []
    for member in ligand_ensemble:
        freq = dock_module.dock_one_arm(
            receptor_ids, receptor_coords, [member],
            restrained=True, anchor_probabilities=anchor_probabilities, rng=rng,
        )
        per_member_freq.append(np.array([freq[int(rid)] for rid in receptor_ids]))

    stacked = np.stack(per_member_freq, axis=0)  # [n_members, n_residues]
    per_residue_std = stacked.std(axis=0)
    return {
        "target_id": target_id,
        "n_ensemble_members": len(ligand_ensemble),
        "mean_per_residue_std": float(per_residue_std.mean()),
        "max_per_residue_std": float(per_residue_std.max()),
        "_per_residue_std": per_residue_std,  # dropped before CSV write, kept for debugging
    }


def compute_all_docking_spread(
    routes_by_target: Dict[str, Dict[str, np.ndarray]], seed: int = dock_module.SEED
) -> pd.DataFrame:
    receptor_ids, receptor_coords = dock_module.load_receptor_ca()
    prior = pd.read_parquet(PRIOR_PATH)
    rng = np.random.default_rng(seed)

    rows = []
    for target_id in ALL_TARGETS:
        routes = routes_by_target[target_id]
        p_tras = routes.get("p_compete_trastuzumab")
        p_pert = routes.get("p_compete_pertuzumab")
        if p_tras is None:
            # real cases: recompute from the frozen checkpoint + real sequence
            # (same call claim_b.py makes; cheap, no retraining).
            sequences = real_target_sequences()
            p_compete = score_external_target_from_checkpoints(target_id, sequences[target_id])
            p_tras = p_compete["p_compete_Trastuzumab"]
            p_pert = p_compete["p_compete_Pertuzumab"]
        row = compute_docking_ensemble_spread(target_id, p_tras, p_pert, receptor_ids, receptor_coords, prior, rng)
        row.pop("_per_residue_std")
        rows.append(row)
        print(f"  docking ensemble spread: {target_id} done (mean std={row['mean_per_residue_std']:.4f})")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Routing rule
# --------------------------------------------------------------------------

def build_routing_table(disagreement_df: pd.DataFrame) -> pd.DataFrame:
    """HEDGE/TRUST via an unsupervised median split of route_disagreement_score
    across the full n=8 cohort - the split point uses no label information
    from the 3 real cases, so this is a reasoned rule VALIDATED against
    them, not fit to them (see module docstring / the hard n constraint)."""
    df = disagreement_df.copy()
    median = df["route_disagreement_score"].median()
    df["confidence_rank"] = df["route_disagreement_score"].rank(method="first").astype(int)  # 1 = most disagreement
    df["routing_decision"] = np.where(df["route_disagreement_score"] >= median, "HEDGE", "TRUST")
    df.attrs["median_split_value"] = float(median)
    return df


def hedge_counterfactual(routing_df: pd.DataFrame, routes_by_target: Dict[str, Dict[str, np.ndarray]]) -> pd.DataFrame:
    """For the 3 real cases only (true_epitope known): PR-AUC using
    bin_to_footprint always (WITHOUT hedge) vs. the routing rule's decision
    (WITH hedge: HEDGE targets fall back to composite_prior) - does hedging
    the flagged out-of-coverage targets reduce confident-wrong loss?"""
    from sklearn.metrics import average_precision_score

    rows = []
    for target_id in REAL_TARGETS:
        routes = routes_by_target[target_id]
        true_mask = routes["true_epitope"]
        decision = routing_df.loc[routing_df["target_id"] == target_id, "routing_decision"].iloc[0]

        pr_auc_without_hedge = average_precision_score(true_mask, routes["bin_to_footprint"])
        hedged_prediction = routes["composite_prior"] if decision == "HEDGE" else routes["bin_to_footprint"]
        pr_auc_with_hedge = average_precision_score(true_mask, hedged_prediction)

        rows.append({
            "target_id": target_id,
            "routing_decision": decision,
            "pr_auc_bin_to_footprint_always": pr_auc_without_hedge,
            "pr_auc_with_routing_rule": pr_auc_with_hedge,
            "delta": pr_auc_with_hedge - pr_auc_without_hedge,
        })
    return pd.DataFrame(rows)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Building per-target routes (composite_prior, bin_to_footprint, docking A8/A9)...")
    routes_by_target = build_all_routes()

    print("Computing route disagreement (Task 0)...")
    disagreement_df = compute_all_disagreement(routes_by_target)
    disagreement_df.to_csv(RESULTS_DIR / "route_disagreement.csv", index=False)
    print(disagreement_df[["target_id", "known_coverage_status", "route_disagreement_score"]].to_string(index=False))

    print("\nComputing RandomForest per-tree variance (Task 1a)...")
    id_to_sequence = {**blind_target_sequences(), **real_target_sequences()}
    tree_variance_df = compute_tree_variance(id_to_sequence)
    tree_variance_df.to_csv(RESULTS_DIR / "tree_variance.csv", index=False)
    print(tree_variance_df.to_string(index=False))

    print("\nComputing docking ensemble spread (Task 1b) - this dockings 4 members x 8 targets...")
    docking_spread_df = compute_all_docking_spread(routes_by_target)
    docking_spread_df.to_csv(RESULTS_DIR / "docking_ensemble_spread.csv", index=False)

    print("\nBuilding routing table (Task 2)...")
    routing_df = build_routing_table(disagreement_df)
    routing_df.to_csv(RESULTS_DIR / "routing_decisions.csv", index=False)
    print(routing_df[["target_id", "known_coverage_status", "route_disagreement_score",
                       "confidence_rank", "routing_decision"]].to_string(index=False))

    print("\nHedge counterfactual on the 3 real cases...")
    counterfactual_df = hedge_counterfactual(routing_df, routes_by_target)
    counterfactual_df.to_csv(RESULTS_DIR / "hedge_counterfactual.csv", index=False)
    print(counterfactual_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
