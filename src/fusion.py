"""Phase 9: fusion, routing, and the final Track A submission.

**This phase must be willing to conclude the sophisticated routes don't
earn their place.** Two independent ground-truth encounters already found
against them: Phase 7's external audit (`reports/phase7_external/README.md`)
and Phase 8B's routing counterfactual (`reports/phase8b/README.md`) both
showed `bin_to_footprint` LOSING to the plain whole-surface
`composite_prior` on the 3 real HER2 cases (9MTE/9MTX). This module tests
that again, explicitly, before building anything - see `task0_baseline()`.

**Hard rule: nothing here is fit to the 3 real HER2 cases (27A05, 47D05,
29E09).** n=3 is far too small - fitting fusion weights to make those 3
come out right would be the exact overfitting this project has avoided
throughout (`sepiq-phase6-adaptation-gate`, `sepiq-phase7-thesis-verdict`,
`sepiq-phase8b-uncertainty-verdict` memories). Fusion weights
(`FUSION_WEIGHTS` below) are set by REASONING from accumulated evidence
and documented; the 3 real cases are used only to CHECK the reasoned
choice against the Task 0 baseline, never to tune it. The one place a
real n exists is Phase 7 CLAIM A's 232-cluster docking-machinery
generalization result - that informs the RELATIVE SCALE of the docking
weight (it has real but modest independent value, p=0.007), not the
HER2-specific route balance, which is a different question that dataset
cannot answer (it is not HER2).

Reuses `src.uncertainty`'s route builders (composite_prior, bin_to_footprint,
docking_A8/A9) verbatim - nothing here retrains a classifier, re-runs
docking's own pipeline, or touches splits/labels/priors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import submit as submit_module
from src import uncertainty as unc
from src.her2_numbering import get_residue_ids
from src.structure import dock as dock_module

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "reports" / "phase9"
SUBMISSION_PATH = REPO_ROOT / "submissions" / "latest.csv"

REAL_TARGETS = unc.REAL_TARGETS
BLIND_TARGETS = unc.BLIND_TARGETS
ALL_TARGETS = unc.ALL_TARGETS
KNOWN_OUT_OF_COVERAGE = unc.KNOWN_OUT_OF_COVERAGE
KNOWN_COVERED = unc.KNOWN_COVERED

EXPOSED_PROB_FLOOR = submit_module.EXPOSED_PROB_FLOOR
EXPOSED_PROB_CEILING = submit_module.EXPOSED_PROB_CEILING

# --------------------------------------------------------------------------
# Task 0: per-route ground-truth baseline (the heretical test, run FIRST)
# --------------------------------------------------------------------------

BASELINE_ROUTES = [
    "composite_prior",
    "bin_to_footprint",
    "docking_A8_unrestrained",
    "docking_A9_restrained",
    "uniform_floor",
]


def add_uniform_floor(routes: Dict[str, np.ndarray], exposure_mask: np.ndarray) -> None:
    """A trivial floor: every exposed residue scored identically (1.0),
    every buried residue 0.0 - carries zero per-residue discrimination,
    the honest null model these routes must beat."""
    routes["uniform_floor"] = exposure_mask.astype(float)


def task0_ground_truth_baseline(routes_by_target: Dict[str, Dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for target_id in REAL_TARGETS:
        routes = routes_by_target[target_id]
        true_mask = routes["true_epitope"]
        row = {"target_id": target_id}
        for route_name in BASELINE_ROUTES:
            row[f"pr_auc_{route_name}"] = float(average_precision_score(true_mask, routes[route_name]))
        rows.append(row)
    df = pd.DataFrame(rows)
    mean_row = {"target_id": "MEAN"}
    for route_name in BASELINE_ROUTES:
        mean_row[f"pr_auc_{route_name}"] = df[f"pr_auc_{route_name}"].mean()
    return pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)


# --------------------------------------------------------------------------
# Task 1: reasoned fusion weights (documented, not fit to n=3)
# --------------------------------------------------------------------------

# score(r, v) = W_BIN * bin_to_footprint(r, v)
#             + W_DOCK * docking_A9_restrained(r, v)
#             + W_PRIOR * composite_prior(r)
#             , hard-masked by exposure afterward.
#
# Ordering (substantial > moderate > modest) reasoned from THREE separate
# pieces of accumulated evidence, none of them the 3 real HER2 cases:
#
# W_PRIOR = 0.50 (substantial, the largest single weight). Two independent
#   ground-truth encounters (Phase 7 external audit, Phase 8B routing
#   counterfactual) both found the VHH-agnostic composite_prior generalizes
#   better than either of the two VHH-specific routes on real HER2 epitopes
#   - it is the only route that recovered any real signal on the one
#   covered real case (47D05, 0.1234 vs bin_to_footprint's 0.0577). This is
#   PATTERN evidence (2/2 encounters), not a fit to those cases' numbers.
#
# W_DOCK = 0.30 (moderate). Phase 7 CLAIM A found restraint-guided docking
#   (A9) beats unrestrained (A8) on n=232 REAL external nanobody-antigen
#   complexes (sign-test p=0.007, mean PR-AUC 0.1403 vs 0.1247 - a real but
#   modest ~12.5% relative uplift). This is a legitimate n to inform
#   "docking-as-a-mechanism has real, if modest, value" - explicitly NOT
#   HER2 data, so it calibrates the RELATIVE SCALE of this weight
#   (moderate, not dominant, not negligible) rather than being fit to HER2.
#   The A9 (restraint-guided) arm is used here, matching what CLAIM A found
#   beats the blind alternative.
#
# W_BIN = 0.20 (modest, deliberately the smallest). The bin classifier's
#   underlying competition-assay signal is real and learnable (Phase 7
#   Task 1: 4/4 leave-target-out direction-correct on genuinely held-out
#   blind targets) - it is not being zeroed out. But its SPATIAL
#   projection (bin -> footprint) has now LOST to the plain composite
#   prior on both real-ground-truth encounters available (Phase 7 CLAIM B,
#   Phase 8B), because HER2's real epitope diversity (Domain I/III) sits
#   outside the 2 domains (II/IV) the footprint prior can represent at
#   all. Kept modest and non-dominant rather than zero, since the
#   classifier's own direction-accuracy is real evidence of value even
#   though its spatial translation currently under-covers.
FUSION_DOCK_ARM = "docking_A9_restrained"
FUSION_WEIGHTS = {"bin_to_footprint": 0.20, FUSION_DOCK_ARM: 0.30, "composite_prior": 0.50}
assert abs(sum(FUSION_WEIGHTS.values()) - 1.0) < 1e-9


def compute_fusion_score(routes: Dict[str, np.ndarray], exposure_mask: np.ndarray) -> np.ndarray:
    raw = sum(FUSION_WEIGHTS[name] * routes[name] for name in FUSION_WEIGHTS)
    return np.where(exposure_mask > 0, raw, 0.0)


def task1_fusion_check(routes_by_target: Dict[str, Dict[str, np.ndarray]], exposure_mask: np.ndarray) -> pd.DataFrame:
    """CHECK (never fit) the reasoned fusion against Task 0's prior-alone
    baseline on the 3 real cases."""
    rows = []
    for target_id in REAL_TARGETS:
        routes = routes_by_target[target_id]
        true_mask = routes["true_epitope"]
        fused = compute_fusion_score(routes, exposure_mask)
        pr_auc_fusion = float(average_precision_score(true_mask, fused))
        pr_auc_prior_alone = float(average_precision_score(true_mask, routes["composite_prior"]))
        rows.append({
            "target_id": target_id,
            "pr_auc_reasoned_fusion": pr_auc_fusion,
            "pr_auc_composite_prior_alone": pr_auc_prior_alone,
            "fusion_beats_prior_alone": pr_auc_fusion > pr_auc_prior_alone,
        })
    df = pd.DataFrame(rows)
    mean_row = {
        "target_id": "MEAN",
        "pr_auc_reasoned_fusion": df["pr_auc_reasoned_fusion"].mean(),
        "pr_auc_composite_prior_alone": df["pr_auc_composite_prior_alone"].mean(),
        "fusion_beats_prior_alone": df["pr_auc_reasoned_fusion"].mean() > df["pr_auc_composite_prior_alone"].mean(),
    }
    return pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)


# --------------------------------------------------------------------------
# Task 2: binary out-of-coverage hedge (Phase 8B's clean binary signal)
# --------------------------------------------------------------------------

def compute_out_of_coverage_flag(disagreement_df: pd.DataFrame) -> pd.DataFrame:
    """Phase 8B's cleanest finding was BINARY, not the noisy continuous
    ranking: top-19 overlap between `docking_A8_unrestrained` (fully
    structure-only, zero classifier/prior information) and each of
    `bin_to_footprint` / `composite_prior` was exactly 0% for both known
    out-of-coverage real cases and 10.5% for the known covered case. This
    flags a target OUT_OF_COVERAGE only when BOTH overlaps are exactly
    zero (the conservative, literal reading of "binary ~0% vs 10.5%") -
    not an average or a fitted cutoff."""
    df = disagreement_df.copy()
    bf_col = "top19_overlap_bin_to_footprint_vs_docking_A8_unrestrained"
    prior_col = "top19_overlap_composite_prior_vs_docking_A8_unrestrained"
    df["out_of_coverage_flag"] = (df[bf_col] == 0.0) & (df[prior_col] == 0.0)
    df["routing_decision"] = np.where(df["out_of_coverage_flag"], "HEDGE", "TRUST")
    return df[["target_id", bf_col, prior_col, "out_of_coverage_flag", "routing_decision"]]


def build_routed_score(
    target_id: str,
    routes: Dict[str, np.ndarray],
    exposure_mask: np.ndarray,
    routing_decision: str,
) -> np.ndarray:
    """**Task 1's ground-truth check failed** (reasoned fusion mean PR-AUC
    0.0496 < composite_prior-alone 0.0686, losing on all 3 real cases
    individually, not just on average) - per that task's own instruction
    ("if it does NOT [beat prior-alone], prefer the simpler prior-dominant
    config"), the DEPLOYED route for BOTH HEDGE and TRUST targets is
    `composite_prior` alone, not the reasoned fusion. The fusion (weights
    documented above) is still reported in the Task 5 ablation ladder as
    A10, honestly labeled as losing to A2 (prior alone) - it is not
    silently dropped, just not deployed. HEDGE and TRUST still differ:
    Task 3's spread discipline flattens HEDGE targets further as an extra
    safety margin, matching Phase 8B's finding that even the prior can
    carry real residual structure worth damping on a target flagged
    out-of-coverage."""
    return np.where(exposure_mask > 0, routes["composite_prior"], 0.0)


# --------------------------------------------------------------------------
# Task 3: spread discipline (no heavy calibration - G5 is PR-AUC, rank-based)
# --------------------------------------------------------------------------

def apply_spread_discipline(
    scores: np.ndarray, exposure_mask: np.ndarray, hedged: bool
) -> np.ndarray:
    """Clip exposed residues to [FLOOR, CEILING] (never exactly 0/1);
    buried residues stay hard-masked at 0.0. For HEDGED (out-of-coverage)
    targets, additionally flatten toward the prior's own natural range
    rather than letting any single exposed residue dominate - confident-
    wrong is the worst outcome under this metric at n=7, and a hedge that
    still spikes sharply somewhere defeats its own purpose."""
    clipped = np.clip(scores, EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING)
    exposed = np.where(exposure_mask > 0, clipped, 0.0)
    if not hedged:
        return exposed
    exposed_vals = exposed[exposure_mask > 0]
    if exposed_vals.size == 0:
        return exposed
    p95 = np.percentile(exposed_vals, 95)
    flattened = np.minimum(exposed, max(p95, EXPOSED_PROB_FLOOR))
    return np.where(exposure_mask > 0, np.clip(flattened, EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING), 0.0)


# --------------------------------------------------------------------------
# Task 4: final Track A submission
# --------------------------------------------------------------------------

def build_final_submission(
    routes_by_target: Dict[str, Dict[str, np.ndarray]],
    routing_by_target: Dict[str, str],
    exposure_mask: np.ndarray,
) -> pd.DataFrame:
    # receptor_ids is 1N8Z's native MATURE numbering (load_receptor_ca());
    # the emitted residue_index must be P04626 full-length (G2b) - shift at
    # this final output boundary, same offset as every other lookup that
    # crosses between the two numbering spaces (src/structure/dock.py,
    # src/uncertainty.py, src/external_validation/claim_b.py).
    receptor_ids, _receptor_coords = dock_module.load_receptor_ca()
    receptor_ids_list = [int(rid) + dock_module.PDB_AUTHOR_TO_P04626_OFFSET for rid in receptor_ids]
    full_residue_ids = get_residue_ids()  # G2b RESOLVED 2026-08-16 - see src/her2_numbering.py

    rows = []
    for target_id in BLIND_TARGETS:
        routes = routes_by_target[target_id]
        decision = routing_by_target[target_id]
        raw_score = build_routed_score(target_id, routes, exposure_mask, decision)
        final_score = apply_spread_discipline(raw_score, exposure_mask, hedged=(decision == "HEDGE"))
        score_by_residue = dict(zip(receptor_ids_list, final_score))
        for residue_id in full_residue_ids:
            # Residues 1N8Z never resolved (or that fell outside the scored
            # construct after the G2b offset remap) have no docking/prior
            # coordinate at all - fall back to the deliberately-uninformative
            # null probability rather than silently omitting the row
            # (submit.py's residue-coverage check requires every scored
            # residue present).
            prob = score_by_residue.get(int(residue_id), submit_module.NULL_PROB)
            rows.append({"vhh_id": target_id, "residue_index": int(residue_id), "epitope_prob": float(prob)})
    return pd.DataFrame(rows, columns=submit_module.SUBMISSION_COLUMNS)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Building per-target routes (Phase 8B builders, frozen artifacts)...")
    routes_by_target = unc.build_all_routes()
    receptor_ids, prior = unc.load_receptor_and_prior()
    # receptor_ids (1N8Z mature numbering) vs prior["residue_id"] (P04626
    # full-length, G2b) - shift + reindex (not .loc) at this lookup
    # boundary; a handful of mature residues (603-607) have no full-length
    # prior row and fall back to exposure_mask=0.0 (unscored, not buried).
    full_length_ids = [int(rid) + dock_module.PDB_AUTHOR_TO_P04626_OFFSET for rid in receptor_ids]
    exposure_mask = prior.set_index("residue_id").reindex(full_length_ids)["exposure_mask"].fillna(0.0).to_numpy()
    for routes in routes_by_target.values():
        add_uniform_floor(routes, exposure_mask)

    print("\n=== TASK 0: per-route ground-truth baseline ===")
    baseline_df = task0_ground_truth_baseline(routes_by_target)
    baseline_df.to_csv(RESULTS_DIR / "task0_ground_truth_baseline.csv", index=False)
    print(baseline_df.to_string(index=False))

    print("\n=== TASK 1: reasoned fusion check ===")
    fusion_check_df = task1_fusion_check(routes_by_target, exposure_mask)
    fusion_check_df.to_csv(RESULTS_DIR / "task1_fusion_check.csv", index=False)
    print(fusion_check_df.to_string(index=False))

    print("\n=== TASK 2: binary out-of-coverage hedge routing ===")
    disagreement_df = pd.read_csv(REPO_ROOT / "reports" / "phase8b" / "route_disagreement.csv")
    routing_df = compute_out_of_coverage_flag(disagreement_df)
    routing_df.to_csv(RESULTS_DIR / "task2_routing.csv", index=False)
    print(routing_df.to_string(index=False))

    routing_by_target = dict(zip(routing_df["target_id"], routing_df["routing_decision"]))

    print("\n=== TASK 4: final submission ===")
    submission_df = build_final_submission(routes_by_target, routing_by_target, exposure_mask)
    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(SUBMISSION_PATH, index=False)
    print(f"Wrote {len(submission_df)} rows to {SUBMISSION_PATH}")

    results = submit_module.validate_submission(submission_df)
    all_ok = all(ok for _name, ok, _detail in results)
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not all_ok:
        raise RuntimeError("Final submission failed validate_submission()")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
