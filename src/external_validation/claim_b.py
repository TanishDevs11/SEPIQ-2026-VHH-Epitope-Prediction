"""Phase 7 external validation, Task 3: CLAIM B, the HER2 case study.

The highest-value test available to this project: does the ACTUAL frozen
HER2 pipeline - the composite prior, the bin-classifier bin->footprint
route (currently the best Track A route per
[[sepiq_phase7_thesis_verdict]]), and the CA-level docking sampler -
recover the TRUE epitope of a REAL HER2-nanobody structure? Three VHHs,
from the two CLEAN post-cutoff co-structures the Phase 7 audit found:
27A05 and 47D05 (9MTE), 29E09 (9MTX).

**Numbering, checked not assumed** (see `her2_alignment.py`'s docstring for
the full finding): 9MTE/9MTX's HER2 antigen chain uses a different author
numbering than 1N8Z, the structure every frozen prior/footprint/classifier
prediction in this project is indexed against (a uniform +22 offset for
9MTE, near-uniform for 9MTX with two amino-acid differences). Every
comparison here goes through `her2_alignment.build_her2_mapping()` first -
true epitope residues are translated into 1N8Z-numbering before scoring
against any frozen prediction, never compared directly by raw ID.

**Routes run, exactly as the deployed pipeline would for a blind target:**
  1. Composite prior only (`composite_prior_static` - VHH-agnostic, Task 0's
     structural floor, the A2 ablation baseline in `reports/phase7/README.md`).
  2. Bin-classifier bin->footprint (`src/submit.py::build_from_prior_submission`'s
     formula, scored from the FROZEN checkpoints in `models/checkpoints/` -
     not retrained here).
  3. Docking, both arms (A8 unrestrained / A9 restraint-guided using the
     SAME footprint-weighted anchor probabilities as the real HER2 pipeline,
     `src/structure/dock.py::build_anchor_probabilities`, against the
     frozen 1N8Z receptor - not the external antigen structure, since this
     IS the real deployed HER2 pipeline being tested, not the generalization
     harness).

Every route above reads existing frozen artifacts (prior parquet, bin
classifier checkpoints, 1N8Z receptor) read-only. Nothing here retrains or
overwrites them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import bin_classifier as bc
from src import submit as submit_module
from src.external_validation import harness as harness_module
from src.external_validation.her2_alignment import build_her2_mapping
from src.external_validation.structures import build_complex
from src.generalization_probe import nearest_neighbor_identity
from src.clustering import ID_COLUMN, SEQUENCE_COLUMN, load_labeled_sequences_stripped
from src.structure import dock as dock_module

REPO_ROOT = Path(__file__).resolve().parents[2]
PRIOR_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
RESULTS_DIR = REPO_ROOT / "reports" / "phase7_external"
CLAIM_B_PREDICTIONS_PATH = RESULTS_DIR / "claim_b_her2_case_study_predictions.csv"
CLAIM_B_SUMMARY_PATH = RESULTS_DIR / "claim_b_summary.md"

# (external_id, pdb4, antigen_chain, vhh_chain, display_name)
HER2_CASES = [
    ("27A05", "9MTE", "C", "A", "9MTE VHH 27A05"),
    ("47D05", "9MTE", "C", "B", "9MTE VHH 47D05"),
    ("29E09", "9MTX", "B", "A", "9MTX VHH 29E09"),
]

FOOTPRINT_WEIGHT_TRASTUZUMAB = submit_module.FOOTPRINT_WEIGHT_TRASTUZUMAB
FOOTPRINT_WEIGHT_PERTUZUMAB = submit_module.FOOTPRINT_WEIGHT_PERTUZUMAB
FOOTPRINT_WEIGHT_BACKGROUND = submit_module.FOOTPRINT_WEIGHT_BACKGROUND
EXPOSED_PROB_FLOOR = submit_module.EXPOSED_PROB_FLOOR
EXPOSED_PROB_CEILING = submit_module.EXPOSED_PROB_CEILING

# Standard literature HER2 (ERBB2) ECD domain boundaries (approximate,
# 1N8Z-style numbering, Cho et al. 2003) - informational context only, NOT
# something this project's own data independently pins down (see G10,
# docs/gates.md: "no construct, no domain boundaries" in the dataset
# itself). Reported for orientation, never as a project-verified fact.
LITERATURE_DOMAIN_BOUNDARIES = [
    ("Domain I", 1, 195),
    ("Domain II", 196, 320),
    ("Domain III", 321, 488),
    ("Domain IV", 489, 630),
]


def score_external_target_from_checkpoints(vhh_id: str, sequence: str) -> Dict[str, float]:
    """Score one arbitrary external VHH sequence with the FROZEN bin
    classifier checkpoints - a small variant of
    `bin_classifier.score_targets_from_checkpoints` that takes a sequence
    directly instead of looking `vhh_id` up in `data/raw/` (external VHHs
    are not SEPIQ clones)."""
    checkpoints = bc.load_checkpoints()
    targets = pd.DataFrame({ID_COLUMN: [vhh_id], SEQUENCE_COLUMN: [sequence]})
    reference = checkpoints[bc.ALL_COMPETITORS[0]]
    X_target = bc.build_target_feature_matrix(targets, reference["cdr3_vocabulary"])
    X_target = X_target.reindex(columns=reference["feature_columns"], fill_value=0.0)
    return {
        f"p_compete_{competitor}": float(payload["model"].predict_proba(X_target)[:, 1][0])
        for competitor, payload in checkpoints.items()
    }


def literature_domain_for_residue(residue_id_1n8z: int) -> str:
    for name, start, end in LITERATURE_DOMAIN_BOUNDARIES:
        if start <= residue_id_1n8z <= end:
            return name
    return "outside 1-630"


def run_one_case(external_id: str, pdb4: str, antigen_chain: str, vhh_chain: str, predictor, rng) -> dict:
    cplx = build_complex(pdb4, antigen_chain, vhh_chain)
    true_epitope_native = cplx.true_epitope()

    mapping, identity = build_her2_mapping(cplx.antigen_residue_ids, _chain_seq(cplx))
    true_epitope_1n8z = {mapping[rid] for rid in true_epitope_native if rid in mapping}

    prior = pd.read_parquet(PRIOR_PATH)
    receptor_ids, receptor_coords = dock_module.load_receptor_ca()
    receptor_ids_list = receptor_ids.tolist()
    true_mask = np.isin(receptor_ids, list(true_epitope_1n8z))

    # receptor_ids is 1N8Z's native MATURE numbering; prior["residue_id"] is
    # P04626 full-length (G2b). Shift at this lookup boundary, and use
    # reindex (not .loc) since a handful of mature residues (603-607, just
    # past the construct's His-tag truncation at full-length 624) have no
    # full-length prior row - those come back NaN, filled to 0.0.
    full_length_ids = [rid + dock_module.PDB_AUTHOR_TO_P04626_OFFSET for rid in receptor_ids_list]
    prior_by_id = prior.set_index("residue_id").reindex(full_length_ids)

    # Route 1: composite prior (VHH-agnostic).
    composite_scores = prior_by_id["composite_prior_static"].fillna(0.0).to_numpy()

    # Route 2: bin classifier -> footprint (frozen checkpoints).
    p_compete = score_external_target_from_checkpoints(external_id, cplx.vhh_sequence)
    background_fallback = prior["background_prior"].mean()
    background_filled = prior_by_id["background_prior"].fillna(background_fallback).to_numpy()
    exposure_mask = prior_by_id["exposure_mask"].fillna(0.0).to_numpy()
    tras_footprint = prior_by_id["trastuzumab_footprint"].fillna(0.0).to_numpy()
    pert_footprint = prior_by_id["pertuzumab_footprint"].fillna(0.0).to_numpy()
    bin_footprint_raw = (
        FOOTPRINT_WEIGHT_TRASTUZUMAB * p_compete["p_compete_Trastuzumab"] * tras_footprint
        + FOOTPRINT_WEIGHT_PERTUZUMAB * p_compete["p_compete_Pertuzumab"] * pert_footprint
        + FOOTPRINT_WEIGHT_BACKGROUND * background_filled
    )
    bin_footprint_clipped = np.clip(bin_footprint_raw, EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING)
    bin_footprint_scores = np.where(exposure_mask > 0, bin_footprint_clipped, 0.0)

    # Route 3: docking (both arms), against the frozen 1N8Z receptor.
    external_fold_id = f"HER2CASE_{external_id}"
    harness_module.fold_external_vhh(predictor, external_fold_id, cplx.vhh_sequence)
    ligand_ensemble = harness_module.load_external_ligand_ensemble(external_fold_id)
    anchor_probabilities = dock_module.build_anchor_probabilities(
        receptor_ids, prior, p_compete["p_compete_Trastuzumab"], p_compete["p_compete_Pertuzumab"]
    )
    freq_a8 = dock_module.dock_one_arm(
        receptor_ids, receptor_coords, ligand_ensemble,
        restrained=False, anchor_probabilities=None, rng=rng,
    )
    freq_a9 = dock_module.dock_one_arm(
        receptor_ids, receptor_coords, ligand_ensemble,
        restrained=True, anchor_probabilities=anchor_probabilities, rng=rng,
    )
    dock_a8_scores = np.array([freq_a8[int(rid)] for rid in receptor_ids])
    dock_a9_scores = np.array([freq_a9[int(rid)] for rid in receptor_ids])

    routes = {
        "composite_prior": composite_scores,
        "bin_to_footprint": bin_footprint_scores,
        "docking_A8_unrestrained": dock_a8_scores,
        "docking_A9_restrained": dock_a9_scores,
    }

    pr_auc = {name: average_precision_score(true_mask, scores) for name, scores in routes.items()}

    # Predictions dataframe (per-residue, every route) for the record.
    pred_rows = []
    for pos, (rid, is_true) in enumerate(zip(receptor_ids_list, true_mask)):
        row = {"external_id": external_id, "residue_id_1n8z": int(rid), "true_epitope": bool(is_true)}
        for name, scores in routes.items():
            row[name] = float(scores[pos])
        pred_rows.append(row)

    true_domains = sorted({literature_domain_for_residue(rid) for rid in true_epitope_1n8z})
    # prior["residue_id"] is P04626 full-length (G2b); true_epitope_1n8z is
    # 1N8Z-mature (this module's established reference frame) - shift the
    # prior's contact sets back to mature before intersecting.
    tras_contacts_1n8z = {
        rid - dock_module.PDB_AUTHOR_TO_P04626_OFFSET
        for rid in prior.loc[prior["trastuzumab_contact"], "residue_id"]
    }
    pert_contacts_1n8z = {
        rid - dock_module.PDB_AUTHOR_TO_P04626_OFFSET
        for rid in prior.loc[prior["pertuzumab_contact"], "residue_id"]
    }
    tras_overlap = len(true_epitope_1n8z & tras_contacts_1n8z)
    pert_overlap = len(true_epitope_1n8z & pert_contacts_1n8z)

    summary = {
        "external_id": external_id,
        "pdb4": pdb4,
        "her2_numbering_alignment_identity": identity,
        "n_true_epitope_native": len(true_epitope_native),
        "n_true_epitope_mapped_to_1n8z": len(true_epitope_1n8z),
        "true_epitope_1n8z_residues": sorted(true_epitope_1n8z),
        "true_epitope_literature_domains": true_domains,
        "n_overlap_with_trastuzumab_contact": tras_overlap,
        "n_overlap_with_pertuzumab_contact": pert_overlap,
        "p_compete_trastuzumab": p_compete["p_compete_Trastuzumab"],
        "p_compete_pertuzumab": p_compete["p_compete_Pertuzumab"],
        "p_compete_rabmab": p_compete["p_compete_RabMAb"],
    }
    for name, score in pr_auc.items():
        summary[f"pr_auc_{name}"] = score

    return summary, pd.DataFrame(pred_rows)


def _chain_seq(cplx):
    from src.external_validation.structures import _chain_sequence
    return _chain_sequence(cplx.antigen_chain)


def identity_to_sepiq_training(vhh_sequences: Dict[str, str]) -> pd.Series:
    train = load_labeled_sequences_stripped()
    train_sequences = train["sequence"].reset_index(drop=True)
    query = pd.Series(list(vhh_sequences.values()), index=list(vhh_sequences.keys()))
    scores = nearest_neighbor_identity(query, train_sequences)
    return pd.Series(scores, index=query.index)


def run_claim_b() -> pd.DataFrame:
    predictor = harness_module.get_predictor()
    rng = np.random.default_rng(dock_module.SEED)

    summaries = []
    all_predictions = []
    vhh_sequences = {}
    for external_id, pdb4, antigen_chain, vhh_chain, _display in HER2_CASES:
        cplx = build_complex(pdb4, antigen_chain, vhh_chain)
        vhh_sequences[external_id] = cplx.vhh_sequence
        summary, predictions = run_one_case(external_id, pdb4, antigen_chain, vhh_chain, predictor, rng)
        summaries.append(summary)
        all_predictions.append(predictions)

    nn_identity = identity_to_sepiq_training(vhh_sequences)
    summary_df = pd.DataFrame(summaries)
    summary_df["nn_identity_to_sepiq_training"] = summary_df["external_id"].map(nn_identity)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(all_predictions, ignore_index=True).to_csv(CLAIM_B_PREDICTIONS_PATH, index=False)
    return summary_df


def write_summary_markdown(summary_df: pd.DataFrame) -> None:
    lines = ["# Task 3 -- CLAIM B: the HER2 case study (9MTE/9MTX)", ""]
    for _, row in summary_df.iterrows():
        lines.append(f"## {row['external_id']} ({row['pdb4']})")
        lines.append("")
        lines.append(
            f"- Numbering alignment to 1N8Z: {row['her2_numbering_alignment_identity']:.4f} sequence identity over the mapped region"
        )
        lines.append(
            f"- True epitope: {row['n_true_epitope_mapped_to_1n8z']} residues (1N8Z numbering), "
            f"literature domain(s): {row['true_epitope_literature_domains']}"
        )
        lines.append(
            f"- Overlap with trastuzumab contact residues: {row['n_overlap_with_trastuzumab_contact']}; "
            f"with pertuzumab contact residues: {row['n_overlap_with_pertuzumab_contact']}"
        )
        lines.append(
            f"- Bin classifier: P(compete Trastuzumab)={row['p_compete_trastuzumab']:.3f}, "
            f"P(compete Pertuzumab)={row['p_compete_pertuzumab']:.3f}, "
            f"P(compete RabMAb)={row['p_compete_rabmab']:.3f}"
        )
        lines.append(
            f"- Sequence identity to nearest SEPIQ training clone: {row['nn_identity_to_sepiq_training']:.4f}"
        )
        lines.append("")
        lines.append("| route | PR-AUC vs true epitope |")
        lines.append("|---|---:|")
        for route in ("composite_prior", "bin_to_footprint", "docking_A8_unrestrained", "docking_A9_restrained"):
            lines.append(f"| {route} | {row[f'pr_auc_{route}']:.4f} |")
        lines.append("")
    CLAIM_B_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.external_validation.claim_b")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    summary_df = run_claim_b()
    write_summary_markdown(summary_df)
    print(summary_df.to_string(index=False))
    print(f"\nWrote {CLAIM_B_PREDICTIONS_PATH} and {CLAIM_B_SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
