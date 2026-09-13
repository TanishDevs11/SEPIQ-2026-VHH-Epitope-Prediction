"""Chain A (HER2 epitope) predictions for the official-format submissions.

Task 1 of the submission-build effort: map the deployed Composite Prior v1
per-residue HER2 predictions onto each real ONU template's chain-A rows.
Reuses `src/priors.py`'s frozen `data/reference/her2_residue_prior.parquet`
and `src/uncertainty.py` / `src/fusion.py`'s frozen route builders VERBATIM
- nothing here retrains a classifier, re-runs docking, or recomputes the
prior. It only reads those frozen artifacts and reshapes their output into
`{residue_id: probability}` dicts keyed on `src/her2_numbering.py`'s P04626
full-length scheme, which is a 1:1, no-offset match to every template's
chain-A `seqNum` (confirmed in `reports/submission_build/
task0_template_audit.md`).

Every function returns a dict covering ALL 624 `get_residue_ids()` values -
`src/submission_format.fill_template` defaults any missing key to 0.0, but
for the composite-prior route (`composite_prior_scores`) there are none:
the prior parquet already has a defined value (background floor or hard
zero) for all 624 residues (verified this session). Only the fusion route
(`fusion_scores`) has a real "outside our scored set" gap - the ~43
full-length residues 1N8Z never resolved, which fall back to 0.0 per this
build's stated convention (not the older deployed pipeline's NULL_PROB=0.5
placeholder - that placeholder existed only because `src/submit.py`'s
provisional schema needed a full residue row; the official template's
"omitted rows may default to 0" convention makes 0.0 the more honest
placeholder for a truly unscored residue here).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src import submit as submit_module
from src import uncertainty as unc
from src.her2_numbering import get_residue_ids
from src.structure import dock as dock_module

REPO_ROOT = Path(__file__).resolve().parent.parent
PRIOR_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
PHASE9_ROUTING_PATH = REPO_ROOT / "reports" / "phase9" / "task2_routing.csv"
PHASE8B_DISAGREEMENT_PATH = REPO_ROOT / "reports" / "phase8b" / "route_disagreement.csv"

EXPOSED_PROB_FLOOR = submit_module.EXPOSED_PROB_FLOOR
EXPOSED_PROB_CEILING = submit_module.EXPOSED_PROB_CEILING

TARGETS = ["ONU11", "ONU13", "ONU23"]


def _prior_frame() -> pd.DataFrame:
    return pd.read_parquet(PRIOR_PATH)


def _clip_exposed(raw: np.ndarray, exposure_mask: np.ndarray) -> np.ndarray:
    clipped = np.clip(raw, EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING)
    return np.where(exposure_mask > 0, clipped, 0.0)


def _flatten_hedged(scores: np.ndarray, exposure_mask: np.ndarray) -> np.ndarray:
    """Phase 9's spread-discipline flatten for HEDGE targets (src/fusion.py
    `apply_spread_discipline`, reproduced verbatim): cap exposed residues at
    the 95th percentile of the target's own exposed-residue distribution."""
    exposed_vals = scores[exposure_mask > 0]
    if exposed_vals.size == 0:
        return scores
    p95 = np.percentile(exposed_vals, 95)
    flattened = np.minimum(scores, max(p95, EXPOSED_PROB_FLOOR))
    return np.where(exposure_mask > 0, np.clip(flattened, EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING), 0.0)


def composite_prior_scores(hedge: bool = False) -> Dict[int, float]:
    """The base HER2 route for V1/V2/V3/V4: `composite_prior_static`
    (Phase 7 Task 0's 4-term composite: SASA hard-mask, trastuzumab/
    pertuzumab dilated footprints, background surface floor), clipped to
    [0.01, 0.95] for exposed residues, hard 0.0 for buried ones - covers
    all 624 residues, target-independent (this route is VHH-agnostic by
    construction). `hedge=True` additionally applies the p95 flatten.
    """
    prior = _prior_frame().set_index("residue_id").reindex(get_residue_ids())
    raw = prior["composite_prior_static"].to_numpy()
    exposure_mask = prior["exposure_mask"].fillna(0.0).to_numpy()
    scores = _clip_exposed(raw, exposure_mask)
    if hedge:
        scores = _flatten_hedged(scores, exposure_mask)
    return dict(zip(get_residue_ids(), scores.tolist()))


def fusion_scores(target_id: str) -> Dict[int, float]:
    """Variant 5: Phase 9's reasoned (checked-not-fit, and checked-losing)
    fusion formula - 0.50*composite_prior + 0.30*docking_A9_restrained +
    0.20*bin_to_footprint - computed fresh from frozen checkpoints/docking
    frequencies via `src.uncertainty.build_blind_routes` (no retraining),
    over the 581 full-length residues 1N8Z actually resolves. Residues
    outside that 581-set get 0.0 (this build's "outside our scored set"
    convention - see module docstring)."""
    from src.fusion import FUSION_WEIGHTS as _WEIGHTS

    receptor_ids, prior = unc.load_receptor_and_prior()
    routes = unc.build_blind_routes(receptor_ids, prior)[target_id]
    full_length_ids = [int(rid) + dock_module.PDB_AUTHOR_TO_P04626_OFFSET for rid in receptor_ids.tolist()]

    prior_by_id = prior.set_index("residue_id").reindex(full_length_ids)
    exposure_mask = prior_by_id["exposure_mask"].fillna(0.0).to_numpy()

    raw = sum(_WEIGHTS[name] * routes[name] for name in _WEIGHTS)
    raw = np.nan_to_num(raw, nan=0.0)
    scores_581 = _clip_exposed(raw, exposure_mask)

    valid_ids = set(get_residue_ids())
    scores = {rid: 0.0 for rid in valid_ids}
    for rid, val in zip(full_length_ids, scores_581.tolist()):
        # A handful of 1N8Z-resolved mature residues (603-607) offset past
        # 624 into the construct's His-tag-truncated tail (sepiq-g2b-closure
        # memory) - no template row exists for them; drop, don't add a key.
        if rid in valid_ids:
            scores[rid] = val
    return scores


def phase9_deployed_routing() -> Dict[str, str]:
    """V1's routing: Phase 9's deployed binary AND-of-two-top19-overlaps
    hedge (`reports/phase9/task2_routing.csv`, frozen)."""
    df = pd.read_csv(PHASE9_ROUTING_PATH)
    return dict(zip(df["target_id"], df["routing_decision"]))


def phase8b_current_routing() -> Dict[str, str]:
    """V3's routing: Phase 8B's continuous route_disagreement_score,
    median-split over the CURRENT frozen 8-target cohort
    (`reports/phase8b/route_disagreement.csv`, post-G2b recompute).

    NOTE: `reports/phase8b/README.md`'s own printed table
    (route_disagreement_score .2878/.2849/.2682 for ONU11/13/23) is STALE -
    it predates the G2b renumbering fix's downstream regeneration (see
    `sepiq-g2b-closure` memory: "Phase 8B's median-split routing-rank
    research finding softened from 3/3 to 2/3 correct"). This function
    reads the CSV (the actual frozen artifact) fresh and recomputes the
    median split from it, rather than reusing the README's or the
    `final_readiness_audit.md` section 3.4 table's now-superseded numbers.
    Not corrected here (out of this build's scope), but not silently
    perpetuated either - see `reports/submission_build/task3_variants.md`.
    """
    df = pd.read_csv(PHASE8B_DISAGREEMENT_PATH)
    median = df["route_disagreement_score"].median()
    df["routing_decision"] = np.where(df["route_disagreement_score"] >= median, "HEDGE", "TRUST")
    return dict(zip(df["target_id"], df["routing_decision"]))


def evidence_corrected_routing() -> Dict[str, str]:
    """V2: the readiness audit's direct competition-assay evidence
    (`reports/final_readiness_audit.md` S3) - TRUST the one clean,
    high-confidence covered-domain signal (ONU13, Domain IV), HEDGE the two
    that show direct evidence of failing to compete with either
    structurally-covered competitor (ONU23: Domain I/III evidence; ONU11:
    same pattern plus an independent organizer noise-flag). This is the
    audit's headline hedging correction versus what's actually deployed."""
    return {"ONU11": "HEDGE", "ONU13": "TRUST", "ONU23": "HEDGE"}


def no_hedge_routing() -> Dict[str, str]:
    """V4: fully sharp - every target TRUST, no flatten pass anywhere."""
    return {target_id: "TRUST" for target_id in TARGETS}


def build_variant_chain_a(variant: str, target_id: str) -> Dict[int, float]:
    """Chain-A `{residue_id: probability}` for one (variant, target) pair."""
    if variant == "v5_fusion":
        return fusion_scores(target_id)

    routing = {
        "v1_deployed": phase9_deployed_routing,
        "v2_evidence_corrected": evidence_corrected_routing,
        "v3_phase8b_routing": phase8b_current_routing,
        "v4_fully_sharp": no_hedge_routing,
    }[variant]()
    hedged = routing[target_id] == "HEDGE"
    return composite_prior_scores(hedge=hedged)
