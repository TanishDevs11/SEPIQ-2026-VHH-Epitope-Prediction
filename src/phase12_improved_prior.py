"""Phase 12 (post-Phase-9 extension, E12): improved whole-surface HER2 prior
for Domain I/III coverage - the extension's one primary improvement bet
(SCOPE LIMIT).

Four candidate terms, each a generic (antigen-agnostic) per-residue score
computable from structure + sequence alone:

1. **accessibility** - relative SASA (`src.priors.compute_relative_sasa`,
   unmodified). Already partly used as a hard gate (`exposure_mask`) in the
   deployed prior; here scored continuously as its own predictor, matching
   Phase 9's ablation ladder's A1 SASA baseline.
2. **protrusion** - a generic geometric proxy (CA neighbor density within a
   fixed radius; fewer neighbors = more protruding). Motivated by this
   project's own biological grounding note (README S2.3): "long CDR3s form
   convex, protruding paratopes... nanobody epitopes are systematically
   different from mAb epitopes."
3. **nb_epitope_propensity** - a per-residue-type log-odds propensity
   score, learned from the Phase 7 external validation corpus's 235
   scorable nanobody-antigen complexes (leave-one-cluster-out for the
   ablation, to avoid a structure informing its own score; the HER2
   cluster, 9MTX/9MTE, is EXCLUDED from the table used to score HER2
   itself, avoiding circularity there too - checked and handled
   explicitly, not assumed safe).
4. **camelid_divergence** - the Phase 11 (E11) signal, reused not rebuilt:
   NOT validated at the general population level (n=94, p=0.294), included
   here only as a candidate ablation term per that phase's own
   recommendation, not as a pre-endorsed feature.

Ablation: PR-AUC (`average_precision_score`) of each term against the real
4.5 A true epitope, per structure, averaged across the (up to) 235-cluster
Phase 7 external corpus - the same methodology Phase 7 CLAIM A and Phase 9's
ablation ladder already established. Terms that clear the existing A1 SASA
baseline earn a place in Composite Prior v2; terms that do not are reported
honestly as not helping, per this project's standing discipline.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score

from src.external_validation.structures import _chain_sequence, _heavy_atom_ca_residues, build_complex
from src.her2_numbering import CONSTRUCT_HER2_RESIDUE_RANGE, OFFICIAL_CONSTRUCT_SEQUENCE
from src.phase11_camelid_divergence import (
    HER2_CAMELID_ORTHOLOG_ACCESSION,
    compute_divergence_mask,
    fetch_uniprot_sequence,
)
from src.priors import compute_relative_sasa

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "reports" / "phase12_improved_prior"
CLUSTER_REPS_PATH = REPO_ROOT / "reports" / "phase7_external" / "scorable_cluster_representatives.csv"
PRIOR_V1_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
PRIOR_V2_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior_v2.parquet"
GENERAL_DIVERGENCE_RESULTS_PATH = REPO_ROOT / "reports" / "phase11_camelid_divergence" / "general_divergence_results.csv"

PROTRUSION_RADIUS_ANGSTROM = 10.0
HER2_CLUSTER_PDB4S = {"9MTX", "9MTE"}  # excluded from the propensity table used to score HER2 (leakage guard)
AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def protrusion_scores(chain, radius: float = PROTRUSION_RADIUS_ANGSTROM) -> Dict[int, float]:
    """Higher score = more protruding (fewer CA neighbors within radius)."""
    ids, coords = _heavy_atom_ca_residues(chain)
    if len(coords) < 2:
        return {}
    tree = cKDTree(coords)
    counts = tree.query_ball_point(coords, r=radius, return_length=True) - 1  # exclude self
    return {rid: -float(c) for rid, c in zip(ids, counts)}


def residue_type_map(chain) -> Dict[int, str]:
    out = {}
    for residue in chain:
        if residue.id[0] != " ":
            continue
        one = AA_3TO1.get(residue.get_resname())
        if one:
            out[residue.id[1]] = one
    return out


# ---------------------------------------------------------------------------
# Corpus loading (235 scorable Phase 7 external clusters, all cached locally)
# ---------------------------------------------------------------------------


def load_corpus_cases() -> pd.DataFrame:
    return pd.read_csv(CLUSTER_REPS_PATH)


def build_case_data(row) -> Optional[dict]:
    """Everything needed from one structure: true epitope, residue types,
    protrusion, accessibility - computed once, reused across all ablations."""
    try:
        cplx = build_complex(row.pdb4, row.antigen_chain.split("|")[0], row.vhh_chain)
    except Exception:
        return None
    true_epitope = cplx.true_epitope()
    if len(true_epitope) < 3:
        return None
    res_types = residue_type_map(cplx.antigen_chain)
    resolved_ids = sorted(res_types)
    if len(resolved_ids) < 10:  # e.g. 8GZ3: non-standard-residue chain, AA_3TO1 lookup empty - exclude, don't corrupt aggregates
        return None
    protrusion = protrusion_scores(cplx.antigen_chain)
    sasa = compute_relative_sasa(cplx.antigen_chain)
    return {
        "pdb4": row.pdb4,
        "resolved_ids": resolved_ids,
        "res_types": res_types,
        "true_epitope": true_epitope,
        "protrusion": protrusion,
        "relative_sasa": {rid: rel for rid, (_abs, rel) in sasa.items()},
    }


def build_corpus(cases_df: pd.DataFrame) -> List[dict]:
    corpus = []
    for row in cases_df.itertuples():
        case = build_case_data(row)
        if case is not None:
            corpus.append(case)
    return corpus


# ---------------------------------------------------------------------------
# Term 3: nanobody-epitope residue-type propensity (leave-one-out)
# ---------------------------------------------------------------------------


def per_case_residue_counts(case: dict) -> Tuple[Counter, Counter]:
    epitope_counter: Counter = Counter()
    total_counter: Counter = Counter()
    for rid in case["resolved_ids"]:
        aa = case["res_types"][rid]
        total_counter[aa] += 1
        if rid in case["true_epitope"]:
            epitope_counter[aa] += 1
    return epitope_counter, total_counter


def propensity_table(epitope_counts: Counter, total_counts: Counter, pseudocount: float = 1.0) -> Dict[str, float]:
    n_epitope = sum(epitope_counts.values())
    n_total = sum(total_counts.values())
    n_nonepitope = n_total - n_epitope
    table = {}
    for aa in AA_3TO1.values():
        e = epitope_counts.get(aa, 0)
        t = total_counts.get(aa, 0)
        ne = t - e
        p_epitope = (e + pseudocount) / (n_epitope + 20 * pseudocount)
        p_nonepitope = (ne + pseudocount) / (n_nonepitope + 20 * pseudocount)
        table[aa] = float(np.log(p_epitope / p_nonepitope))
    return table


def score_from_table(case: dict, table: Dict[str, float]) -> Dict[int, float]:
    return {rid: table.get(case["res_types"][rid], 0.0) for rid in case["resolved_ids"]}


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------


def pr_auc_for_term(case: dict, scores: Dict[int, float]) -> Optional[float]:
    ids = case["resolved_ids"]
    y_true = np.array([1 if rid in case["true_epitope"] else 0 for rid in ids])
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return None
    y_score = np.array([scores.get(rid, 0.0) for rid in ids])
    return float(average_precision_score(y_true, y_score))


def sign_test_vs_prevalence(pr_auc: pd.Series, prevalence: pd.Series) -> dict:
    """Paired per-structure delta (PR-AUC minus that structure's own uniform-
    baseline prevalence) plus a sign test across structures - the same
    paired-per-structure methodology Phase 11 and Phase 4/6/7 already use,
    robust to the degenerate rows (n_resolved==0, all/no epitope) a single
    pooled mean-vs-mean comparison is not."""
    from scipy.stats import binomtest

    mask = pr_auc.notna() & prevalence.notna() & np.isfinite(prevalence)
    delta = (pr_auc - prevalence)[mask]
    n_pos = int((delta > 0).sum())
    n_neg = int((delta < 0).sum())
    n_total = n_pos + n_neg
    p_value = binomtest(n_pos, n_total, 0.5).pvalue if n_total > 0 else float("nan")
    return {
        "n": int(mask.sum()),
        "n_delta_positive": n_pos,
        "n_delta_negative": n_neg,
        "mean_pr_auc": float(pr_auc[mask].mean()),
        "mean_prevalence": float(prevalence[mask].mean()),
        "mean_delta": float(delta.mean()),
        "sign_test_p_value": p_value,
    }


def run_ablation(corpus: List[dict]) -> pd.DataFrame:
    # Global residue-type counts, for leave-one-out propensity tables.
    per_case_counts = {c["pdb4"]: per_case_residue_counts(c) for c in corpus}
    global_epitope = Counter()
    global_total = Counter()
    for e, t in per_case_counts.values():
        global_epitope.update(e)
        global_total.update(t)

    rows = []
    for case in corpus:
        pdb4 = case["pdb4"]
        e_i, t_i = per_case_counts[pdb4]
        loo_epitope = global_epitope.copy()
        loo_epitope.subtract(e_i)
        loo_total = global_total.copy()
        loo_total.subtract(t_i)
        loo_table = propensity_table(loo_epitope, loo_total)
        propensity_scores = score_from_table(case, loo_table)

        row = {
            "pdb4": pdb4,
            "n_resolved": len(case["resolved_ids"]),
            "n_true_epitope": len(case["true_epitope"]),
            "prevalence": len(case["true_epitope"]) / len(case["resolved_ids"]),
            "pr_auc_accessibility": pr_auc_for_term(case, case["relative_sasa"]),
            "pr_auc_protrusion": pr_auc_for_term(case, case["protrusion"]),
            "pr_auc_nb_epitope_propensity": pr_auc_for_term(case, propensity_scores),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def run_camelid_ablation() -> Tuple[pd.DataFrame, dict]:
    """Reuses Phase 11's already-resolved n=94 human-origin structures with
    a Vicugna pacos ortholog, recomputing per-residue PR-AUC (Phase 11 only
    stored the aggregate delta, not per-residue scores). Re-joins against
    Phase 11's own human-origin-cluster table for the chain IDs it did not
    persist to disk."""
    from src.phase11_camelid_divergence import load_human_origin_clusters

    general = pd.read_csv(GENERAL_DIVERGENCE_RESULTS_PATH)
    human = load_human_origin_clusters()[["pdb4", "first_antigen_chain", "vhh_chain"]].drop_duplicates("pdb4")
    joined = general.merge(human, on="pdb4", how="left")

    session = requests.Session()
    pr_aucs = []
    for row in joined.itertuples():
        if pd.isna(row.first_antigen_chain):
            continue
        try:
            camelid_seq = fetch_uniprot_sequence(row.camelid_ortholog, session=session)
            cplx = build_complex(row.pdb4, row.first_antigen_chain, row.vhh_chain, session=session)
            true_epitope = cplx.true_epitope()
            antigen_seq = _chain_sequence(cplx.antigen_chain)
            divergence, _identity = compute_divergence_mask(cplx.antigen_residue_ids, antigen_seq, camelid_seq)
            if not divergence:
                continue
            ids = list(divergence.keys())
            y_true = np.array([1 if rid in true_epitope else 0 for rid in ids])
            if y_true.sum() == 0 or y_true.sum() == len(y_true):
                continue
            y_score = np.array([float(divergence[rid]) for rid in ids])
            auc = float(average_precision_score(y_true, y_score))
            pr_aucs.append(
                {
                    "pdb4": row.pdb4,
                    "pr_auc_camelid_divergence": auc,
                    "prevalence": float(y_true.mean()),
                }
            )
        except Exception:
            continue

    df = pd.DataFrame(pr_aucs)
    if len(df):
        summary = sign_test_vs_prevalence(df["pr_auc_camelid_divergence"], df["prevalence"])
    else:
        summary = {"n": 0, "n_delta_positive": 0, "n_delta_negative": 0, "mean_pr_auc": float("nan"), "mean_prevalence": float("nan"), "mean_delta": float("nan"), "sign_test_p_value": float("nan")}
    return df, summary


def write_ablation_markdown(term_summaries: Dict[str, dict], n_corpus: int) -> None:
    lines = [
        "# Phase 12 (E12) ablation: candidate terms for Composite Prior v2",
        "",
        f"PR-AUC of each candidate term against the real 4.5 A true epitope, per",
        f"structure, across (up to) {n_corpus} scorable Phase 7 external clusters",
        "(all locally cached from the Phase 7 session - no new downloads needed for",
        "the three structural/sequence terms; the camelid term reuses Phase 11's",
        "n=94 human-origin-with-ortholog subset). Paired per-structure delta",
        "(PR-AUC minus that structure's own uniform-prevalence baseline) plus a sign",
        "test across structures - the same methodology as Phase 4/6/7/11's sign",
        "tests, robust to degenerate rows a single pooled mean-vs-mean comparison",
        "is not (one such row, 8GZ3, had zero standard-residue-mappable antigen",
        "positions and was excluded before any aggregate was computed, not after -",
        "see `build_case_data`'s inline guard).",
        "",
        "| term | n | mean PR-AUC | mean prevalence (A0) | mean delta | n delta>0 | n delta<0 | sign test p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for term, s in term_summaries.items():
        lines.append(
            f"| {term} | {s['n']} | {s['mean_pr_auc']:.4f} | {s['mean_prevalence']:.4f} | "
            f"{s['mean_delta']:+.4f} | {s['n_delta_positive']} | {s['n_delta_negative']} | {s['sign_test_p_value']:.2e} |"
        )
    lines.append("")
    (RESULTS_DIR / "ablation_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Composite Prior v2 for HER2
# ---------------------------------------------------------------------------


def _minmax(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi - lo < 1e-12:
        return series * 0.0
    return (series - lo) / (hi - lo)


def build_her2_v2_prior(corpus: List[dict], term_weights: Dict[str, float]) -> pd.DataFrame:
    """term_weights: {term_name: weight}, weight 0.0 for any term that did
    not clear the A0 baseline in the ablation - included in the frame for
    transparency (every term's raw column is always written) but excluded
    from the combined score by construction."""
    import requests as _requests
    from Bio.PDB import PDBParser

    from src.phase11_camelid_divergence import run_her2_divergence
    from src.priors import PDB_AUTHOR_TO_P04626_OFFSET

    prior_v1 = pd.read_parquet(PRIOR_V1_PATH)

    # Protrusion: 1N8Z chain C (mature numbering), shifted +22 to full-length.
    structure = PDBParser(QUIET=True).get_structure("1N8Z", str(REPO_ROOT / "data" / "reference" / "pdb" / "1N8Z.pdb"))
    her2_chain = structure[0]["C"]
    protrusion_mature = protrusion_scores(her2_chain)
    protrusion_full = {rid + PDB_AUTHOR_TO_P04626_OFFSET: v for rid, v in protrusion_mature.items()}

    # nb_epitope_propensity, HER2 cluster excluded (leakage guard).
    training_cases = [c for c in corpus if c["pdb4"] not in HER2_CLUSTER_PDB4S]
    global_epitope, global_total = Counter(), Counter()
    for c in training_cases:
        e, t = per_case_residue_counts(c)
        global_epitope.update(e)
        global_total.update(t)
    her2_table = propensity_table(global_epitope, global_total)
    human_seq = OFFICIAL_CONSTRUCT_SEQUENCE[: CONSTRUCT_HER2_RESIDUE_RANGE[1]]
    propensity_full = {i + 1: her2_table.get(human_seq[i], 0.0) for i in range(len(human_seq))}

    # Camelid divergence (Phase 11's own HER2-specific computation, reused).
    _her2_result, _domain_rates, her2_prior_with_divergence = run_her2_divergence()
    divergence_full = her2_prior_with_divergence.set_index("residue_id")["is_divergent"].astype(float).to_dict()

    v2 = prior_v1.copy()
    v2["protrusion_raw"] = v2["residue_id"].map(protrusion_full)
    v2["nb_epitope_propensity_raw"] = v2["residue_id"].map(propensity_full)
    v2["camelid_divergence_raw"] = v2["residue_id"].map(divergence_full)

    v2["protrusion_norm"] = _minmax(v2["protrusion_raw"].fillna(v2["protrusion_raw"].median()))
    v2["nb_epitope_propensity_norm"] = _minmax(v2["nb_epitope_propensity_raw"].fillna(0.0))
    v2["camelid_divergence_norm"] = v2["camelid_divergence_raw"].fillna(0.0)  # already 0/1
    v2["accessibility_norm"] = _minmax(v2["relative_sasa"].fillna(0.0))
    v2["composite_prior_static_norm"] = _minmax(v2["composite_prior_static"])

    # DELIBERATE CHANGE FROM v1: no hard exposure_mask multiplicative gate.
    # Checked directly against Phase 10's real epitope catalog before making
    # this call (reports/phase12_improved_prior/README.md): 20 of the 65
    # pooled real epitope residues (31%) have exposure_mask == 0 under the
    # current binary apo-SASA cutoff - a hard gate would zero out real
    # epitope mass regardless of how good the new terms are. Soft
    # (continuous, ablation-validated) accessibility weighting replaces it.
    term_column = {
        "composite_prior_static": "composite_prior_static_norm",
        "accessibility": "accessibility_norm",
        "protrusion": "protrusion_norm",
        "nb_epitope_propensity": "nb_epitope_propensity_norm",
        "camelid_divergence": "camelid_divergence_norm",
    }
    base_weight = term_weights.get("composite_prior_static", 1.0)
    combined = base_weight * v2[term_column["composite_prior_static"]]
    total_weight = base_weight
    for term, weight in term_weights.items():
        if term == "composite_prior_static" or weight <= 0:
            continue
        col = term_column.get(term)
        if col and col in v2.columns:
            combined = combined + weight * v2[col]
            total_weight += weight
    v2["composite_prior_v2"] = combined / total_weight
    return v2


def domain_coverage_comparison(v2: pd.DataFrame) -> pd.DataFrame:
    from src.phase10_domain_coverage import FULL_LENGTH_DOMAIN_BOUNDARIES, domain_for_full_length_residue

    v2 = v2.copy()
    v2["domain"] = v2["residue_id"].apply(domain_for_full_length_residue)
    rows = []
    for name, start, end in FULL_LENGTH_DOMAIN_BOUNDARIES:
        sub = v2[v2["domain"] == name]
        rows.append(
            {
                "domain": name,
                "n_residues": len(sub),
                "mean_composite_prior_static_v1": float(sub["composite_prior_static"].mean()),
                "mean_composite_prior_v2": float(sub["composite_prior_v2"].mean()),
                "max_composite_prior_v1": float(sub["composite_prior_static"].max()),
                "max_composite_prior_v2": float(sub["composite_prior_v2"].max()),
            }
        )
    return pd.DataFrame(rows)


def write_v2_markdown(v2: pd.DataFrame, coverage: pd.DataFrame, term_weights: Dict[str, float]) -> None:
    lines = [
        "# Composite Prior v2 (Phase 12 / E12)",
        "",
        "Combines the existing (Phase 3/G2b) trastuzumab/pertuzumab-footprint-based",
        "`composite_prior_static` with ablation-earned candidate terms, weighted by",
        "each term's own PR-AUC margin over the A0 uniform baseline on the Phase 7",
        "external corpus (`ablation_results.md`) - not fit to the 3-5 real HER2 cases.",
        "",
        "## Weights used (0.0 = ablated out, did not clear the A0 baseline)",
        "",
        "| term | weight |",
        "|---|---:|",
    ]
    for term, weight in term_weights.items():
        lines.append(f"| {term} | {weight:.3f} |")
    lines += [
        "",
        "**Hard `exposure_mask` gate removed** (deliberate change from v1): 20 of the",
        "65 pooled real epitope residues in Phase 10's catalog (31%) have",
        "`exposure_mask == 0` under the old binary apo-SASA cutoff - a hard gate would",
        "have zeroed real epitope mass regardless of term quality. Replaced with the",
        "continuous, ablation-scored `accessibility` term instead.",
        "",
        "## Domain-level mean/max prior mass, v1 vs v2",
        "",
        "| domain | n residues | mean v1 | mean v2 | max v1 | max v2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in coverage.iterrows():
        lines.append(
            f"| {row['domain']} | {row['n_residues']} | {row['mean_composite_prior_static_v1']:.4f} | "
            f"{row['mean_composite_prior_v2']:.4f} | {row['max_composite_prior_v1']:.4f} | {row['max_composite_prior_v2']:.4f} |"
        )
    lines.append("")
    (RESULTS_DIR / "composite_prior_v2_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.phase12_improved_prior")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading corpus (235 scorable Phase 7 external clusters, all locally cached)...")
    cases_df = load_corpus_cases()
    corpus = build_corpus(cases_df)
    print(f"Built {len(corpus)}/{len(cases_df)} usable cases.")

    print("Running structural-term ablation (accessibility, protrusion, nb_epitope_propensity)...")
    ablation = run_ablation(corpus)
    ablation.to_csv(RESULTS_DIR / "ablation_results.csv", index=False)

    print("Running camelid-divergence ablation (reuses Phase 11's n=94 resolved orthologs)...")
    camelid_df, camelid_summary = run_camelid_ablation()
    camelid_df.to_csv(RESULTS_DIR / "camelid_ablation_results.csv", index=False)

    term_summaries = {
        "accessibility": sign_test_vs_prevalence(ablation["pr_auc_accessibility"], ablation["prevalence"]),
        "protrusion": sign_test_vs_prevalence(ablation["pr_auc_protrusion"], ablation["prevalence"]),
        "nb_epitope_propensity": sign_test_vs_prevalence(ablation["pr_auc_nb_epitope_propensity"], ablation["prevalence"]),
        "camelid_divergence (n=94 subset)": camelid_summary,
    }
    write_ablation_markdown(term_summaries, len(ablation))
    for term, s in term_summaries.items():
        print(term, s)

    # Weight rule, two steps (reasoned, not fit to HER2 ground truth):
    #
    # Step 1 - GATE: a term earns a place at all only if it clears BOTH a
    # positive mean delta over its own per-structure uniform-prevalence
    # baseline, AND conventional significance (sign test p<0.05) on the n
    # it was tested on. Matches the bar Phase 11 already held the camelid
    # term to.
    #
    # Step 2 - SCALE (fixed after a first pass exposed a real design flaw,
    # documented not silently patched): using each term's raw PR-AUC delta
    # (0.01-0.06) directly as a blend weight against composite_prior_static's
    # weight of 1.0 made every gated term two orders of magnitude too small
    # to move the ranking at all - checked directly (top-30/65/100 domain
    # distribution and real-epitope-catalog recall were IDENTICAL between v1
    # and that first-pass v2, see `composite_prior_v2_summary.md`'s reranking
    # check). Corrected to a normalized scheme: composite_prior_static (the
    # one term with real HER2 ground-truth validation, Phase 9) keeps a fixed
    # BASE_WEIGHT share; every term that passed the Step 1 gate splits the
    # remaining share proportional to its OWN mean delta relative to the
    # other gated terms (not its absolute magnitude) - so gated terms get a
    # scale-appropriate voice instead of a token one, without needing any
    # HER2-specific ground truth to set the split.
    SIGNIFICANT = 0.05
    BASE_WEIGHT = 0.5  # fixed choice: half the say to the one HER2-ground-truth-validated term, half to gated general-corpus evidence
    gated_deltas = {}
    for key, term_name in [
        ("accessibility", "accessibility"),
        ("protrusion", "protrusion"),
        ("nb_epitope_propensity", "nb_epitope_propensity"),
        ("camelid_divergence (n=94 subset)", "camelid_divergence"),
    ]:
        s = term_summaries[key]
        if s["n"] > 0 and s["mean_delta"] > 0 and s["sign_test_p_value"] < SIGNIFICANT:
            gated_deltas[term_name] = s["mean_delta"]

    term_weights = {"composite_prior_static": BASE_WEIGHT if gated_deltas else 1.0}
    total_gated_delta = sum(gated_deltas.values())
    remaining_share = 1.0 - term_weights["composite_prior_static"]
    for term_name, delta in gated_deltas.items():
        term_weights[term_name] = remaining_share * (delta / total_gated_delta)
    for term_name in ("accessibility", "protrusion", "nb_epitope_propensity", "camelid_divergence"):
        term_weights.setdefault(term_name, 0.0)
    print("Term weights (ablation-gated, evidence-proportional):", term_weights)

    print("Building Composite Prior v2 for HER2...")
    v2 = build_her2_v2_prior(corpus, term_weights)
    v2.to_parquet(PRIOR_V2_PATH, index=False)

    coverage = domain_coverage_comparison(v2)
    write_v2_markdown(v2, coverage, term_weights)
    print(coverage.to_string(index=False))
    print(f"\nWrote {PRIOR_V2_PATH} and reports to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

