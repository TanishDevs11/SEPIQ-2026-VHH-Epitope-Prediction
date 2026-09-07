"""Phase 13 (post-Phase-9 extension, E13): re-run full evaluation on
Composite Prior v2 (Phase 12), and make the DO-NO-HARM go/no-go call.

Two evaluations, per the extension's own success criterion (n=232/235
external set PRIMARY; the 3-5 real HER2 cases qualitative only, never the
bar):

1. **Primary: does BLENDING the four Phase 12 terms the way Composite
   Prior v2 does actually help**, on the properly-powered Phase 7 external
   corpus (n=234)? Composite Prior v2 itself cannot be scored directly on
   this corpus (its base term, `composite_prior_static`, is HER2-specific -
   other antigens have no trastuzumab/pertuzumab footprint concept), so
   this evaluates the part of v2's recipe that IS generic: the weighted
   blend of accessibility + protrusion + nb_epitope_propensity (+
   camelid_divergence where available), using the SAME relative weights
   Composite Prior v2 uses, renormalized to exclude the HER2-only term.
   Compared against the single best individual term and a naive unweighted
   average - if the blend does not beat the best solo term, blending adds
   complexity without adding value, an honest possible outcome.

2. **Qualitative: per-case PR-AUC, v1 vs v2, on Phase 10's 5 real HER2
   poses.** Never the deciding signal (n=5, not statistically powered),
   but Phase 9's own established methodology ("mean PR-AUC across cases,
   never beaten on any single case") is reused here rather than a pooled-
   residue metric, because that is the metric this project's actual
   go/no-go calls have always been made on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score

from src.phase12_improved_prior import (
    build_corpus,
    load_corpus_cases,
    pr_auc_for_term,
    propensity_table,
    per_case_residue_counts,
)
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "reports" / "phase13_reevaluation"
PRIOR_V2_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior_v2.parquet"
CATALOG_PATH = REPO_ROOT / "reports" / "phase10_domain_coverage" / "her2_epitope_catalog.csv"

# Same relative weights Composite Prior v2 uses (reports/phase12_improved_prior/
# composite_prior_v2_summary.md), renormalized to exclude the HER2-only
# composite_prior_static term (0.5) so they sum to 1 over the 3 always-generic terms.
GENERIC_TERM_WEIGHTS = {
    "accessibility": 0.183 / 0.5,
    "protrusion": 0.176 / 0.5,
    "nb_epitope_propensity": 0.106 / 0.5,
}


def _minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-12:
        return values * 0.0
    return (values - lo) / (hi - lo)


def blended_score_for_case(case: dict, table: Dict[str, float]) -> Dict[int, float]:
    ids = case["resolved_ids"]
    acc = np.array([case["relative_sasa"].get(rid, 0.0) for rid in ids])
    prot = np.array([case["protrusion"].get(rid, 0.0) for rid in ids])
    prop = np.array([table.get(case["res_types"][rid], 0.0) for rid in ids])
    blended = (
        GENERIC_TERM_WEIGHTS["accessibility"] * _minmax(acc)
        + GENERIC_TERM_WEIGHTS["protrusion"] * _minmax(prot)
        + GENERIC_TERM_WEIGHTS["nb_epitope_propensity"] * _minmax(prop)
    )
    naive_avg = (_minmax(acc) + _minmax(prot) + _minmax(prop)) / 3.0
    return dict(zip(ids, blended)), dict(zip(ids, naive_avg))


def run_blend_validation(corpus: List[dict]) -> pd.DataFrame:
    per_case_counts = {c["pdb4"]: per_case_residue_counts(c) for c in corpus}
    global_epitope, global_total = Counter(), Counter()
    for e, t in per_case_counts.values():
        global_epitope.update(e)
        global_total.update(t)

    rows = []
    for case in corpus:
        pdb4 = case["pdb4"]
        e_i, t_i = per_case_counts[pdb4]
        loo_epitope, loo_total = global_epitope.copy(), global_total.copy()
        loo_epitope.subtract(e_i)
        loo_total.subtract(t_i)
        loo_table = propensity_table(loo_epitope, loo_total)

        blended_scores, naive_scores = blended_score_for_case(case, loo_table)
        best_solo = pr_auc_for_term(case, case["relative_sasa"])  # accessibility, the strongest solo term (Phase 12)

        rows.append(
            {
                "pdb4": pdb4,
                "n_resolved": len(case["resolved_ids"]),
                "n_true_epitope": len(case["true_epitope"]),
                "pr_auc_blended": pr_auc_for_term(case, blended_scores),
                "pr_auc_naive_average": pr_auc_for_term(case, naive_scores),
                "pr_auc_best_solo_term": best_solo,
            }
        )
    return pd.DataFrame(rows)


def sign_test(a: pd.Series, b: pd.Series) -> dict:
    mask = a.notna() & b.notna()
    delta = (a - b)[mask]
    n_pos = int((delta > 0).sum())
    n_neg = int((delta < 0).sum())
    n_total = n_pos + n_neg
    p = binomtest(n_pos, n_total, 0.5).pvalue if n_total > 0 else float("nan")
    return {"n": int(mask.sum()), "n_pos": n_pos, "n_neg": n_neg, "mean_delta": float(delta.mean()), "p_value": p}


def run_her2_case_comparison() -> pd.DataFrame:
    v2 = pd.read_parquet(PRIOR_V2_PATH)
    cat = pd.read_csv(CATALOG_PATH)
    rows = []
    for _, row in cat.iterrows():
        residues = {int(x) for x in row["true_epitope_full_length_residues"].strip("[]").split(",") if x.strip()}
        y_true = v2["residue_id"].isin(residues).astype(int).values
        if y_true.sum() == 0:
            continue
        auc_v1 = average_precision_score(y_true, v2["composite_prior_static"].values)
        auc_v2 = average_precision_score(y_true, v2["composite_prior_v2"].values)
        rows.append(
            {
                "external_id": row["external_id"],
                "pdb4": row["pdb4"],
                "n_epitope": len(residues),
                "pr_auc_v1_composite_prior_static": auc_v1,
                "pr_auc_v2_composite_prior_v2": auc_v2,
                "delta": auc_v2 - auc_v1,
            }
        )
    return pd.DataFrame(rows)


def write_markdown(blend_df: pd.DataFrame, blend_vs_solo: dict, blend_vs_naive: dict, her2_df: pd.DataFrame) -> None:
    lines = [
        "# Phase 13 (E13): re-evaluation of Composite Prior v2",
        "",
        "## 1. Primary: does the v2 blending recipe help, on the n=234 external corpus?",
        "",
        "The generic (HER2-independent) part of Composite Prior v2's recipe -",
        "accessibility + protrusion + nb_epitope_propensity, weighted exactly as",
        "in v2 (renormalized to exclude the HER2-only `composite_prior_static`",
        "term) - vs. the single best individual term (accessibility) and a naive",
        "unweighted average of the same three terms. Paired per-structure sign test.",
        "",
        "| comparison | n | mean delta | n favoring blend | n favoring other | p-value |",
        "|---|---:|---:|---:|---:|---:|",
        f"| blend vs. best solo term (accessibility) | {blend_vs_solo['n']} | {blend_vs_solo['mean_delta']:+.4f} | "
        f"{blend_vs_solo['n_pos']} | {blend_vs_solo['n_neg']} | {blend_vs_solo['p_value']:.3e} |",
        f"| blend vs. naive unweighted average | {blend_vs_naive['n']} | {blend_vs_naive['mean_delta']:+.4f} | "
        f"{blend_vs_naive['n_pos']} | {blend_vs_naive['n_neg']} | {blend_vs_naive['p_value']:.3e} |",
        "",
        f"Mean PR-AUC: blended={blend_df['pr_auc_blended'].mean():.4f}, "
        f"best solo (accessibility)={blend_df['pr_auc_best_solo_term'].mean():.4f}, "
        f"naive average={blend_df['pr_auc_naive_average'].mean():.4f}.",
        "",
        "## 2. Qualitative: per-case PR-AUC, v1 vs. v2, on Phase 10's 5 real HER2 poses",
        "",
        "Never the deciding signal (n=5, not statistically powered) - but scored",
        "per-case (Phase 9's own established methodology: mean PR-AUC across",
        "cases, never beaten on any single case) rather than pooled-residue,",
        "because that is the metric this project's actual go/no-go calls have",
        "always used.",
        "",
        "| VHH | PDB | n epitope | PR-AUC v1 (composite_prior_static) | PR-AUC v2 (composite_prior_v2) | delta |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in her2_df.iterrows():
        lines.append(
            f"| {row['external_id']} | {row['pdb4']} | {row['n_epitope']} | "
            f"{row['pr_auc_v1_composite_prior_static']:.4f} | {row['pr_auc_v2_composite_prior_v2']:.4f} | {row['delta']:+.4f} |"
        )
    lines += [
        "",
        f"Mean PR-AUC v1: {her2_df['pr_auc_v1_composite_prior_static'].mean():.4f}, "
        f"mean PR-AUC v2: {her2_df['pr_auc_v2_composite_prior_v2'].mean():.4f}. "
        f"v2 wins on {(her2_df['delta']>0).sum()}/{len(her2_df)} cases.",
        "",
    ]
    (RESULTS_DIR / "reevaluation_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    blend_df.to_csv(RESULTS_DIR / "blend_validation_results.csv", index=False)
    her2_df.to_csv(RESULTS_DIR / "her2_case_comparison.csv", index=False)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.phase13_reevaluation")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading corpus and running blend validation on n=234...")
    corpus = build_corpus(load_corpus_cases())
    blend_df = run_blend_validation(corpus)
    blend_vs_solo = sign_test(blend_df["pr_auc_blended"], blend_df["pr_auc_best_solo_term"])
    blend_vs_naive = sign_test(blend_df["pr_auc_blended"], blend_df["pr_auc_naive_average"])
    print("blend vs solo:", blend_vs_solo)
    print("blend vs naive avg:", blend_vs_naive)

    print("Scoring 5 real HER2 poses, v1 vs v2...")
    her2_df = run_her2_case_comparison()
    print(her2_df.to_string(index=False))

    write_markdown(blend_df, blend_vs_solo, blend_vs_naive, her2_df)
    print(f"\nWrote reports to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
