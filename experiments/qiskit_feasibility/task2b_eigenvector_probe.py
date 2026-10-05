"""Phase 15E Task 2b: scrutinise the single Gate-2 near-miss.

Eigenvector centrality is the only centrality with a CORRECTLY-signed mean
epitope percentile on the 5 real HER2 poses (0.614, essentially matching
Composite Prior v1's 0.609) while simultaneously ANTI-correlating with v1
globally (Spearman -0.477) and failing the properly-powered n=235 external
set (percentile 0.416, 86/235 beating uniform).

Those three facts cannot all describe a real epitope signal, so this probes
which it is: a genuine Domain I/III-localised signal, or an artefact of where
eigenvector centrality happens to put its mass on this one structure.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.phase10_domain_coverage import domain_for_full_length_residue  # noqa: E402

from task2_classical_gate import (  # noqa: E402
    CATALOG_PATH,
    PRIOR_V1_PATH,
    catalog_epitopes,
    classical_centralities,
    score_case,
)

OUT_DIR = Path(__file__).resolve().parent


def main() -> int:
    payload = pickle.loads((OUT_DIR / "her2_contact_graph.pkl").read_bytes())
    g = payload["graphs"]["ca8"]
    node_ids = payload["node_ids"]
    cents = classical_centralities(g)
    prior = pd.read_parquet(PRIOR_V1_PATH).set_index("residue_id")

    eig = cents["eigenvector"]
    v1 = {rid: float(prior.loc[rid, "composite_prior_static"]) for rid in node_ids}

    # 1. per-pose breakdown, not just the mean over 5
    print("=== per-pose eigenvector vs v1 on the 5 real HER2 poses ===")
    rows = []
    for pose in catalog_epitopes():
        e = score_case(node_ids, pose["epitope"], eig)
        p = score_case(node_ids, pose["epitope"], v1)
        rows.append(
            {
                "external_id": pose["external_id"],
                "domains": pose["epitope_domains"],
                "n_epi": e["n_epitope"],
                "eig_pr_auc": e["pr_auc"],
                "eig_pctile": e["epitope_mean_pctile"],
                "v1_pr_auc": p["pr_auc"],
                "v1_pctile": p["epitope_mean_pctile"],
            }
        )
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    print(f"\neigenvector beats v1 on {(df.eig_pr_auc > df.v1_pr_auc).sum()}/{len(df)} poses")

    # 2. where does eigenvector mass actually sit, by domain?
    print("\n=== where the top-decile eigenvector mass sits (by HER2 domain) ===")
    vals = np.array([eig[r] for r in node_ids])
    doms = np.array([domain_for_full_length_residue(r) for r in node_ids])
    top = vals >= np.quantile(vals, 0.9)
    summary = []
    for dom in sorted(set(doms)):
        m = doms == dom
        summary.append(
            {
                "domain": dom,
                "n_residues": int(m.sum()),
                "mean_eigenvector": float(vals[m].mean()),
                "n_in_top_decile": int((m & top).sum()),
                "frac_of_top_decile": float((m & top).sum() / top.sum()),
                "mean_relative_sasa": float(
                    np.mean([float(prior.loc[r, "relative_sasa"]) for r in np.array(node_ids)[m]])
                ),
            }
        )
    print(pd.DataFrame(summary).round(4).to_string(index=False))

    # 3. is the top eigenvector decile buried? (the predicted mechanism)
    sasa = np.array([float(prior.loc[r, "relative_sasa"]) for r in node_ids])
    buried = sasa < 0.20  # src.priors.BURIED_RELATIVE_SASA_THRESHOLD
    print("\n=== burial of the top eigenvector decile ===")
    print(f"  all residues:             {buried.mean():.3f} buried (rASA < 0.20)")
    print(f"  top eigenvector decile:   {buried[top].mean():.3f} buried")
    print(f"  bottom eigenvector decile:{buried[vals <= np.quantile(vals, 0.1)].mean():.3f} buried")

    # 4. the decisive check: do the 5 poses' epitopes simply sit in the same
    #    region eigenvector mass happens to occupy, or is the ranking real?
    all_epi = set().union(*[p["epitope"] for p in catalog_epitopes()])
    epi_mask = np.array([r in all_epi for r in node_ids])
    print("\n=== union of all 5 real HER2 epitopes (n=%d residues on graph) ===" % epi_mask.sum())
    print(f"  mean eigenvector, epitope residues:     {vals[epi_mask].mean():.4f}")
    print(f"  mean eigenvector, non-epitope residues: {vals[~epi_mask].mean():.4f}")
    print(f"  mean rASA, epitope residues:            {sasa[epi_mask].mean():.4f}")
    print(f"  mean rASA, non-epitope residues:        {sasa[~epi_mask].mean():.4f}")

    df.to_csv(OUT_DIR / "task2b_eigenvector_per_pose.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT_DIR / "task2b_eigenvector_by_domain.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
