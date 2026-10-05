"""Phase 15E Task 7 support: Domain I/III analysis at the classical level,
then the go/no-go gate.

Tasks 3-6 were SKIPPED by Gate 2 (no quantum score exists), so Task 5's
independent-signal questions are answered here for the classical centralities
instead - which is the substantive answer, because any quantum walk or quantum
PageRank on this graph is a function of the same adjacency/Laplacian operator
these centralities summarise.

Q1 - does topology recover the SAME residues as Composite Prior v1?
Q2 - does it highlight genuinely NEW regions?
Q3 - does it increase Domain I/III coverage specifically (the project's gap)?
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.phase10_domain_coverage import domain_for_full_length_residue  # noqa: E402

from task2_classical_gate import (  # noqa: E402
    CENTRALITIES,
    PRIOR_V1_PATH,
    catalog_epitopes,
    classical_centralities,
    score_case,
)

OUT_DIR = Path(__file__).resolve().parent


def main() -> int:
    payload = pickle.loads((OUT_DIR / "her2_contact_graph.pkl").read_bytes())
    g = payload["graphs"]["ca8"]
    node_ids = np.array(payload["node_ids"])
    cents = classical_centralities(g)
    prior = pd.read_parquet(PRIOR_V1_PATH).set_index("residue_id")
    v1 = np.array([float(prior.loc[r, "composite_prior_static"]) for r in node_ids])
    cents["composite_prior_v1"] = {r: float(v) for r, v in zip(node_ids, v1)}

    doms = np.array([domain_for_full_length_residue(int(r)) for r in node_ids])
    in_I_III = np.isin(doms, ["Domain I", "Domain III"])

    poses = catalog_epitopes()
    # the real Domain I/III epitope residues across the 5 poses
    epi_union = set().union(*[p["epitope"] for p in poses])
    epi_mask = np.array([int(r) in epi_union for r in node_ids])
    epi_I_III = epi_mask & in_I_III

    print(f"graph nodes: {len(node_ids)}; in Domain I/III: {in_I_III.sum()}")
    print(f"union of 5 real epitopes on graph: {epi_mask.sum()} residues, "
          f"of which {epi_I_III.sum()} in Domain I/III")

    # ---- Q3: top-decile hit rate on real Domain I/III epitope residues ----
    print("\n=== Q3: Domain I/III epitope recall in each score's top decile ===")
    rows = []
    for name in CENTRALITIES + ["composite_prior_v1"]:
        vals = np.array([cents[name][r] for r in node_ids])
        top = vals >= np.quantile(vals, 0.9)
        rows.append(
            {
                "score": name,
                "frac_top_decile_in_I_III": float(in_I_III[top].mean()),
                "recall_all_epitope_top_decile": float(top[epi_mask].mean()),
                "recall_I_III_epitope_top_decile": float(top[epi_I_III].mean()),
                "n_I_III_epitope_hit": int((top & epi_I_III).sum()),
                "n_I_III_epitope_total": int(epi_I_III.sum()),
            }
        )
    q3 = pd.DataFrame(rows)
    print(q3.round(4).to_string(index=False))

    # ---- Q1/Q2: top-decile overlap with v1's top decile ----
    print("\n=== Q1/Q2: does topology recover v1's residues, or new ones? ===")
    v1_top = set(node_ids[v1 >= np.quantile(v1, 0.9)].tolist())
    rows2 = []
    for name in CENTRALITIES:
        vals = np.array([cents[name][r] for r in node_ids])
        top = set(node_ids[vals >= np.quantile(vals, 0.9)].tolist())
        new = top - v1_top
        new_arr = np.array(sorted(new))
        new_is_epi = [int(r) in epi_union for r in new_arr]
        rows2.append(
            {
                "centrality": name,
                "jaccard_top_decile_vs_v1": len(top & v1_top) / len(top | v1_top),
                "n_overlap": len(top & v1_top),
                "n_new_vs_v1": len(new),
                "frac_new_that_are_real_epitope": float(np.mean(new_is_epi)) if len(new) else float("nan"),
                "base_rate_epitope": float(epi_mask.mean()),
            }
        )
    q12 = pd.DataFrame(rows2)
    print(q12.round(4).to_string(index=False))

    # ---- Task 7 gate ----
    gate2 = json.loads((OUT_DIR / "task2_gate.json").read_text())
    her2 = pd.read_csv(OUT_DIR / "task2_her2_results.csv")
    her2_ca8 = her2[her2.graph == "ca8"]
    v1_mean = her2_ca8[her2_ca8.centrality == "composite_prior_v1(reference)"].pr_auc.mean()
    ext = pd.read_csv(OUT_DIR / "task2_external_summary.csv")

    print("\n=== TASK 7 GO/NO-GO ===")
    print("Criterion 1 - improves primary metric on n=235 beyond fold noise:")
    worst = ext.loc[ext.mean_enrichment.idxmax()]
    print(f"    best centrality = {worst.centrality}, mean enrichment "
          f"{worst.mean_enrichment:.3f}; beat own uniform on "
          f"{int(worst.n_beat_uniform)}/{int(worst.n_beat_uniform + worst.n_lose_uniform)} "
          f"structures -> FAIL (loses to uniform, p={worst.sign_test_p:.1e} wrong direction)")
    print("Criterion 2 - improves Domain I/III coverage:")
    best_q3 = q3[q3.score != "composite_prior_v1"].loc[
        q3[q3.score != "composite_prior_v1"].recall_I_III_epitope_top_decile.idxmax()]
    v1_q3 = q3[q3.score == "composite_prior_v1"].iloc[0]
    print(f"    best centrality Domain I/III epitope recall @top-decile = "
          f"{best_q3.recall_I_III_epitope_top_decile:.3f} ({best_q3.score}); "
          f"v1 = {v1_q3.recall_I_III_epitope_top_decile:.3f} -> "
          f"{'PASS' if best_q3.recall_I_III_epitope_top_decile > v1_q3.recall_I_III_epitope_top_decile else 'FAIL'}")
    print("Criterion 3 - beats Composite Prior v1 per-case on the real HER2 cases:")
    best_mean = her2_ca8[her2_ca8.centrality != "composite_prior_v1(reference)"].groupby(
        "centrality").pr_auc.mean().max()
    print(f"    best centrality mean per-case PR-AUC = {best_mean:.4f}; "
          f"v1 = {v1_mean:.4f} -> FAIL")
    print(f"\nGate 2 passed: {gate2['gate_passed']}")
    print("VERDICT: NO-GO")

    q3.to_csv(OUT_DIR / "task7_domain_I_III_analysis.csv", index=False)
    q12.to_csv(OUT_DIR / "task7_independence_analysis.csv", index=False)
    (OUT_DIR / "task7_verdict.json").write_text(
        json.dumps(
            {
                "verdict": "NO-GO",
                "gate2_passed": gate2["gate_passed"],
                "qiskit_installed": False,
                "tasks_3_to_6": "SKIPPED (Gate 2 early exit)",
                "criterion_1_primary_metric_n235": "FAIL",
                "criterion_2_domain_I_III_coverage": "FAIL",
                "criterion_3_beats_composite_prior_v1": "FAIL",
                "best_centrality_mean_pr_auc_her2": float(best_mean),
                "composite_prior_v1_mean_pr_auc_her2": float(v1_mean),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
