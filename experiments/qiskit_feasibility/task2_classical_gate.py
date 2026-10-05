"""Phase 15E Task 2: classical graph-centrality baselines + TOPOLOGY GATE.

The gate this whole experiment turns on. Quantum walks and quantum PageRank
are dynamics on the SAME contact graph that classical centrality is computed
on; they respond to the same topology. So if classical topology carries no
correctly-signed epitope signal, no quantum method on that graph can extract
independent epitope information either, and Tasks 3-6 are moot.

Four centralities (networkx), each min-max normalized to 0-1:
degree, betweenness, eigenvector, pagerank.

Evaluated against two ground-truth sets:
  (A) the 5 real HER2 poses (reports/phase10_domain_coverage/
      her2_epitope_catalog.csv), on the Task 1 HER2 contact graph;
  (B) the n=234 Phase 7 external nanobody-antigen corpus, with a contact
      graph built per antigen chain by the SAME recipe as Task 1.

Metrics, per case (never pooled - the Phase 12/13 lesson): PR-AUC
(average_precision_score) and enrichment = PR-AUC / that case's own epitope
prevalence, i.e. lift over its uniform baseline.

SIGN IS REPORTED EXPLICITLY. For each centrality we also report the mean
percentile rank of the true epitope residues under that score, and the
PR-AUC of the MIRRORED score. A mean epitope percentile below 0.5 means the
centrality ANTI-correlates with real epitopes; that is reported as such and
never counted as epitope signal.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.phase12_improved_prior import load_corpus_cases  # noqa: E402
from src.external_validation.structures import (  # noqa: E402
    build_complex,
    _heavy_atom_ca_residues,
)

OUT_DIR = Path(__file__).resolve().parent
GRAPH_PATH = OUT_DIR / "her2_contact_graph.pkl"
CATALOG_PATH = REPO_ROOT / "reports" / "phase10_domain_coverage" / "her2_epitope_catalog.csv"
PRIOR_V1_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"

CENTRALITIES = ["degree", "betweenness", "eigenvector", "pagerank"]
CA_CUTOFF = 8.0


# ---------------------------------------------------------------------------
# centralities
# ---------------------------------------------------------------------------

def minmax(d: dict) -> dict:
    vals = np.array(list(d.values()), dtype=float)
    lo, hi = vals.min(), vals.max()
    if hi - lo < 1e-15:
        return {k: 0.0 for k in d}
    return {k: float((v - lo) / (hi - lo)) for k, v in d.items()}


def classical_centralities(g: nx.Graph) -> dict:
    out = {
        "degree": nx.degree_centrality(g),
        "betweenness": nx.betweenness_centrality(g),
        "pagerank": nx.pagerank(g),
    }
    try:
        out["eigenvector"] = nx.eigenvector_centrality_numpy(g)
    except Exception:
        out["eigenvector"] = {n: 0.0 for n in g}
    return {k: minmax(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# metrics (per case, signed)
# ---------------------------------------------------------------------------

def score_case(ids, epitope: set, scores: dict):
    y_true = np.array([1 if rid in epitope else 0 for rid in ids])
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return None
    y = np.array([scores.get(rid, 0.0) for rid in ids], dtype=float)
    prevalence = float(y_true.mean())
    pr_auc = float(average_precision_score(y_true, y))
    ranks = pd.Series(y).rank(pct=True).values
    return {
        "n_resolved": len(ids),
        "n_epitope": int(y_true.sum()),
        "prevalence": prevalence,
        "pr_auc": pr_auc,
        "enrichment": pr_auc / prevalence,
        "epitope_mean_pctile": float(ranks[y_true == 1].mean()),
        "pr_auc_mirrored": float(average_precision_score(y_true, -y)),
    }


def sign_test(delta: np.ndarray) -> dict:
    delta = delta[~np.isnan(delta)]
    n_pos, n_neg = int((delta > 0).sum()), int((delta < 0).sum())
    n = n_pos + n_neg
    return {
        "n": int(len(delta)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "mean_delta": float(delta.mean()) if len(delta) else float("nan"),
        "p_value": float(binomtest(n_pos, n, 0.5).pvalue) if n else float("nan"),
    }


def catalog_epitopes() -> list:
    cat = pd.read_csv(CATALOG_PATH)
    out = []
    for _, row in cat.iterrows():
        ids = {
            int(x)
            for x in str(row["true_epitope_full_length_residues"]).strip("[]").split(",")
            if x.strip()
        }
        out.append(
            {
                "external_id": row["external_id"],
                "pdb4": row["pdb4"],
                "epitope_domains": row["epitope_domains"],
                "epitope": ids,
            }
        )
    return out


# ---------------------------------------------------------------------------
# (A) HER2
# ---------------------------------------------------------------------------

def her2_evaluation(graphs: dict, node_ids: list):
    prior = pd.read_parquet(PRIOR_V1_PATH).set_index("residue_id")
    poses = catalog_epitopes()
    cent_by_graph = {name: classical_centralities(g) for name, g in graphs.items()}

    v1 = {rid: float(prior.loc[rid, "composite_prior_static"]) for rid in node_ids}

    rows = []
    for gname, cents in cent_by_graph.items():
        series = {c: cents[c] for c in CENTRALITIES}
        series["composite_prior_v1(reference)"] = v1
        for cname, scores in series.items():
            for pose in poses:
                m = score_case(node_ids, pose["epitope"], scores)
                if m is None:
                    continue
                rows.append(
                    {
                        "graph": gname,
                        "centrality": cname,
                        "external_id": pose["external_id"],
                        "pdb4": pose["pdb4"],
                        "epitope_domains": pose["epitope_domains"],
                        **m,
                    }
                )
    her2_df = pd.DataFrame(rows)

    v1_vec = np.array([v1[rid] for rid in node_ids])
    sasa_vec = np.array([float(prior.loc[rid, "relative_sasa"]) for rid in node_ids])

    corr_rows = []
    for gname, cents in cent_by_graph.items():
        for cname in CENTRALITIES:
            v = np.array([cents[cname][rid] for rid in node_ids])
            corr_rows.append(
                {
                    "graph": gname,
                    "centrality": cname,
                    "pearson_vs_v1": float(pearsonr(v, v1_vec)[0]),
                    "spearman_vs_v1": float(spearmanr(v, v1_vec)[0]),
                    "pearson_vs_relative_sasa": float(pearsonr(v, sasa_vec)[0]),
                    "spearman_vs_relative_sasa": float(spearmanr(v, sasa_vec)[0]),
                }
            )
    corr_df = pd.DataFrame(corr_rows)

    primary = cent_by_graph["ca8"]
    mat = pd.DataFrame({c: [primary[c][rid] for rid in node_ids] for c in CENTRALITIES})
    mat["composite_prior_v1"] = v1_vec
    mat["relative_sasa"] = sasa_vec

    return her2_df, cent_by_graph, corr_df, mat.corr(method="spearman")


# ---------------------------------------------------------------------------
# (B) n=234 external corpus
# ---------------------------------------------------------------------------

def external_graph(chain, cutoff: float = CA_CUTOFF):
    ids, coords = _heavy_atom_ca_residues(chain)
    if len(ids) < 30:
        return None
    g = nx.Graph()
    g.add_nodes_from(ids)
    for i, j in cKDTree(coords).query_pairs(r=cutoff):
        g.add_edge(ids[i], ids[j])
    return ids, g


def external_evaluation() -> pd.DataFrame:
    cases = load_corpus_cases()
    rows = []
    for k, row in enumerate(cases.itertuples(), 1):
        try:
            cplx = build_complex(row.pdb4, row.antigen_chain.split("|")[0], row.vhh_chain)
        except Exception as exc:
            print(f"  [{k}/{len(cases)}] {row.pdb4}: SKIP ({type(exc).__name__})")
            continue
        epitope = cplx.true_epitope()
        if len(epitope) < 3:
            continue
        built = external_graph(cplx.antigen_chain)
        if built is None:
            continue
        ids, g = built
        cents = classical_centralities(g)
        base = {"pdb4": row.pdb4, "n_nodes": g.number_of_nodes(), "n_edges": g.number_of_edges()}
        for cname in CENTRALITIES:
            m = score_case(ids, epitope, cents[cname])
            if m is None:
                continue
            rows.append({**base, "centrality": cname, **m})
        if k % 25 == 0:
            print(f"  [{k}/{len(cases)}] ...")
    return pd.DataFrame(rows)


def main() -> int:
    payload = pickle.loads(GRAPH_PATH.read_bytes())
    graphs, node_ids = payload["graphs"], payload["node_ids"]

    print("=== (A) 5 real HER2 poses ===")
    her2_df, cent_by_graph, corr_df, corr_mat = her2_evaluation(graphs, node_ids)
    her2_df.to_csv(OUT_DIR / "task2_her2_results.csv", index=False)

    for gname in graphs:
        sub = her2_df[her2_df.graph == gname]
        print(f"\n[{gname}] mean over 5 real HER2 poses (pctile > 0.5 = correct sign)")
        agg = sub.groupby("centrality").agg(
            mean_pr_auc=("pr_auc", "mean"),
            mean_enrichment=("enrichment", "mean"),
            mean_epitope_pctile=("epitope_mean_pctile", "mean"),
            mean_pr_auc_mirrored=("pr_auc_mirrored", "mean"),
        )
        print(agg.round(4).to_string())

    print("\n=== centrality vs Composite Prior v1 (HER2, both graphs) ===")
    print(corr_df.round(3).to_string(index=False))
    corr_df.to_csv(OUT_DIR / "task2_her2_correlations.csv", index=False)

    print("\n=== Spearman matrix (ca8 graph) ===")
    print(corr_mat.round(3).to_string())
    corr_mat.to_csv(OUT_DIR / "task2_her2_spearman_matrix.csv")

    print("\n=== (B) n=234 external corpus ===")
    ext = external_evaluation()
    ext.to_csv(OUT_DIR / "task2_external_results.csv", index=False)
    print(f"\nscored structures: {ext.pdb4.nunique()}")

    ext_summary = []
    for cname in CENTRALITIES:
        sub = ext[ext.centrality == cname]
        st = sign_test((sub.pr_auc - sub.prevalence).values)
        ext_summary.append(
            {
                "centrality": cname,
                "n": len(sub),
                "mean_pr_auc": sub.pr_auc.mean(),
                "mean_prevalence": sub.prevalence.mean(),
                "mean_enrichment": sub.enrichment.mean(),
                "mean_epitope_pctile": sub.epitope_mean_pctile.mean(),
                "n_beat_uniform": st["n_pos"],
                "n_lose_uniform": st["n_neg"],
                "sign_test_p": st["p_value"],
            }
        )
    ext_df = pd.DataFrame(ext_summary)
    print(ext_df.round(4).to_string(index=False))
    ext_df.to_csv(OUT_DIR / "task2_external_summary.csv", index=False)

    # ---- the gate ----
    print("\n=== GATE 2 ===")
    verdict = {}
    for cname in CENTRALITIES:
        her2_sub = her2_df[(her2_df.graph == "ca8") & (her2_df.centrality == cname)]
        ext_sub = ext[ext.centrality == cname]
        her2_pct = float(her2_sub.epitope_mean_pctile.mean())
        ext_pct = float(ext_sub.epitope_mean_pctile.mean())
        ext_beats = float((ext_sub.pr_auc > ext_sub.prevalence).mean())
        p = sign_test((ext_sub.pr_auc - ext_sub.prevalence).values)["p_value"]
        passes = bool(her2_pct > 0.5 and ext_pct > 0.5 and ext_beats > 0.5 and p < 0.05)
        verdict[cname] = {
            "her2_epitope_pctile": her2_pct,
            "her2_correct_sign": her2_pct > 0.5,
            "external_epitope_pctile": ext_pct,
            "external_correct_sign": ext_pct > 0.5,
            "external_frac_beating_uniform": ext_beats,
            "external_sign_test_p": p,
            "passes": passes,
        }
        print(
            f"  {cname:14s} HER2 pctile={her2_pct:.3f}  ext pctile={ext_pct:.3f}  "
            f"ext frac>uniform={ext_beats:.3f}  p={p:.2e}  -> {'PASS' if passes else 'FAIL'}"
        )

    gate_passed = any(v["passes"] for v in verdict.values())
    print(f"\nGATE 2: {'PASSED' if gate_passed else 'FAILED'}")
    (OUT_DIR / "task2_gate.json").write_text(
        json.dumps({"per_centrality": verdict, "gate_passed": gate_passed}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
