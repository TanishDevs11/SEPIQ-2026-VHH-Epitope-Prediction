"""Phase 11 (post-Phase-9 extension, E11): camelid-divergence prior (A2b),
CONDITIONAL on gate G10.

G10 (`docs/gates.md`) is a CONDITIONAL GO, not a clean CLOSE: the exact
HER2 immunogen construct was never stated by the organizers, but the
AVIDa-hIL6 paper's own construct-design pattern (full-length antigen,
C-terminal His tag) matches the now-known official HER2 challenge
construct, an inference recorded explicitly as an assumption, not a fact.
Every HER2-specific result in this module inherits that assumption: the
divergence calculation compares the FULL P04626 ECD (residues 1-624)
against its camelid ortholog, because that is the best-supported guess at
what was actually presented to the immune system, not because it is known.

Two tests, matching the extension plan's own ordering:

1. **HER2-specific (qualitative, E10's 5-pose catalog).** Does the known
   trastuzumab/pertuzumab footprint, and the real epitope catalog Phase 10
   built, sit preferentially in HER2 positions that differ between human
   P04626 and its alpaca (Vicugna pacos) ortholog?
2. **General, statistically powered (Phase 7's external cluster set,
   restricted to human-origin antigens only).** A scope correction made
   this session, not assumed going in: the camelid-divergence hypothesis
   ("does the immune system's own paratope preferentially target regions
   that differ from camelid self") is only meaningful for antigens that
   are themselves human proteins with a camelid orthologue to compare
   against - a non-human antigen (viral capsid, bacterial toxin) is
   already 100% foreign to a camelid, so there is no divergence gradient
   to test. Of the 235 scorable Phase 7 external clusters, 115 have a
   human-origin antigen; UniProt SIFTS mapping and Vicugna pacos ortholog
   lookup further narrow this to the structures actually testable (see
   `phase11_general_coverage.md` for the real funnel, not assumed to be
   115 going in).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from Bio.Align import PairwiseAligner, substitution_matrices

from src import her2_numbering
from src.external_validation.structures import _chain_sequence, build_complex
from src.priors import PDB_AUTHOR_TO_P04626_OFFSET
from src.phase10_domain_coverage import domain_for_full_length_residue

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "reports" / "phase11_camelid_divergence"
PRIOR_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
CATALOG_PATH = REPO_ROOT / "reports" / "phase10_domain_coverage" / "her2_epitope_catalog.csv"
CLUSTER_REPS_PATH = REPO_ROOT / "reports" / "phase7_external" / "scorable_cluster_representatives.csv"
CLEAN_CANDIDATES_PATH = REPO_ROOT / "data" / "external" / "clean_candidates_raw.csv"

VICUGNA_PACOS_TAXID = 30538
HER2_CAMELID_ORTHOLOG_ACCESSION = "A0A6I9IK38"  # Vicugna pacos ERBB2, UniProt (verified this session)

UNIPROT_REST = "https://rest.uniprot.org/uniprotkb"
RCSB_GRAPHQL = "https://data.rcsb.org/graphql"


def fetch_uniprot_sequence(accession: str, session: Optional[requests.Session] = None) -> str:
    sess = session or requests
    r = sess.get(f"{UNIPROT_REST}/{accession}.fasta", timeout=30)
    r.raise_for_status()
    lines = r.text.strip().splitlines()
    return "".join(lines[1:])


def build_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.mode = "global"
    return aligner


def compute_divergence_mask(
    query_residue_ids: List[int], query_sequence: str, reference_sequence: str
) -> Tuple[Dict[int, bool], float]:
    """query_residue_id -> True (divergent, a substitution) / False
    (conserved, identical) for every position that aligns to the reference
    sequence. Positions in an insertion/deletion (no reference counterpart)
    are simply absent from the returned dict - there is no divergent/
    conserved verdict possible for them. Also returns overall alignment
    identity as a sanity-check number."""
    aligner = build_aligner()
    alignment = aligner.align(query_sequence, reference_sequence)[0]
    query_blocks, reference_blocks = alignment.aligned

    divergence: Dict[int, bool] = {}
    n_matched = 0
    n_mismatch = 0
    for (q_start, q_end), (r_start, r_end) in zip(query_blocks, reference_blocks):
        for offset in range(q_end - q_start):
            q_pos, r_pos = q_start + offset, r_start + offset
            is_divergent = query_sequence[q_pos] != reference_sequence[r_pos]
            divergence[query_residue_ids[q_pos]] = is_divergent
            n_matched += 1
            n_mismatch += int(is_divergent)
    identity = 1.0 - n_mismatch / n_matched if n_matched else 0.0
    return divergence, identity


# ---------------------------------------------------------------------------
# Part 1: HER2-specific divergence (qualitative, E10 catalog + known footprints)
# ---------------------------------------------------------------------------


def run_her2_divergence() -> dict:
    session = requests.Session()
    camelid_seq = fetch_uniprot_sequence(HER2_CAMELID_ORTHOLOG_ACCESSION, session=session)

    # Human P04626[1:624] full-length, His tag stripped - the official
    # construct sequence IS this range verbatim (G2b, her2_numbering.py).
    human_seq = her2_numbering.OFFICIAL_CONSTRUCT_SEQUENCE[: her2_numbering.CONSTRUCT_HER2_RESIDUE_RANGE[1]]
    assert len(human_seq) == 624, f"expected 624, got {len(human_seq)}"
    human_ids = list(range(1, 625))  # residue i (1-indexed) == human_seq[i-1], already P04626 full-length

    divergence, identity = compute_divergence_mask(human_ids, human_seq, camelid_seq)

    prior = pd.read_parquet(PRIOR_PATH)
    prior["is_divergent"] = prior["residue_id"].map(divergence)
    prior["domain"] = prior["residue_id"].apply(domain_for_full_length_residue)

    n_aligned = prior["is_divergent"].notna().sum()
    overall_divergence_rate = prior["is_divergent"].mean()

    def rate_for_mask(mask) -> Tuple[float, int]:
        sub = prior.loc[mask & prior["is_divergent"].notna(), "is_divergent"]
        return (float(sub.mean()) if len(sub) else float("nan"), len(sub))

    tras_rate, tras_n = rate_for_mask(prior["trastuzumab_footprint"].fillna(False).astype(bool))
    pert_rate, pert_n = rate_for_mask(prior["pertuzumab_footprint"].fillna(False).astype(bool))

    catalog = pd.read_csv(CATALOG_PATH)
    all_epitope_residues: set = set()
    for cell in catalog["true_epitope_full_length_residues"]:
        all_epitope_residues.update(int(x) for x in cell.strip("[]").split(",") if x.strip())
    epitope_mask = prior["residue_id"].isin(all_epitope_residues)
    epitope_rate, epitope_n = rate_for_mask(epitope_mask)

    domain_rates = (
        prior.dropna(subset=["is_divergent"])
        .groupby("domain")["is_divergent"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "divergence_rate", "count": "n_aligned_residues"})
    )

    result = {
        "camelid_ortholog_accession": HER2_CAMELID_ORTHOLOG_ACCESSION,
        "camelid_ortholog_species": "Vicugna pacos",
        "alignment_identity_human_vs_camelid": identity,
        "n_aligned_positions": int(n_aligned),
        "overall_divergence_rate": float(overall_divergence_rate),
        "trastuzumab_footprint_divergence_rate": tras_rate,
        "trastuzumab_footprint_n": tras_n,
        "pertuzumab_footprint_divergence_rate": pert_rate,
        "pertuzumab_footprint_n": pert_n,
        "real_epitope_catalog_divergence_rate": epitope_rate,
        "real_epitope_catalog_n": epitope_n,
    }
    return result, domain_rates, prior


def write_her2_markdown(result: dict, domain_rates: pd.DataFrame) -> None:
    lines = [
        "# HER2-specific camelid-divergence test (Phase 11, qualitative)",
        "",
        f"Human P04626 full-length ECD (1-624) vs. its Vicugna pacos (alpaca) ERBB2",
        f"ortholog, UniProt `{result['camelid_ortholog_accession']}` (unreviewed TrEMBL,",
        "the only Vicugna pacos ERBB2 entry in UniProt as of 2026-08-17). Real",
        "pairwise global alignment (BLOSUM62, affine gaps), same method as",
        "`src.external_validation.her2_alignment`.",
        "",
        f"- Alignment identity, human vs. camelid ERBB2: **{result['alignment_identity_human_vs_camelid']:.4f}**",
        f"  ({result['n_aligned_positions']} aligned positions)",
        f"- Overall per-residue divergence rate across the whole ECD: **{result['overall_divergence_rate']:.3f}**",
        "",
        "## Does the divergence rate differ inside known footprints / the real epitope catalog?",
        "",
        "| region | n aligned residues | divergence rate |",
        "|---|---:|---:|",
        f"| Whole ECD (background) | {result['n_aligned_positions']} | {result['overall_divergence_rate']:.3f} |",
        f"| Trastuzumab footprint | {result['trastuzumab_footprint_n']} | {result['trastuzumab_footprint_divergence_rate']:.3f} |",
        f"| Pertuzumab footprint | {result['pertuzumab_footprint_n']} | {result['pertuzumab_footprint_divergence_rate']:.3f} |",
        f"| Real epitope catalog (Phase 10, 5 poses pooled) | {result['real_epitope_catalog_n']} | {result['real_epitope_catalog_divergence_rate']:.3f} |",
        "",
        "## Per-domain divergence rate",
        "",
        "| domain | n aligned residues | divergence rate |",
        "|---|---:|---:|",
    ]
    for _, row in domain_rates.iterrows():
        lines.append(f"| {row['domain']} | {int(row['n_aligned_residues'])} | {row['divergence_rate']:.3f} |")
    lines.append("")
    (RESULTS_DIR / "her2_divergence_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Part 2: general cross-antigen test on the Phase 7 external human-origin set
# ---------------------------------------------------------------------------


def load_human_origin_clusters() -> pd.DataFrame:
    rep = pd.read_csv(CLUSTER_REPS_PATH)
    cand = pd.read_csv(CLEAN_CANDIDATES_PATH)[["PDB", "antigen_species"]]
    merged = rep.merge(cand, on="PDB", how="left")
    human_mask = merged["antigen_species"].astype(str).str.lower().str.startswith("homo sapiens")
    human = merged[human_mask].copy()
    human["first_antigen_chain"] = human["antigen_chain"].astype(str).str.split("|").str[0]
    return human.reset_index(drop=True)


def resolve_uniprot_accessions(pdb4s: List[str], session: requests.Session) -> Dict[str, Dict[str, List[str]]]:
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        polymer_entities {
          entity_poly { pdbx_strand_id }
          uniprots { rcsb_id }
        }
      }
    }
    """
    uniprot_map: Dict[str, Dict[str, List[str]]] = {}
    for i in range(0, len(pdb4s), 25):
        chunk = pdb4s[i : i + 25]
        r = session.post(RCSB_GRAPHQL, json={"query": query, "variables": {"ids": chunk}}, timeout=60)
        for entry in r.json().get("data", {}).get("entries") or []:
            if not entry:
                continue
            chain_map: Dict[str, List[str]] = {}
            for pe in entry["polymer_entities"]:
                strands = pe["entity_poly"]["pdbx_strand_id"].split(",")
                ups = [u["rcsb_id"] for u in (pe["uniprots"] or [])]
                for s in strands:
                    chain_map[s] = ups
            uniprot_map[entry["rcsb_id"]] = chain_map
    return uniprot_map


def fetch_gene_names(accessions: List[str], session: requests.Session) -> Dict[str, Optional[str]]:
    gene_names: Dict[str, Optional[str]] = {}
    for i in range(0, len(accessions), 50):
        chunk = accessions[i : i + 50]
        query = " OR ".join(f"accession:{a}" for a in chunk)
        r = session.get(
            f"{UNIPROT_REST}/search",
            params={"query": query, "fields": "accession,gene_names", "format": "json", "size": 500},
            timeout=30,
        )
        for res in r.json().get("results", []):
            genes = res.get("genes", [])
            gene_names[res["primaryAccession"]] = genes[0]["geneName"]["value"] if genes and "geneName" in genes[0] else None
    return gene_names


def fetch_camelid_orthologs(genes: List[str], session: requests.Session) -> Dict[str, Optional[str]]:
    orthologs: Dict[str, Optional[str]] = {}
    for gene in genes:
        r = session.get(
            f"{UNIPROT_REST}/search",
            params={"query": f"gene:{gene} AND taxonomy_id:{VICUGNA_PACOS_TAXID}", "fields": "accession", "format": "json"},
            timeout=20,
        )
        results = r.json().get("results", []) if r.status_code == 200 else []
        orthologs[gene] = results[0]["primaryAccession"] if results else None
        time.sleep(0.05)
    return orthologs


def run_general_test() -> Tuple[pd.DataFrame, dict]:
    session = requests.Session()
    human = load_human_origin_clusters()

    pdb4s = human["pdb4"].unique().tolist()
    uniprot_map = resolve_uniprot_accessions(pdb4s, session)
    human["human_uniprot"] = [
        (uniprot_map.get(row.pdb4, {}).get(row.first_antigen_chain) or [None])[0] for row in human.itertuples()
    ]
    n_human_origin_clusters = len(human)
    resolved = human.dropna(subset=["human_uniprot"]).copy()
    n_resolved_uniprot_accession = len(resolved)

    accessions = sorted(resolved["human_uniprot"].unique())
    gene_names = fetch_gene_names(accessions, session)
    resolved["gene_name"] = resolved["human_uniprot"].map(gene_names)
    resolved = resolved.dropna(subset=["gene_name"])
    n_with_gene_name = len(resolved)

    genes = sorted(resolved["gene_name"].unique())
    orthologs = fetch_camelid_orthologs(genes, session)
    resolved["camelid_ortholog"] = resolved["gene_name"].map(orthologs)
    testable = resolved.dropna(subset=["camelid_ortholog"]).reset_index(drop=True)

    funnel = {
        "n_human_origin_clusters": n_human_origin_clusters,
        "n_resolved_uniprot_accession": n_resolved_uniprot_accession,
        "n_with_gene_name": n_with_gene_name,
        "n_with_camelid_ortholog": len(testable),
    }

    rows = []
    for row in testable.itertuples():
        try:
            camelid_seq = fetch_uniprot_sequence(row.camelid_ortholog, session=session)
            cplx = build_complex(row.pdb4, row.first_antigen_chain, row.vhh_chain, session=session)
            true_epitope = cplx.true_epitope()
            antigen_seq = _chain_sequence(cplx.antigen_chain)
            divergence, identity = compute_divergence_mask(cplx.antigen_residue_ids, antigen_seq, camelid_seq)
            if not divergence:
                continue
            background_rate = sum(divergence.values()) / len(divergence)
            epitope_divergent = [divergence[r] for r in true_epitope if r in divergence]
            if not epitope_divergent:
                continue
            epitope_rate = sum(epitope_divergent) / len(epitope_divergent)
            rows.append(
                {
                    "pdb4": row.pdb4,
                    "gene_name": row.gene_name,
                    "human_uniprot": row.human_uniprot,
                    "camelid_ortholog": row.camelid_ortholog,
                    "alignment_identity_human_vs_camelid": identity,
                    "n_aligned_positions": len(divergence),
                    "background_divergence_rate": background_rate,
                    "n_epitope_residues_aligned": len(epitope_divergent),
                    "epitope_divergence_rate": epitope_rate,
                    "delta": epitope_rate - background_rate,
                }
            )
        except Exception as error:  # never fake a result on failure
            rows.append({"pdb4": row.pdb4, "gene_name": row.gene_name, "error": f"{type(error).__name__}: {error}"})

    results_df = pd.DataFrame(rows)
    return results_df, funnel


def sign_test_summary(results_df: pd.DataFrame) -> dict:
    from scipy.stats import binomtest

    scored = results_df.dropna(subset=["delta"]) if "delta" in results_df.columns else results_df.iloc[0:0]
    n_positive = int((scored["delta"] > 0).sum())
    n_negative = int((scored["delta"] < 0).sum())
    n_tied = int((scored["delta"] == 0).sum())
    n_total = n_positive + n_negative
    p_value = binomtest(n_positive, n_total, 0.5).pvalue if n_total > 0 else float("nan")
    return {
        "n_scored_structures": len(scored),
        "n_delta_positive": n_positive,
        "n_delta_negative": n_negative,
        "n_delta_tied": n_tied,
        "mean_delta": float(scored["delta"].mean()) if len(scored) else float("nan"),
        "median_delta": float(scored["delta"].median()) if len(scored) else float("nan"),
        "sign_test_p_value": p_value,
    }


def write_general_markdown(results_df: pd.DataFrame, funnel: dict, summary: dict) -> None:
    lines = [
        "# General cross-antigen camelid-divergence test (Phase 11, statistically powered arm)",
        "",
        "Scope correction made this session: the camelid-divergence hypothesis only",
        "applies to human-origin antigens (a camelid ortholog must exist to define",
        "a divergence gradient), so the Phase 7 n=235 external scorable set is",
        "first restricted to human-origin clusters, then further narrowed by real",
        "UniProt/ortholog resolution - not assumed to stay at 115 or 235.",
        "",
        "## Funnel",
        "",
        "| step | n |",
        "|---|---:|",
    ]
    for k, v in funnel.items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "## Sign test: is the true epitope more divergent from the camelid ortholog than background?",
        "",
        "Per structure: `delta = epitope_divergence_rate - background_divergence_rate`.",
        "Sign test across structures (same methodology as Phase 4/6/7's sign tests).",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for k, v in summary.items():
        lines.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    lines.append("")
    (RESULTS_DIR / "general_divergence_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    results_df.to_csv(RESULTS_DIR / "general_divergence_results.csv", index=False)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.phase11_camelid_divergence")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--her2-only", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    her2_result, her2_domain_rates, _ = run_her2_divergence()
    write_her2_markdown(her2_result, her2_domain_rates)
    print("HER2-specific divergence test:")
    print(her2_result)
    print(her2_domain_rates.to_string(index=False))

    if not args.her2_only:
        results_df, funnel = run_general_test()
        summary = sign_test_summary(results_df)
        write_general_markdown(results_df, funnel, summary)
        print("\nGeneral cross-antigen divergence test:")
        print(funnel)
        print(summary)

    print(f"\nWrote outputs to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
