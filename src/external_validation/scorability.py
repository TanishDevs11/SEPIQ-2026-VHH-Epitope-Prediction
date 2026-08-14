"""Phase 7 external validation, Task 0: scorability filter on the CLEAN set.

The prior audit session's 231-distinct-antigen-cluster count
(`reports/phase7_external/task1_clean_set_count.md`) only checked that a
protein antigen chain was *present* in the metadata - it never opened a
single structure file. Before scoring anything, this module downloads the
real coordinates for every CLEAN candidate and checks that the epitope is
actually definable: the VHH chain must be substantially resolved (not a
2-residue fragment), the antigen chain must be substantially resolved, and
the resulting 4.5 A heavy-atom contact set (the same criterion
`src/priors.py` uses for 1N8Z/1S78) must be non-trivial. A structure can
pass every metadata filter and still fail here (a disordered interface loop,
a VHH chain SAbDab mislabeled, an antigen chain that turns out to be a tag).

Re-clusters the SURVIVING antigens only (reusing the antigen-cluster
assignment already computed this project's prior audit session,
`data/interim/phase7_antigen_clusters/clu_40.tsv` - not recomputed, since
cluster membership among a fixed sequence set doesn't change by dropping
members) to report the TRUE statistical n for Task 1-3's harness.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from typing import List

import pandas as pd
import requests

from src.external_validation.structures import (
    MIN_SCORABLE_EPITOPE_RESIDUES,
    MIN_VHH_CA_RESIDUES,
    build_complex,
    sabdab_pdb_field_to_pdb4,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CANDIDATES_PATH = REPO_ROOT / "data" / "external" / "clean_candidates_raw.csv"
SEQ_MAP_PATH = REPO_ROOT / "data" / "external" / "clean_antigen_seq_map.csv"
CLUSTER_TSV_PATH = REPO_ROOT / "data" / "interim" / "phase7_antigen_clusters" / "clu_40.tsv"
OUT_DIR = REPO_ROOT / "reports" / "phase7_external"
MANIFEST_PATH = OUT_DIR / "scorability_manifest.csv"
SCORABLE_CLUSTERS_PATH = OUT_DIR / "scorable_cluster_representatives.csv"

MAX_ANTIGEN_RESIDUES_ATTEMPTED = 2500  # SASA/contact cost guard, see Task 3 audit precedent


def load_candidates() -> pd.DataFrame:
    candidates = pd.read_csv(CANDIDATES_PATH)
    candidates["pdb4"] = candidates["PDB"].apply(sabdab_pdb_field_to_pdb4)
    candidates["first_antigen_chain"] = candidates["antigen_chain"].astype(str).str.split("|").str[0]

    seqmap = pd.read_csv(SEQ_MAP_PATH)
    seqmap = seqmap[seqmap["seq_found"]]
    merged = candidates.merge(
        seqmap[["pdb4", "used_chain", "seq_len"]], on="pdb4", how="inner"
    )
    return merged


def check_one(row: pd.Series, session: requests.Session) -> dict:
    pdb4 = row["pdb4"]
    result = {
        "PDB": row["PDB"],
        "pdb4": pdb4,
        "antigen_chain": row["first_antigen_chain"],
        "vhh_chain": row["Hchain"],
        "antigen_seq_len": row["seq_len"],
        "antigen_name": row.get("antigen_name"),
    }
    if row["seq_len"] > MAX_ANTIGEN_RESIDUES_ATTEMPTED:
        result.update(scorable=False, status="SKIPPED_TOO_LARGE", n_true_epitope=None)
        return result
    try:
        cplx = build_complex(pdb4, row["first_antigen_chain"], row["Hchain"], session=session)
        scorable, reason = cplx.is_scorable()
        epitope = cplx.true_epitope() if scorable else set()
        result.update(
            scorable=scorable,
            status=reason,
            n_true_epitope=len(epitope),
            n_vhh_ca=len(cplx.vhh_ca_coords),
            n_antigen_ca=len(cplx.antigen_ca_coords),
        )
    except Exception as error:  # never fake a result on failure
        result.update(
            scorable=False,
            status=f"{type(error).__name__}: {error}",
            n_true_epitope=None,
        )
    return result


def run_scorability_filter(limit: int | None = None) -> pd.DataFrame:
    candidates = load_candidates()
    if limit:
        candidates = candidates.head(limit)

    session = requests.Session()
    rows = []
    t0 = time.time()
    for i, (_, row) in enumerate(candidates.iterrows()):
        try:
            result = check_one(row, session)
        except Exception as error:  # belt-and-braces; check_one already catches most
            traceback.print_exc()
            result = {"PDB": row["PDB"], "pdb4": row["pdb4"], "scorable": False, "status": f"UNCAUGHT: {error}"}
        rows.append(result)
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"  {i + 1}/{len(candidates)} checked ({elapsed:.0f}s elapsed)")

    manifest = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST_PATH, index=False)
    return manifest


def recount_scorable_clusters(manifest: pd.DataFrame) -> pd.DataFrame:
    """Which antigen clusters (from the prior session's MMseqs2 run) survive
    scorability filtering, and pick one representative per surviving cluster."""
    clu = pd.read_csv(CLUSTER_TSV_PATH, sep="\t", names=["representative_id", "member_id"])
    clu["pdb4"] = clu["member_id"].str.rsplit("_", n=1).str[0]

    scorable_pdb4 = set(manifest.loc[manifest["scorable"], "pdb4"])
    clu["member_scorable"] = clu["pdb4"].isin(scorable_pdb4)

    cluster_survives = clu.groupby("representative_id")["member_scorable"].any()
    surviving_clusters = cluster_survives[cluster_survives].index

    reps = []
    for rep_id in surviving_clusters:
        members = clu[(clu["representative_id"] == rep_id) & clu["member_scorable"]]
        chosen_pdb4 = members["pdb4"].iloc[0]
        chosen_row = manifest[manifest["pdb4"] == chosen_pdb4].iloc[0]
        reps.append({**chosen_row.to_dict(), "cluster_representative_id": rep_id, "cluster_size": len(clu[clu["representative_id"] == rep_id])})

    reps_df = pd.DataFrame(reps)
    reps_df.to_csv(SCORABLE_CLUSTERS_PATH, index=False)
    return reps_df


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m src.external_validation.scorability")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="debug: only check first N candidates")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    print("Downloading/checking CLEAN candidates for scorability...")
    manifest = run_scorability_filter(limit=args.limit)
    print(f"\n{manifest['scorable'].sum()}/{len(manifest)} candidates are scorable.")
    print(manifest["status"].value_counts().to_string())

    print("\nRe-clustering survivors (reusing prior session's 40%-identity MMseqs2 assignment)...")
    reps = recount_scorable_clusters(manifest)
    print(f"\nTRUE SCORABLE DISTINCT-ANTIGEN-CLUSTER N = {len(reps)}")
    reps_by_status = reps["status"].value_counts()
    print(reps_by_status.to_string())
    print(f"\nManifest: {MANIFEST_PATH}")
    print(f"Cluster representatives: {SCORABLE_CLUSTERS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
