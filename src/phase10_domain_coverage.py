"""Phase 10 (post-Phase-9 extension, E10): external HER2 ground-truth
expansion, epitope domain mapping, and coverage audit.

Task 10.1 (structure mining) is NOT done by this module - it was done by
hand this session (a fresh RCSB full-text search plus a SAbDab-nano
re-fetch, both confirming no new genuine camelid VHH-HER2 co-complex exists
beyond the four already catalogued below: 9MTE, 9MTX, 7QVK, 5MY6). See
`reports/phase10_domain_coverage/her2_structure_search.md` for that search
trail.

This module does Tasks 10.2-10.3: for each real HER2-nanobody complex,
compute the true epitope (4.5 A heavy-atom contacts, reusing
`src.priors.compute_contact_residues` unmodified - the same function that
built the 1N8Z/1S78 footprints and every Phase 7 external-validation
epitope), map it onto P04626 full-length numbering via
`src.external_validation.her2_alignment.build_her2_mapping` (mature/1N8Z
numbering) plus the G2b +22 offset, classify each residue into a HER2
domain, and quantify how much of that real-epitope mass the current
structural prior (trastuzumab/pertuzumab footprints, Domains IV/II only)
actually covers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.external_validation.her2_alignment import build_her2_mapping
from src.external_validation.structures import _chain_sequence, build_complex
from src.priors import PDB_AUTHOR_TO_P04626_OFFSET

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIOR_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"
RESULTS_DIR = REPO_ROOT / "reports" / "phase10_domain_coverage"
CATALOG_CSV_PATH = RESULTS_DIR / "her2_epitope_catalog.csv"
CATALOG_MD_PATH = RESULTS_DIR / "her2_epitope_catalog.md"
COVERAGE_MD_PATH = RESULTS_DIR / "coverage_audit.md"

# (external_id, pdb4, antigen_chain, vhh_chain, source_camelid_species, deposit_date, clean_status)
# CLEAN/MEMORIZED per this project's established mid-2022 NBB2/ESM-2 training
# cutoff convention (Phase 7 external validation,
# reports/phase7_external/task1_clean_set_count.md). Deposit dates verified
# against RCSB rcsb_accession_info this session (Task 10.1).
HER2_NANOBODY_CASES = [
    ("27A05", "9MTE", "C", "A", "Lama glama", "2025-01-11", "CLEAN"),
    ("47D05", "9MTE", "C", "B", "Lama glama", "2025-01-11", "CLEAN"),
    ("29E09", "9MTX", "B", "A", "Lama glama", "2025-01-12", "CLEAN"),
    ("NM-02", "7QVK", "AAA", "BBB", "Camelus bactrianus", "2022-01-21", "MEMORIZED"),
    ("2Rs15d", "5MY6", "A", "B", "Camelus dromedarius", "2017-01-25", "MEMORIZED"),
]
# heavy_species per SAbDab-nano summary (data/external/sabdab_nano_summary.csv),
# confirmed this session: 9MTE/9MTX = Lama glama (llama), NOT Vicugna pacos
# (alpaca) - none of these 5 real structures come from this project's own
# "Marin" alpaca immunization campaign (G10, docs/gates.md); all 5 are
# independent external nanobody-raising campaigns against the same human
# HER2 antigen, useful as epitope-location ground truth regardless.

# Literature HER2 (ERBB2) ECD domain boundaries (Cho et al. 2003), in MATURE
# (signal-peptide-removed) numbering, as already used by
# src.external_validation.claim_b.LITERATURE_DOMAIN_BOUNDARIES - shifted
# here by the G2b-verified +22 offset to P04626 full-length numbering, the
# scored numbering for this whole project (src/her2_numbering.py). Kept as
# a *derived* copy (not imported) because claim_b.py's version is
# deliberately mature-numbered for its own (1N8Z-frame) comparisons; this
# module works entirely in full-length numbering per G2b.
_MATURE_DOMAIN_BOUNDARIES = [
    ("Domain I", 1, 195),
    ("Domain II", 196, 320),
    ("Domain III", 321, 488),
    ("Domain IV", 489, 630),
]
FULL_LENGTH_DOMAIN_BOUNDARIES = [
    (name, start + PDB_AUTHOR_TO_P04626_OFFSET, end + PDB_AUTHOR_TO_P04626_OFFSET)
    for name, start, end in _MATURE_DOMAIN_BOUNDARIES
]


def domain_for_full_length_residue(residue_id: int) -> str:
    for name, start, end in FULL_LENGTH_DOMAIN_BOUNDARIES:
        if start <= residue_id <= end:
            return name
    if residue_id < FULL_LENGTH_DOMAIN_BOUNDARIES[0][1]:
        return "signal peptide (1-22)"
    return "outside 1-652"


def epitope_for_case(external_id: str, pdb4: str, antigen_chain: str, vhh_chain: str) -> Tuple[set, dict]:
    """True epitope for one case, in P04626 full-length numbering.

    Maps native antigen-chain residue IDs -> 1N8Z-mature numbering (real
    pairwise sequence alignment, `her2_alignment.build_her2_mapping` - not
    assumed identical even for 9MTE/9MTX, which the Phase 7 audit already
    found use a different author numbering than 1N8Z) -> +22 -> P04626
    full-length.
    """
    cplx = build_complex(pdb4, antigen_chain, vhh_chain)
    true_epitope_native = cplx.true_epitope()
    antigen_sequence = _chain_sequence(cplx.antigen_chain)
    mapping, identity = build_her2_mapping(cplx.antigen_residue_ids, antigen_sequence)
    true_epitope_full_length = {
        mapping[rid] + PDB_AUTHOR_TO_P04626_OFFSET for rid in true_epitope_native if rid in mapping
    }
    meta = {
        "n_true_epitope_native": len(true_epitope_native),
        "n_mapped_full_length": len(true_epitope_full_length),
        "n_dropped_unmapped": len(true_epitope_native) - len([r for r in true_epitope_native if r in mapping]),
        "alignment_identity_to_1n8z": identity,
    }
    return true_epitope_full_length, meta


def build_catalog() -> pd.DataFrame:
    rows: List[dict] = []
    for external_id, pdb4, antigen_chain, vhh_chain, species, deposit_date, clean in HER2_NANOBODY_CASES:
        epitope, meta = epitope_for_case(external_id, pdb4, antigen_chain, vhh_chain)
        domains = sorted({domain_for_full_length_residue(r) for r in epitope})
        rows.append(
            {
                "external_id": external_id,
                "pdb4": pdb4,
                "antigen_chain": antigen_chain,
                "vhh_chain": vhh_chain,
                "source_species": species,
                "deposit_date": deposit_date,
                "clean_status": clean,
                "true_epitope_full_length_residues": sorted(epitope),
                "n_epitope_residues": len(epitope),
                "epitope_domains": domains,
                **meta,
            }
        )
    return pd.DataFrame(rows)


def prior_coverage_by_domain(prior: pd.DataFrame) -> pd.DataFrame:
    prior = prior.copy()
    prior["domain"] = prior["residue_id"].apply(domain_for_full_length_residue)
    rows = []
    for name, start, end in FULL_LENGTH_DOMAIN_BOUNDARIES:
        sub = prior[prior["domain"] == name]
        n_total = len(sub)
        n_tras_footprint = int(sub["trastuzumab_footprint"].fillna(False).astype(bool).sum())
        n_pert_footprint = int(sub["pertuzumab_footprint"].fillna(False).astype(bool).sum())
        n_any_footprint = int(
            (sub["trastuzumab_footprint"].fillna(False).astype(bool) | sub["pertuzumab_footprint"].fillna(False).astype(bool)).sum()
        )
        rows.append(
            {
                "domain": name,
                "full_length_range": f"{start}-{end}",
                "n_residues_in_domain": n_total,
                "n_trastuzumab_footprint": n_tras_footprint,
                "n_pertuzumab_footprint": n_pert_footprint,
                "n_any_current_footprint": n_any_footprint,
                "pct_domain_covered_by_current_prior": round(100.0 * n_any_footprint / n_total, 1) if n_total else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def coverage_gap_headline(catalog: pd.DataFrame, prior: pd.DataFrame) -> dict:
    """The headline number: of every real epitope residue this project has
    ground truth for (pooled across all 5 known VHH poses), what fraction
    falls in a domain (I or III) the current structural prior assigns zero
    footprint mass to at all - regardless of whether that specific residue
    happens to sit under the dilated footprint."""
    all_epitope_residues: set = set()
    for residues in catalog["true_epitope_full_length_residues"]:
        all_epitope_residues.update(residues)

    prior_by_id = prior.set_index("residue_id")
    footprint_any = (
        prior_by_id["trastuzumab_footprint"].fillna(False).astype(bool)
        | prior_by_id["pertuzumab_footprint"].fillna(False).astype(bool)
    )

    n_total = len(all_epitope_residues)
    n_in_I_or_III = sum(
        1 for r in all_epitope_residues if domain_for_full_length_residue(r) in ("Domain I", "Domain III")
    )
    n_uncovered_by_prior = sum(1 for r in all_epitope_residues if not footprint_any.get(r, False))
    n_in_I_or_III_and_uncovered = sum(
        1
        for r in all_epitope_residues
        if domain_for_full_length_residue(r) in ("Domain I", "Domain III") and not footprint_any.get(r, False)
    )
    return {
        "n_distinct_real_epitope_residues_pooled": n_total,
        "n_in_domain_I_or_III": n_in_I_or_III,
        "pct_in_domain_I_or_III": round(100.0 * n_in_I_or_III / n_total, 1) if n_total else float("nan"),
        "n_uncovered_by_current_footprint_prior": n_uncovered_by_prior,
        "pct_uncovered_by_current_footprint_prior": round(100.0 * n_uncovered_by_prior / n_total, 1) if n_total else float("nan"),
        "n_in_domain_I_or_III_and_uncovered": n_in_I_or_III_and_uncovered,
    }


def write_catalog_markdown(catalog: pd.DataFrame) -> None:
    lines = [
        "# HER2-nanobody real epitope catalog (Phase 10, Task 10.2)",
        "",
        "Every genuine camelid VHH-HER2 co-complex in the PDB as of 2026-08-17",
        "(search trail: `her2_structure_search.md`). True epitope = 4.5 A",
        "heavy-atom contacts (`src.priors.compute_contact_residues`), mapped to",
        "P04626 full-length numbering (G2b) via real pairwise sequence",
        "alignment to 1N8Z chain C, not assumed identical numbering.",
        "",
        "| VHH | PDB | deposit date | CLEAN? | source species | epitope residues (full-length) | n | domain(s) | alignment identity |",
        "|---|---|---|---|---|---|---:|---|---:|",
    ]
    for _, row in catalog.iterrows():
        residues = row["true_epitope_full_length_residues"]
        residues_str = ", ".join(map(str, residues)) if len(residues) <= 25 else f"{residues[:25]}... (+{len(residues)-25} more)"
        lines.append(
            f"| {row['external_id']} | {row['pdb4']} | {row['deposit_date']} | {row['clean_status']} | "
            f"{row['source_species']} | {residues_str} | {row['n_epitope_residues']} | "
            f"{', '.join(row['epitope_domains'])} | {row['alignment_identity_to_1n8z']:.4f} |"
        )
    lines.append("")
    CATALOG_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_coverage_markdown(coverage_by_domain: pd.DataFrame, headline: dict) -> None:
    lines = [
        "# Domain coverage audit (Phase 10, Task 10.3)",
        "",
        "Current structural prior footprints (`data/reference/her2_residue_prior.parquet`,",
        "P04626 full-length numbering, G2b) vs. the real epitope catalog built in Task 10.2.",
        "",
        "## Current prior coverage by domain",
        "",
        "| Domain | full-length range | residues in domain | trastuzumab footprint | pertuzumab footprint | any current footprint | % domain covered |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in coverage_by_domain.iterrows():
        lines.append(
            f"| {row['domain']} | {row['full_length_range']} | {row['n_residues_in_domain']} | "
            f"{row['n_trastuzumab_footprint']} | {row['n_pertuzumab_footprint']} | "
            f"{row['n_any_current_footprint']} | {row['pct_domain_covered_by_current_prior']}% |"
        )
    lines += [
        "",
        "## Headline: real-epitope-mass coverage gap",
        "",
        f"- Pooled distinct real epitope residues across all 5 known HER2-VHH poses: **{headline['n_distinct_real_epitope_residues_pooled']}**",
        f"- Of those, in Domain I or III (current prior has zero footprint mass there by construction): "
        f"**{headline['n_in_domain_I_or_III']} ({headline['pct_in_domain_I_or_III']}%)**",
        f"- Of those, NOT covered by any current trastuzumab/pertuzumab footprint residue: "
        f"**{headline['n_uncovered_by_current_footprint_prior']} ({headline['pct_uncovered_by_current_footprint_prior']}%)**",
        f"- In Domain I/III AND uncovered (the strict headline number): **{headline['n_in_domain_I_or_III_and_uncovered']}**",
        "",
    ]
    COVERAGE_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.phase10_domain_coverage")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    catalog = build_catalog()
    catalog.to_csv(CATALOG_CSV_PATH, index=False)
    write_catalog_markdown(catalog)

    prior = pd.read_parquet(PRIOR_PATH)
    coverage_by_domain = prior_coverage_by_domain(prior)
    headline = coverage_gap_headline(catalog, prior)
    write_coverage_markdown(coverage_by_domain, headline)

    print(catalog[["external_id", "pdb4", "n_epitope_residues", "epitope_domains"]].to_string(index=False))
    print()
    print(coverage_by_domain.to_string(index=False))
    print()
    print(headline)
    print(f"\nWrote {CATALOG_CSV_PATH}, {CATALOG_MD_PATH}, {COVERAGE_MD_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
