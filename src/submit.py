"""
Builds and validates SEPIQ 2026 submission CSVs.

The CSV schema below is PROVISIONAL. As of 2026-07-25 (see docs/gates.md):
G5 is resolved (Track A metric is PR AUC, i.e. rank-based scoring of
per-residue probabilities, which is consistent with the epitope_prob column
below). G2b (residue numbering) is now RESOLVED as of 2026-08-16 - the
organizers emailed the exact HER2 antigen construct (P04626 full-length
numbering, signal peptide included); see src/her2_numbering.py and
reports/g2b_closure.md. The submission file FORMAT/schema itself (columns,
delimiter, file naming) remains unpublished separately from numbering - no
submission template or example has been published by the challenge
organizers yet ("submission templates: to be added"). Do not treat this
schema as final; it exists so the rest of the pipeline has something
concrete to target and validate against. Swap it in one place once a real
spec exists.

Target IDs in configs/targets.yaml are now the real, publicly listed
challenge clone IDs (ONU11/13/23/24/429) rather than placeholders, but see
docs/gates.md G6 for why that list itself is still provisional (5 clones
published, not the 7 assumed in the roadmap).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from rich.console import Console
from rich.table import Table

from src.her2_numbering import get_residue_ids

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS_PATH = REPO_ROOT / "configs" / "targets.yaml"
DEFAULT_OUT = REPO_ROOT / "submissions" / "latest.csv"
PRIOR_PATH = REPO_ROOT / "data" / "reference" / "her2_residue_prior.parquet"

# Phase 7 Task 1 bin-to-footprint projection weights: reasoned, not fit.
# Fitting these against held-out VHH structures (README S"Phase 9") needs
# ~15+ targets with known structure; this project has at most 4 (the blind
# targets that happen to carry real competition labels, see
# src/bin_classifier.py's module docstring) so weights are set by reasoning
# and documented rather than "fit" on 4 points. Trastuzumab/Pertuzumab
# footprints get equal weight (both competitors clear ~perfect leave-target-out
# direction accuracy per Task 1's validation report); the background floor
# gets a smaller weight so it nudges rather than swamps the two structural
# terms.
FOOTPRINT_WEIGHT_TRASTUZUMAB = 0.4
FOOTPRINT_WEIGHT_PERTUZUMAB = 0.4
FOOTPRINT_WEIGHT_BACKGROUND = 0.2

# Spread discipline (README S9): hedge exposed-residue probabilities away
# from the extremes rather than let a single tree-ensemble vote saturate
# them; buried residues are exempt and stay hard-masked at 0.0.
EXPOSED_PROB_FLOOR = 0.01
EXPOSED_PROB_CEILING = 0.95

# PROVISIONAL submission schema (columns/format only - residue numbering
# itself is resolved, see src/her2_numbering.py). Replace once a real
# submission template or example file is published (none exists yet).
SUBMISSION_COLUMNS = ["vhh_id", "residue_index", "epitope_prob"]

# Deliberately uninformative uniform placeholder probability, not a prediction.
NULL_PROB = 0.5


def load_targets() -> list[str]:
    with open(TARGETS_PATH, "r") as f:
        config = yaml.safe_load(f)
    return list(config["targets"])


def build_null_submission() -> pd.DataFrame:
    """Build a format-valid dummy submission: uniform epitope_prob for every
    (target, residue) pair. Deliberately carries zero predictive signal."""
    targets = load_targets()
    residue_ids = get_residue_ids()
    rows = [
        {"vhh_id": vhh_id, "residue_index": residue_id, "epitope_prob": NULL_PROB}
        for vhh_id in targets
        for residue_id in residue_ids
    ]
    return pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)


def load_prior() -> pd.DataFrame:
    """Load the Task 0 composite HER2 residue prior, with a clear error if absent."""
    if not PRIOR_PATH.exists():
        raise FileNotFoundError(
            f"{PRIOR_PATH} not found. Build it first: python -m src.priors --build"
        )
    return pd.read_parquet(PRIOR_PATH)


def build_from_prior_submission() -> pd.DataFrame:
    """Phase 7 Task 1: bin classifier -> footprint -> per-residue probability.

    For VHH v and HER2 residue r:

        score(r, v) = w_tras * P(competes_trastuzumab | v) * trastuzumab_footprint(r)
                    + w_pert * P(competes_pertuzumab | v) * pertuzumab_footprint(r)
                    + w_bg   * background_prior(r)

    masked by the hard exposure mask (buried residues forced to 0.0
    regardless of the above), then clipped to
    [EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING] for exposed residues only
    (spread discipline). RabMAb is deliberately absent from this formula:
    Task 0 found it has no structural footprint to weight (no co-structure),
    so its bin-classifier probability has nothing to multiply against here -
    it is reported by `src.bin_classifier` but not consumed by this
    projection. This is the structural floor (no docking) - see
    `reports/phase7/README.md` for how it compares to the docking route.

    Raises:
        FileNotFoundError: If the prior (`python -m src.priors --build`) or
            the bin classifier checkpoints (`python -m src.bin_classifier
            --train`) have not been built yet.
    """
    from src import bin_classifier

    prior = load_prior()
    predictions = bin_classifier.score_targets_from_checkpoints()

    background_fallback = prior["background_prior"].mean()
    background_filled = prior["background_prior"].fillna(background_fallback)
    exposure_mask = prior["exposure_mask"].to_numpy()
    residue_ids = prior["residue_id"].to_numpy()

    rows = []
    id_column = bin_classifier.ID_COLUMN
    for _, target_row in predictions.iterrows():
        vhh_id = target_row[id_column]
        p_tras = target_row["p_compete_Trastuzumab"]
        p_pert = target_row["p_compete_Pertuzumab"]

        raw_score = (
            FOOTPRINT_WEIGHT_TRASTUZUMAB * p_tras * prior["trastuzumab_footprint"]
            + FOOTPRINT_WEIGHT_PERTUZUMAB * p_pert * prior["pertuzumab_footprint"]
            + FOOTPRINT_WEIGHT_BACKGROUND * background_filled
        ).to_numpy()

        clipped = np.clip(raw_score, EXPOSED_PROB_FLOOR, EXPOSED_PROB_CEILING)
        final_score = np.where(exposure_mask > 0, clipped, 0.0)

        for residue_id, prob in zip(residue_ids, final_score):
            rows.append({"vhh_id": vhh_id, "residue_index": int(residue_id), "epitope_prob": float(prob)})

    return pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)


def validate_submission(df: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Pure assertion suite for the provisional submission schema.

    Returns a list of (check_name, ok, detail) tuples. Does not raise; callers
    (CLI or tests) decide how to act on failures.
    """
    results: list[tuple[str, bool, str]] = []

    # 1. Required columns present and no extras.
    actual_columns = list(df.columns)
    columns_ok = actual_columns == SUBMISSION_COLUMNS
    results.append((
        "required_columns",
        columns_ok,
        "OK" if columns_ok else f"expected {SUBMISSION_COLUMNS}, got {actual_columns}",
    ))

    # Remaining checks assume the columns needed below are present.
    has_core_columns = set(SUBMISSION_COLUMNS).issubset(df.columns)
    if not has_core_columns:
        results.append(("targets_present", False, "skipped: missing required columns"))
        results.append(("residue_coverage", False, "skipped: missing required columns"))
        results.append(("no_duplicate_rows", False, "skipped: missing required columns"))
        results.append(("epitope_prob_range", False, "skipped: missing required columns"))
        return results

    expected_targets = set(load_targets())
    expected_residues = set(get_residue_ids())

    # 2. Every target ID appears; no unexpected VHH IDs.
    actual_targets = set(df["vhh_id"])
    missing_targets = expected_targets - actual_targets
    unexpected_targets = actual_targets - expected_targets
    targets_ok = not missing_targets and not unexpected_targets
    detail_parts = []
    if missing_targets:
        detail_parts.append(f"missing targets: {sorted(missing_targets)}")
    if unexpected_targets:
        detail_parts.append(f"unexpected targets: {sorted(unexpected_targets)}")
    results.append(("targets_present", targets_ok, "OK" if targets_ok else "; ".join(detail_parts)))

    # 3. For each target: residue_index set == get_residue_ids() exactly.
    coverage_ok = True
    coverage_detail = []
    for target in sorted(expected_targets):
        target_residues = set(df.loc[df["vhh_id"] == target, "residue_index"])
        missing = expected_residues - target_residues
        extra = target_residues - expected_residues
        if missing or extra:
            coverage_ok = False
            if missing:
                coverage_detail.append(f"{target} missing {len(missing)} residues")
            if extra:
                coverage_detail.append(f"{target} has {len(extra)} out-of-range/extra residues")
    results.append((
        "residue_coverage",
        coverage_ok,
        "OK" if coverage_ok else "; ".join(coverage_detail),
    ))

    # 4. No duplicate (vhh_id, residue_index) rows.
    dup_mask = df.duplicated(subset=["vhh_id", "residue_index"], keep=False)
    no_duplicates = not dup_mask.any()
    results.append((
        "no_duplicate_rows",
        no_duplicates,
        "OK" if no_duplicates else f"{int(dup_mask.sum())} duplicate rows found",
    ))

    # 5. epitope_prob is numeric, finite, within [0.0, 1.0].
    probs = pd.to_numeric(df["epitope_prob"], errors="coerce")
    finite_mask = np.isfinite(probs)
    in_range_mask = finite_mask & probs.between(0.0, 1.0)
    prob_ok = bool(in_range_mask.all()) if len(df) else True
    n_bad = int((~in_range_mask).sum())
    results.append((
        "epitope_prob_range",
        prob_ok,
        "OK" if prob_ok else f"{n_bad} rows with non-numeric/non-finite/out-of-[0,1] epitope_prob",
    ))

    return results


def _print_validation_table(console: Console, results: list[tuple[str, bool, str]]) -> bool:
    table = Table(title="Submission validation")
    table.add_column("Check")
    table.add_column("Result")
    table.add_column("Detail")

    all_ok = True
    for name, ok, detail in results:
        all_ok = all_ok and ok
        status = "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]"
        table.add_row(name, status, detail)

    console.print(table)
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.submit",
        description="Build and validate SEPIQ 2026 submission CSVs (provisional schema).",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--null", action="store_true", help="Write a format-valid dummy submission.")
    group.add_argument("--from-prior", action="store_true", help="Bin-classifier-to-footprint submission (Phase 7 Task 1).")
    group.add_argument("--validate", metavar="PATH", help="Validate an existing submission CSV.")
    parser.add_argument("--out", metavar="PATH", default=str(DEFAULT_OUT), help="Output path for --null/--from-prior.")

    args = parser.parse_args()
    console = Console()

    if args.null:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = build_null_submission()
        df.to_csv(out_path, index=False)
        logger.info(f"Wrote null submission with {len(df)} rows to {out_path}")
        console.print(f"[bold green]Wrote null submission[/bold green] ({len(df)} rows) to {out_path}")
        return 0

    if args.from_prior:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = build_from_prior_submission()
        df.to_csv(out_path, index=False)
        logger.info(f"Wrote prior-based submission with {len(df)} rows to {out_path}")
        console.print(f"[bold green]Wrote prior-based submission[/bold green] ({len(df)} rows) to {out_path}")
        return 0

    if args.validate:
        path = Path(args.validate)
        logger.info(f"Validating submission at {path}")
        df = pd.read_csv(path)
        results = validate_submission(df)
        all_ok = _print_validation_table(console, results)
        if all_ok:
            console.print("[bold green]All checks passed.[/bold green]")
            return 0
        console.print("[bold red]One or more checks failed.[/bold red]")
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
