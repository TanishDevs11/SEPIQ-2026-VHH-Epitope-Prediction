"""Phase 7 external validation, Task 2: CLAIM A verdict.

Aggregates `harness.py`'s per-complex results into the properly-powered
answer to the question Phase 8A's HER2-only docking thesis test
(`src/structure/dock.py`) could only ask at n=3-7: does restraint-guided
placement recover more of the true epitope than blind placement, across a
large and diverse set of real nanobody-antigen complexes? Uses the exact
same evaluation discipline as `dock.py::print_thesis_verdict` (mean PR-AUC
per arm, sign test on win rate, far-bucket-first per the Phase 6
carry-forward that mean-level-only comparisons can hide the real signal) -
mirrored deliberately, not reimplemented differently, so the two results
are comparable.

Two stratification axes, both requested by the task:
  - **nanobody-to-training distance**: max 3-mer Jaccard identity of each
    external VHH sequence to this project's OWN labeled SEPIQ corpus
    (`src.generalization_probe.nearest_neighbor_identity`, the same
    function `dock.py` uses for its own far/near split). This measures how
    far a REAL, working nanobody-antigen pair sits from what this
    project's SEPIQ-trained components have seen - not how far the antigen
    is from HER2.
  - **antigen novelty**: MMseqs2 cluster size (`cluster_size`, from Task 0)
    as a proxy - a singleton or small cluster is a one-off structural
    target; a large cluster (dominated by the GPCR-chaperone confound
    documented in the original audit's Task 1) is a heavily-repeated
    structural-biology workhorse, not a novel epitope-recognition case.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from src.clustering import load_labeled_sequences_stripped
from src.generalization_probe import nearest_neighbor_identity

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "reports" / "phase7_external"
HARNESS_RESULTS_PATH = RESULTS_DIR / "external_epitope_recovery.csv"
CLAIM_A_RESULTS_PATH = RESULTS_DIR / "claim_a_stratified_results.csv"
CLAIM_A_SUMMARY_PATH = RESULTS_DIR / "claim_a_summary.md"


def load_scored_results() -> pd.DataFrame:
    df = pd.read_csv(HARNESS_RESULTS_PATH)
    return df[df["status"] == "OK"].reset_index(drop=True)


def attach_nn_identity(df: pd.DataFrame) -> pd.DataFrame:
    train = load_labeled_sequences_stripped()
    train_sequences = train["sequence"].reset_index(drop=True)
    df = df.copy()
    df["nn_identity"] = nearest_neighbor_identity(df["vhh_sequence"], train_sequences)
    return df


def attach_buckets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("nn_identity").reset_index(drop=True)
    n = len(df)
    df["training_distance_bucket"] = "near"
    df.loc[df.index < n // 2, "training_distance_bucket"] = "far"

    df = df.sort_values("cluster_size").reset_index(drop=True)
    df["antigen_novelty_bucket"] = "common"
    df.loc[df.index < n // 2, "antigen_novelty_bucket"] = "novel"
    return df


def sign_test_report(label: str, subset: pd.DataFrame) -> dict:
    n = len(subset)
    if n == 0:
        return {"bucket": label, "n": 0}
    a9_wins = int((subset["pr_auc_A9_restrained"] > subset["pr_auc_A8_unrestrained"]).sum())
    ties = int((subset["pr_auc_A9_restrained"] == subset["pr_auc_A8_unrestrained"]).sum())
    test = binomtest(a9_wins, n, 0.5)
    return {
        "bucket": label,
        "n": n,
        "mean_pr_auc_A8": subset["pr_auc_A8_unrestrained"].mean(),
        "mean_pr_auc_A9": subset["pr_auc_A9_restrained"].mean(),
        "mean_precision_at_k_A8": subset["precision_at_k_A8"].mean(),
        "mean_precision_at_k_A9": subset["precision_at_k_A9"].mean(),
        "mean_dockq_style_A8": subset["dockq_style_A8"].mean(),
        "mean_dockq_style_A9": subset["dockq_style_A9"].mean(),
        "a9_wins": a9_wins,
        "ties": ties,
        "n_compared": n - ties,
        "sign_test_p": test.pvalue,
    }


def run_claim_a() -> pd.DataFrame:
    scored = load_scored_results()
    scored = attach_nn_identity(scored)
    scored = attach_buckets(scored)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(CLAIM_A_RESULTS_PATH, index=False)

    rows = [sign_test_report("ALL scorable complexes", scored)]
    for bucket in ("far", "near"):
        rows.append(sign_test_report(f"training-distance = {bucket}", scored[scored["training_distance_bucket"] == bucket]))
    for bucket in ("novel", "common"):
        rows.append(sign_test_report(f"antigen-novelty = {bucket}", scored[scored["antigen_novelty_bucket"] == bucket]))

    summary = pd.DataFrame(rows)
    return summary


def write_summary_markdown(summary: pd.DataFrame, n_total: int) -> None:
    lines = [
        "# Task 2 -- CLAIM A verdict: docking-machinery generalization",
        "",
        f"n={n_total} scorable external nanobody-antigen complexes "
        "(Task 0's cluster representatives that survived scorability filtering).",
        "",
        "| bucket | n | mean PR-AUC A8 | mean PR-AUC A9 | mean prec@k A8 | mean prec@k A9 | mean DockQ-style A8 | mean DockQ-style A9 | A9 wins | sign-test p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        if row["n"] == 0:
            lines.append(f"| {row['bucket']} | 0 | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {row['bucket']} | {int(row['n'])} | {row['mean_pr_auc_A8']:.4f} | {row['mean_pr_auc_A9']:.4f} | "
            f"{row['mean_precision_at_k_A8']:.4f} | {row['mean_precision_at_k_A9']:.4f} | "
            f"{row['mean_dockq_style_A8']:.4f} | {row['mean_dockq_style_A9']:.4f} | "
            f"{int(row['a9_wins'])}/{int(row['n_compared'])} | {row['sign_test_p']:.4f} |"
        )
    CLAIM_A_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.external_validation.claim_a")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 1

    summary = run_claim_a()
    n_total = int(summary.loc[summary["bucket"] == "ALL scorable complexes", "n"].iloc[0])
    write_summary_markdown(summary, n_total)
    print(summary.to_string(index=False))
    print(f"\nWrote {CLAIM_A_RESULTS_PATH} and {CLAIM_A_SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
