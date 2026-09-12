#!/usr/bin/env python

"""Experiment 1 – CDR feature representation ablation.

Generates the eight feature arms (A‑H) as described in the user request,
runs the existing Phase‑4 model sweep on them (using the exact hyper‑parameters
and random seed), and writes a development‑only summary to
`reports/improvement_exp1/experiment1_results.csv`.

The script does **not** touch any historical Phase‑4 results, does not
train on fold 0, and does not perform any hyper‑parameter tuning.

CAUTION - dev-CV is optimistic (documented project finding, see
`reports/phase4/` and the frozen-test vs. cv_pool gap): the baselines
hardcoded below (Pertuzumab mean ~0.976, Trastuzumab mean ~0.968) are
folds-1-4 dev numbers, not the frozen-test numbers the project actually
reports (0.935/0.946). This harness's GO/NO_GO verdict is dev-CV-only and
must NOT be used by itself to promote a feature arm into the deployed
submission - any GO here still needs to be re-checked against frozen fold 0
(`fold == "frozen_test"`, never used for selection here) before adoption.
"""

import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np

from src import model_sweep, features as feat_engineering
from src import cdr_features
from src.clustering import ID_COLUMN

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "reports" / "improvement_exp1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load data and build base feature arms
# ---------------------------------------------------------------------------
labels = model_sweep.load_labels_with_features()  # includes stripped sequences

# Whole‑sequence numeric features (baseline)
whole_seq = feat_engineering.build_feature_dataframe(labels)

# Full CDR feature arm (used for baseline comparison)
full_cdr = cdr_features.build_cdr_feature_dataframe(labels[[ID_COLUMN]])

# Helper to select columns belonging to a specific CDR
def cdr_columns(prefix: str) -> list[str]:
    return [c for c in full_cdr.columns if c.startswith(f"{prefix}_")]

cdr1_cols = cdr_columns("cdr1")
cdr2_cols = cdr_columns("cdr2")
cdr3_cols = cdr_columns("cdr3")

# ---------------------------------------------------------------------------
# Construct the eight feature arms (A‑H)
# ---------------------------------------------------------------------------
feature_arms: dict[str, pd.DataFrame] = {}

# A – whole_sequence only
feature_arms["A"] = whole_seq.copy()

# B – whole_sequence + CDR1
feature_arms["B"] = pd.concat([whole_seq, full_cdr[cdr1_cols]], axis=1)

# C – whole_sequence + CDR2
feature_arms["C"] = pd.concat([whole_seq, full_cdr[cdr2_cols]], axis=1)

# D – whole_sequence + CDR3
feature_arms["D"] = pd.concat([whole_seq, full_cdr[cdr3_cols]], axis=1)

# E – whole_sequence + CDR1 + CDR2
feature_arms["E"] = pd.concat([whole_seq, full_cdr[cdr1_cols + cdr2_cols]], axis=1)

# F – whole_sequence + CDR1 + CDR3
feature_arms["F"] = pd.concat([whole_seq, full_cdr[cdr1_cols + cdr3_cols]], axis=1)

# G – whole_sequence + CDR2 + CDR3
feature_arms["G"] = pd.concat([whole_seq, full_cdr[cdr2_cols + cdr3_cols]], axis=1)

# H – whole_sequence + CDR1 + CDR2 + CDR3 (full CDR arm)
feature_arms["H"] = pd.concat([whole_seq, full_cdr[cdr1_cols + cdr2_cols + cdr3_cols]], axis=1)

# ---------------------------------------------------------------------------
# Run the sweep (this will also compute frozen_test rows – we will drop them later)
# ---------------------------------------------------------------------------
per_fold_results = model_sweep.run_sweep(labels, feature_arms)

# Save the raw per‑fold CSV for reproducibility (optional)
raw_path = RESULTS_DIR / "raw_per_fold.csv"
per_fold_results.to_csv(raw_path, index=False)

# ---------------------------------------------------------------------------
# Baseline locked results (from the historical run)
# ---------------------------------------------------------------------------
# Pertuzumab – LightGBM whole_sequence_plus_cdr (arm H)
PERTUZUMAB_BASELINE = {
    "fold1": 0.9956106744,
    "fold2": 0.9851857239,
    "fold3": 0.9656197669,
    "fold4": 0.9581668452,
    "mean": 0.9761457526,
}
# Trastuzumab – RandomForest whole_sequence_plus_cdr (arm H)
TRASTUZUMAB_BASELINE = {
    "fold1": 0.9905484188585888,
    "fold2": 0.9726469988212115,
    "fold3": 0.923921476245865,
    "fold4": 0.9736241492504272,
    "mean": 0.9682386006,
}

# Helper to compute stats for a subset of rows (no frozen_test)
def compute_stats(df: pd.DataFrame) -> dict:
    pr = df["pr_auc"].values
    return {
        "mean": float(np.mean(pr)),
        "std_ddof1": float(np.std(pr, ddof=1)),
        "min": float(np.min(pr)),
        "folds": pr.tolist(),
    }

# ---------------------------------------------------------------------------
# Assemble result table
# ---------------------------------------------------------------------------
rows = []
for competitor, model_name, baseline_dict in [
    ("Pertuzumab", "lightgbm", PERTUZUMAB_BASELINE),
    ("Pertuzumab", "random_forest", PERTUZUMAB_BASELINE),
    ("Trastuzumab", "random_forest", TRASTUZUMAB_BASELINE),
    ("Trastuzumab", "lightgbm", TRASTUZUMAB_BASELINE),
]:
    for arm_key in sorted(feature_arms.keys()):
        mask = (
            (per_fold_results["competitor"] == competitor)
            & (per_fold_results["model"] == model_name)
            & (per_fold_results["feature_arm"] == arm_key)
            & (per_fold_results["fold"] != "frozen_test")
        )
        sub = per_fold_results[mask]
        if sub.empty:
            continue
        stats = compute_stats(sub)
        beats = sum(
            sub.iloc[i]["pr_auc"] > baseline_dict[f"fold{i+1}"]
            for i in range(4)
        )
        delta = stats["mean"] - baseline_dict["mean"]
        rows.append({
            "target": competitor,
            "feature_arm": arm_key,
            "model": model_name,
            "fold1": stats["folds"][0],
            "fold2": stats["folds"][1],
            "fold3": stats["folds"][2],
            "fold4": stats["folds"][3],
            "mean_pr_auc": stats["mean"],
            "std_ddof1": stats["std_ddof1"],
            "min_fold": stats["min"],
            "delta_vs_locked_baseline": delta,
            "folds_beating_baseline": beats,
        })

results_df = pd.DataFrame(rows)

# Save compact table
out_path = RESULTS_DIR / "experiment1_results.csv"
results_df.to_csv(out_path, index=False)

# ---------------------------------------------------------------------------
# Determine best development arm per competitor (max mean PR‑AUC)
# ---------------------------------------------------------------------------
best_rows = []
if not results_df.empty:
    for competitor in results_df["target"].unique():
        comp_df = results_df[results_df["target"] == competitor]
        best = comp_df.loc[comp_df["mean_pr_auc"].idxmax()]
        best_rows.append(best)

best_df = pd.DataFrame(best_rows)
best_path = RESULTS_DIR / "best_per_target.csv"
best_df.to_csv(best_path, index=False)

# ---------------------------------------------------------------------------
# Verdict – apply selection rules
# ---------------------------------------------------------------------------

def passes_rules(row: pd.Series) -> bool:
    # 1. mean exceeds locked baseline by at least 0.001
    baseline = PERTUZUMAB_BASELINE if row["target"] == "Pertuzumab" else TRASTUZUMAB_BASELINE
    if row["mean_pr_auc"] < baseline["mean"] + 0.001:
        return False
    # 2. not driven by a single fold – require at least 2 folds beating baseline
    if row["folds_beating_baseline"] < 2:
        return False
    # 3. Prefer at least 3/4 folds improve, otherwise worst‑fold improvement >= 0.001
    if row["folds_beating_baseline"] >= 3:
        return True
    # worst‑fold improvement check
    worst_fold = min(row["fold1"], row["fold2"], row["fold3"], row["fold4"])
    worst_baseline = min(baseline["fold1"], baseline["fold2"], baseline["fold3"], baseline["fold4"])
    return (worst_fold - worst_baseline) >= 0.001

GO = any(passes_rules(r) for _, r in results_df.iterrows())
verdict = "GO" if GO else "NO_GO"

# ---------------------------------------------------------------------------
# Write summary file
# ---------------------------------------------------------------------------
summary_path = RESULTS_DIR / "summary.txt"
with open(summary_path, "w") as f:
    f.write("FROZEN_FOLD_ACCESSED = NO\n")
    f.write(f"EXPERIMENT_1_VERDICT = {verdict}\n")
    f.write(
        "NOTE: verdict is dev-CV (folds 1-4) only, computed against dev-CV\n"
        "baselines that run optimistic relative to this project's frozen-test\n"
        "numbers. A GO here is a candidate for further work, not a submission\n"
        "change - it must be re-checked against frozen fold 0 before any\n"
        "feature arm from this harness is adopted.\n"
    )
    for _, best in best_df.iterrows():
        if best["target"] == "Pertuzumab":
            f.write(f"BEST_PERTUZUMAB_DEV = {best['feature_arm']}\n")
            f.write(f"PERTUZUMAB_DELTA = {best['delta_vs_locked_baseline']:.6f}\n")
        else:
            f.write(f"BEST_TRASTUZUMAB_DEV = {best['feature_arm']}\n")
            f.write(f"TRASTUZUMAB_DELTA = {best['delta_vs_locked_baseline']:.6f}\n")

print(f"Experiment 1 completed. Results written to {out_path}")
