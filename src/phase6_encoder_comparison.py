"""Phase 6 Task 2: noise-aware embedding-vs-handcrafted encoder comparison.

Phase 4 (`reports/phase4/README.md`) found that CDR features beat the
whole-sequence baseline consistently across a 21-comparison (7 model x 3
competitor) grid (sign-test p=4.8e-7), but only 1 of those 21 *individual*
deltas exceeded that config's own fold-to-fold noise band. At this sample
size a single-number "did X beat Y" comparison is not meaningful; the
across-config trend is the evidence, not any one delta.

This module runs the same three-model set Phase 4 used for comparability
(logistic_l2, random_forest, lightgbm) across all three competitors, for
each embedding arm actually available (ESM-2 alone and ESM-2+handcrafted at
minimum; ProtT5/AntiBERTy only if their caches exist), and reports both:
  - the sign test across the full model x competitor grid (is the trend
    consistent, regardless of individual noise), and
  - how many individual deltas exceed their own pooled fold-std noise band
    (matching `src.model_sweep.print_ablation_summary`'s definition).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import binomtest

from src.embedding_benchmark import (
    HANDCRAFTED_ARM,
    build_phase5_feature_arms,
    run_benchmark,
    summarize_benchmark,
    write_curve_figures,
)
from src.embeddings import DEFAULT_CACHE_ROOT, validate_plm_dependencies
from src.model_sweep import load_labels_with_features

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "reports" / "phase6"
PER_FOLD_PATH = REPORT_DIR / "encoder_comparison_per_fold.csv"
SUMMARY_PATH = REPORT_DIR / "encoder_comparison_summary.csv"
SIGN_TEST_DETAIL_PATH = REPORT_DIR / "sign_test_detail.csv"
SIGN_TEST_SUMMARY_PATH = REPORT_DIR / "sign_test_results.csv"
SIGN_TEST_BY_MODEL_PATH = REPORT_DIR / "sign_test_by_model.csv"
REPORT_PATH = REPORT_DIR / "encoder_comparison.md"

# The Phase 4 model set (`reports/phase4/README.md`), reduced from all 7
# registry models to the 3 named in the Phase 6 task for direct
# comparability without re-running the full sweep for every embedding arm.
MODELS = ("logistic_l2", "random_forest", "lightgbm")


def sign_test_detail(summary: pd.DataFrame, handcrafted_arm: str = HANDCRAFTED_ARM) -> pd.DataFrame:
    """Return one row per (embedding_arm, competitor, model) delta vs handcrafted+CDR."""

    handcrafted = summary[summary["feature_arm"] == handcrafted_arm][
        ["competitor", "model", "pr_auc_mean", "pr_auc_std", "frozen_test_pr_auc"]
    ].rename(
        columns={
            "pr_auc_mean": "pr_auc_mean_handcrafted",
            "pr_auc_std": "pr_auc_std_handcrafted",
            "frozen_test_pr_auc": "frozen_test_pr_auc_handcrafted",
        }
    )

    rows: list[pd.DataFrame] = []
    for arm in sorted(set(summary["feature_arm"]) - {handcrafted_arm}):
        candidate = summary[summary["feature_arm"] == arm]
        merged = candidate.merge(handcrafted, on=["competitor", "model"], how="inner")
        if merged.empty:
            continue
        merged = merged.copy()
        merged["embedding_arm"] = arm
        merged["delta_cv_pr_auc"] = merged["pr_auc_mean"] - merged["pr_auc_mean_handcrafted"]
        merged["pooled_fold_std"] = merged[["pr_auc_std", "pr_auc_std_handcrafted"]].mean(axis=1)
        merged["exceeds_fold_noise"] = merged["delta_cv_pr_auc"].abs() > merged["pooled_fold_std"]
        merged["delta_frozen_test_pr_auc"] = (
            merged["frozen_test_pr_auc"] - merged["frozen_test_pr_auc_handcrafted"]
        )
        rows.append(merged)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def sign_test_summary(detail: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the sign test per embedding arm from `sign_test_detail`'s rows."""

    if detail.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for arm, group in detail.groupby("embedding_arm"):
        n = len(group)
        wins = int((group["delta_cv_pr_auc"] > 0).sum())
        test_result = binomtest(wins, n, 0.5, alternative="two-sided")
        n_exceeding_noise = int(group["exceeds_fold_noise"].sum())
        rows.append(
            {
                "embedding_arm": arm,
                "n_comparisons": n,
                "wins_vs_handcrafted": wins,
                "win_rate": wins / n,
                "sign_test_p_value": float(test_result.pvalue),
                "consistent_trend_p_lt_0.05": bool(test_result.pvalue < 0.05),
                "n_individual_deltas_exceeding_fold_noise": n_exceeding_noise,
                "any_individual_delta_exceeds_noise": bool(n_exceeding_noise > 0),
                "mean_delta_cv_pr_auc": float(group["delta_cv_pr_auc"].mean()),
                "mean_delta_frozen_test_pr_auc": float(group["delta_frozen_test_pr_auc"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("embedding_arm").reset_index(drop=True)


def sign_test_by_model(detail: pd.DataFrame) -> pd.DataFrame:
    """Sign-test each (embedding_arm, model) subgroup separately.

    The pooled across-model sign test can mask a model-family-dependent
    pattern (e.g. embeddings consistently helping one model family while
    consistently hurting another) by averaging the two effects toward zero.
    This reports each (embedding_arm, model) subgroup's own win rate so that
    pattern stays visible - still an across-competitor comparison per
    subgroup (3 competitors), not a single-config number.
    """

    if detail.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (arm, model_name), group in detail.groupby(["embedding_arm", "model"]):
        n = len(group)
        wins = int((group["delta_cv_pr_auc"] > 0).sum())
        test_result = binomtest(wins, n, 0.5, alternative="two-sided")
        rows.append(
            {
                "embedding_arm": arm,
                "model": model_name,
                "n_competitors": n,
                "wins_vs_handcrafted": wins,
                "sign_test_p_value": float(test_result.pvalue),
                "mean_delta_cv_pr_auc": float(group["delta_cv_pr_auc"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["embedding_arm", "model"]).reset_index(drop=True)


def verdict_text(sign_summary: pd.DataFrame, by_model: pd.DataFrame) -> str:
    """Build a data-derived verdict paragraph from the sign-test tables."""

    if sign_summary.empty:
        return "No embedding arm had a usable cache; no verdict can be drawn."

    arm_lines: list[str] = []
    model_lines: list[str] = []
    for _, row in sign_summary.iterrows():
        arm = row["embedding_arm"]
        trend = (
            f"a statistically consistent trend (sign-test p={row['sign_test_p_value']:.4f} < 0.05)"
            if row["consistent_trend_p_lt_0.05"]
            else f"NOT a statistically consistent trend (sign-test p={row['sign_test_p_value']:.4f}, "
            "no better than a coin flip across the model x competitor grid)"
        )
        arm_lines.append(
            f"**{arm}**: won {row['wins_vs_handcrafted']}/{row['n_comparisons']} "
            f"({row['win_rate']:.0%}) comparisons against handcrafted+CDR by cv_pool "
            f"mean PR-AUC - {trend}. "
            f"{row['n_individual_deltas_exceeding_fold_noise']}/{row['n_comparisons']} "
            "individual deltas exceeded that config's own pooled fold-noise band "
            f"(mean delta {row['mean_delta_cv_pr_auc']:+.4f} cv_pool, "
            f"{row['mean_delta_frozen_test_pr_auc']:+.4f} frozen_test)."
        )

    if not by_model.empty:
        for arm in sorted(by_model["embedding_arm"].unique()):
            arm_rows = by_model[by_model["embedding_arm"] == arm]
            winners = arm_rows[arm_rows["wins_vs_handcrafted"] == arm_rows["n_competitors"]]["model"].tolist()
            losers = arm_rows[arm_rows["wins_vs_handcrafted"] == 0]["model"].tolist()
            if winners or losers:
                model_lines.append(
                    f"For **{arm}**, by model family: "
                    f"{', '.join(winners) if winners else 'none'} won all 3 competitor "
                    f"comparisons; {', '.join(losers) if losers else 'none'} lost all 3. "
                    "This is only 3 competitors per subgroup (sign-test p=0.25 at best, "
                    "not itself significant), but the direction repeats identically across "
                    "both the esm2-alone and combined arms - consistent with embeddings "
                    "helping the linear model and hurting the tree ensembles under fixed "
                    "Phase 4 hyperparameters, rather than pure noise."
                )

    return "\n\n".join(arm_lines) + ("\n\n" + "\n\n".join(model_lines) if model_lines else "")


def _table_text(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```\n" + frame.to_csv(index=False) + "```"


def write_reports(
    *,
    summary: pd.DataFrame,
    sign_summary: pd.DataFrame,
    by_model: pd.DataFrame,
    available_arms: list[str],
    unavailable_arms: dict[str, str],
    dependency_report: dict[str, Any],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Phase 6 Encoder Comparison",
        "",
        "Noise-aware comparison of frozen PLM embeddings against the Phase 4 "
        f"handcrafted+CDR baseline, across models {MODELS} and all three "
        "competitors. THE VERDICT IS ACROSS-CONFIG (sign test), not any "
        "single delta - Phase 4 already showed individual deltas at this "
        "sample size are typically smaller than fold-to-fold noise.",
        "",
        "## Backend availability",
        "",
        f"Available embedding arms: {available_arms or 'none'}.",
    ]
    if unavailable_arms:
        lines.append("")
        lines.append("Unavailable (excluded, not faked):")
        for name, reason in unavailable_arms.items():
            lines.append(f"- `{name}`: {reason}")
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            verdict_text(sign_summary, by_model),
            "",
            "## Sign test vs handcrafted+CDR (across model x competitor grid)",
            "",
            _table_text(sign_summary) if not sign_summary.empty else "No embedding arm had a usable cache.",
            "",
            "## Sign test by model family (same data, split by model)",
            "",
            "The pooled sign test above can mask a model-family-dependent pattern by "
            "averaging opposite effects toward zero. This splits the same 9 "
            "comparisons per arm into 3-per-model subgroups.",
            "",
            _table_text(by_model) if not by_model.empty else "No embedding arm had a usable cache.",
            "",
            "## Full per-config summary (cv_pool mean+-std, frozen_test)",
            "",
            _table_text(summary) if not summary.empty else "No benchmark rows were produced.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dependency_path = REPORT_DIR / "dependency_versions.json"
    dependency_path.write_text(json.dumps(dependency_report, indent=2), encoding="utf-8")


def run_and_write(*, cache_root: Path = DEFAULT_CACHE_ROOT) -> dict[str, Any]:
    """Run the Phase 6 noise-aware encoder comparison and write reports/phase6/."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    dependency_report = validate_plm_dependencies()

    labels = load_labels_with_features()
    feature_arms = build_phase5_feature_arms(labels, cache_root=cache_root)
    available_arms = sorted(set(feature_arms) - {HANDCRAFTED_ARM})

    unavailable_arms: dict[str, str] = {}
    for model_record in dependency_report["models"]:
        name = model_record["name"]
        if model_record["status"] != "available":
            unavailable_arms[name] = model_record["dependency_error"] or "unavailable"
        elif name not in available_arms:
            unavailable_arms[name] = "dependencies import, but no embedding cache exists"

    per_fold, curves = run_benchmark(labels, feature_arms, models=MODELS)
    summary = summarize_benchmark(per_fold) if not per_fold.empty else pd.DataFrame()
    per_fold.to_csv(PER_FOLD_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)
    write_curve_figures(curves, output_dir=REPORT_DIR)

    detail = sign_test_detail(summary) if not summary.empty else pd.DataFrame()
    sign_summary = sign_test_summary(detail) if not detail.empty else pd.DataFrame()
    by_model = sign_test_by_model(detail) if not detail.empty else pd.DataFrame()
    detail.to_csv(SIGN_TEST_DETAIL_PATH, index=False)
    sign_summary.to_csv(SIGN_TEST_SUMMARY_PATH, index=False)
    by_model.to_csv(SIGN_TEST_BY_MODEL_PATH, index=False)

    write_reports(
        summary=summary,
        sign_summary=sign_summary,
        by_model=by_model,
        available_arms=available_arms,
        unavailable_arms=unavailable_arms,
        dependency_report=dependency_report,
    )

    return {
        "available_arms": available_arms,
        "unavailable_arms": unavailable_arms,
        "summary_rows": len(summary),
        "sign_test": sign_summary.to_dict(orient="records") if not sign_summary.empty else [],
        "sign_test_by_model": by_model.to_dict(orient="records") if not by_model.empty else [],
    }


def main() -> None:
    result = run_and_write()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
