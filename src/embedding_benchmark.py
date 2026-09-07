"""Phase 5 PLM embedding benchmark against the Phase 4 baseline.

AntiBERTy/AbLang caveat (README.md Phase 6 section, `configs/
phase5_embeddings.yaml`): those models were trained on conventional paired
VH/VL antibody sequences, not camelid single-domain VHH sequences. Whatever
this benchmark measures for the ``antiberty`` arm is one data point in an
open comparison against ESM-2/ProtT5 (and, later, domain-adapted ESM-2) -
never treat a benchmark number here as evidence AntiBERTy "works" for VHHs.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.clustering import SEQUENCE_COLUMN
from src.embedding_cache import EmbeddingCache
from src.embeddings import DEFAULT_CACHE_ROOT, validate_plm_dependencies
from src.model_sweep import (
    COMPETITORS,
    CV_POOL_FOLDS,
    DEFAULT_SEED,
    FROZEN_TEST_FOLD,
    LABELS_PATH,
    build_feature_arms,
    load_labels_with_features,
)
from src.models import build_model

ANTIBERTY_VHH_TRANSFER_CAVEAT = (
    "AntiBERTy (and AbLang) were trained on conventional paired VH/VL "
    "antibody sequences, not camelid single-domain VHH sequences. Domain "
    "transfer to VHH is not assumed to work - this benchmark tests it, and "
    "a poor or a strong AntiBERTy result is a single data point in an open "
    "comparison against ESM-2/ProtT5, not evidence AntiBERTy is validated "
    "for VHHs."
)


REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "reports" / "phase5"
PHASE5_REPORT_PATH = REPO_ROOT / "reports" / "Phase5_Report.md"
PER_FOLD_RESULTS_PATH = REPORT_DIR / "plm_benchmark_per_fold.csv"
SUMMARY_RESULTS_PATH = REPORT_DIR / "plm_model_comparison.csv"
EMBEDDING_STATS_PATH = REPORT_DIR / "embedding_statistics.csv"
ANALYSIS_PATH = REPORT_DIR / "embedding_analysis.md"
SCIENTIFIC_COMPARISON_PATH = REPORT_DIR / "scientific_comparison.md"

PLM_MODELS = ("esm2", "prott5", "antiberty")
HANDCRAFTED_ARM = "handcrafted"
COMBINED_PREFIX = "combined"


@dataclass(frozen=True)
class BenchmarkPlan:
    """Description of the Phase 5 benchmark arms."""

    arms: tuple[str, ...]
    status: str = "ready"


def planned_benchmark_arms() -> tuple[str, ...]:
    """Return feature arms expected in PLM benchmarking."""

    return (
        HANDCRAFTED_ARM,
        *PLM_MODELS,
        *(f"{COMBINED_PREFIX}_{model_name}" for model_name in PLM_MODELS),
    )


def build_benchmark_plan(arms: tuple[str, ...] = planned_benchmark_arms()) -> BenchmarkPlan:
    """Build a benchmark plan and validate requested arms."""

    selected_arms = tuple(arms)
    unknown = sorted(set(selected_arms) - set(planned_benchmark_arms()))
    if unknown:
        available = ", ".join(planned_benchmark_arms())
        raise ValueError(f"Unsupported benchmark arm(s) {unknown}. Available: {available}.")
    return BenchmarkPlan(arms=selected_arms)


def load_embedding_feature_frame(
    cache: EmbeddingCache,
    model_name: str,
    sequences: list[str],
) -> pd.DataFrame:
    """Load one cached PLM embedding matrix, aligned to ``sequences`` by content hash.

    Cache rows are keyed by sequence-content SHA-256 hash, never row index
    (README.md P1) - lookups go through ``resolve_row_indices`` so this stays
    correct regardless of how the cache or the labels table happen to be
    ordered.
    """

    entry = cache.lookup(model_name)
    if not (entry.exists and entry.manifest_exists):
        raise FileNotFoundError(f"Embedding cache not found: {entry.embedding_path}")
    array = np.load(entry.embedding_path, allow_pickle=False)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D embeddings in {entry.embedding_path}, found {array.shape}.")

    row_indices = cache.resolve_row_indices(model_name, sequences)
    missing = sorted({sequence for sequence, index in row_indices.items() if index is None})
    if missing:
        raise KeyError(
            f"{len(missing)} sequence(s) missing from '{model_name}' embedding cache."
        )
    aligned = np.stack([array[row_indices[sequence]] for sequence in sequences])
    columns = [f"{model_name}_embedding_{index}" for index in range(aligned.shape[1])]
    return pd.DataFrame(aligned, columns=columns)


def build_phase5_feature_arms(
    labels: pd.DataFrame,
    *,
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> dict[str, pd.DataFrame]:
    """Build handcrafted, PLM, and combined feature arms."""

    phase4_arms = build_feature_arms(labels)
    handcrafted = phase4_arms["whole_sequence_plus_cdr"]
    feature_arms: dict[str, pd.DataFrame] = {HANDCRAFTED_ARM: handcrafted}
    cache = EmbeddingCache(cache_root)
    sequences = labels[SEQUENCE_COLUMN].astype(str).tolist()

    for model_name in PLM_MODELS:
        try:
            plm = load_embedding_feature_frame(cache, model_name, sequences)
        except (FileNotFoundError, KeyError):
            continue
        feature_arms[model_name] = plm
        feature_arms[f"{COMBINED_PREFIX}_{model_name}"] = pd.concat(
            [handcrafted.reset_index(drop=True), plm.reset_index(drop=True)],
            axis=1,
        )

    return feature_arms


def evaluate_fold(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
) -> dict[str, Any]:
    """Fit one model on one train split and score it on one test split."""

    model = build_model(model_name, seed=seed)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    runtime_seconds = time.perf_counter() - start
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test).astype(int)
    has_two_classes = y_test.nunique() == 2
    return {
        "pr_auc": float(average_precision_score(y_test, y_score)) if has_two_classes else np.nan,
        "roc_auc": float(roc_auc_score(y_test, y_score)) if has_two_classes else np.nan,
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)) if has_two_classes else np.nan,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "fit_runtime_seconds": runtime_seconds,
        "y_true": y_test.to_numpy(dtype=int),
        "y_score": y_score,
    }


def run_benchmark(
    labels: pd.DataFrame,
    feature_arms: dict[str, pd.DataFrame],
    *,
    competitors: tuple[str, ...] = COMPETITORS,
    models: tuple[str, ...] = ("random_forest",),
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run Phase 5/6 with the same fold protocol used by Phase 4.

    ``models`` defaults to ``("random_forest",)`` to preserve Phase 5's
    single-model behavior; Phase 6's noise-aware comparison passes the full
    Phase 4 model set (logistic_l2, random_forest, lightgbm) instead, since a
    single-model comparison cannot support a model x competitor sign test.
    """

    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []

    for competitor in competitors:
        binary_column = f"binary_{competitor}"
        usable_mask = labels[binary_column].notna()
        y_all = labels.loc[usable_mask, binary_column].astype(int)
        fold_all = labels.loc[usable_mask, "fold"].astype(int)

        for arm_name, arm_features in feature_arms.items():
            X_all = arm_features.loc[usable_mask].reset_index(drop=True)
            y_reset = y_all.reset_index(drop=True)
            fold_reset = fold_all.reset_index(drop=True)

            for model_name in models:
                for held_out_fold in CV_POOL_FOLDS:
                    train_mask = fold_reset.isin([fold for fold in CV_POOL_FOLDS if fold != held_out_fold])
                    test_mask = fold_reset == held_out_fold
                    if y_reset[test_mask].nunique() < 2 or y_reset[train_mask].nunique() < 2:
                        continue
                    metrics = evaluate_fold(
                        model_name,
                        X_all[train_mask],
                        y_reset[train_mask],
                        X_all[test_mask],
                        y_reset[test_mask],
                        seed,
                    )
                    rows.append(_metric_row(competitor, arm_name, model_name, str(held_out_fold), metrics))
                    curves.append(_curve_payload(competitor, arm_name, str(held_out_fold), metrics))

                train_mask = fold_reset.isin(CV_POOL_FOLDS)
                test_mask = fold_reset == FROZEN_TEST_FOLD
                if test_mask.sum() and y_reset[test_mask].nunique() == 2:
                    metrics = evaluate_fold(
                        model_name,
                        X_all[train_mask],
                        y_reset[train_mask],
                        X_all[test_mask],
                        y_reset[test_mask],
                        seed,
                    )
                    rows.append(_metric_row(competitor, arm_name, model_name, "frozen_test", metrics))
                    curves.append(_curve_payload(competitor, arm_name, "frozen_test", metrics))

    return pd.DataFrame(rows), curves


def summarize_benchmark(per_fold_results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold benchmark metrics."""

    cv_pool = per_fold_results[per_fold_results["fold"] != "frozen_test"]
    frozen_test = per_fold_results[per_fold_results["fold"] == "frozen_test"]
    metric_columns = ["pr_auc", "roc_auc", "precision", "recall", "f1", "mcc"]
    summary = (
        cv_pool.groupby(["competitor", "feature_arm", "model"])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    frozen_summary = frozen_test[
        ["competitor", "feature_arm", "model", *metric_columns]
    ].rename(columns={column: f"frozen_test_{column}" for column in metric_columns})
    summary = summary.merge(
        frozen_summary,
        on=["competitor", "feature_arm", "model"],
        how="left",
    )
    return summary.sort_values(["competitor", "pr_auc_mean"], ascending=[True, False]).reset_index(drop=True)


def write_curve_figures(curves: list[dict[str, Any]], output_dir: Path = REPORT_DIR) -> list[Path]:
    """Write PR and ROC curve figures for frozen-test comparisons."""

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    frozen_curves = [curve for curve in curves if curve["fold"] == "frozen_test"]
    for competitor in sorted({curve["competitor"] for curve in frozen_curves}):
        competitor_curves = [curve for curve in frozen_curves if curve["competitor"] == competitor]
        if not competitor_curves:
            continue
        pr_path = output_dir / f"pr_curve_{competitor.lower()}.png"
        roc_path = output_dir / f"roc_curve_{competitor.lower()}.png"

        plt.figure(figsize=(7, 5))
        for curve in competitor_curves:
            precision, recall, _ = precision_recall_curve(curve["y_true"], curve["y_score"])
            plt.plot(recall, precision, label=curve["feature_arm"])
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"{competitor} frozen-test PR curves")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(pr_path, dpi=160)
        plt.close()
        written.append(pr_path)

        plt.figure(figsize=(7, 5))
        for curve in competitor_curves:
            if len(np.unique(curve["y_true"])) < 2:
                continue
            fpr, tpr, _ = roc_curve(curve["y_true"], curve["y_score"])
            plt.plot(fpr, tpr, label=curve["feature_arm"])
        plt.xlabel("False positive rate")
        plt.ylabel("True positive rate")
        plt.title(f"{competitor} frozen-test ROC curves")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(roc_path, dpi=160)
        plt.close()
        written.append(roc_path)
    return written


def collect_embedding_statistics(
    *,
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> pd.DataFrame:
    """Collect embedding dimensions, cache hashes, runtime, and memory metadata."""

    cache = EmbeddingCache(cache_root)
    rows: list[dict[str, Any]] = []
    for model_name in PLM_MODELS:
        entry = cache.lookup(model_name)
        row: dict[str, Any] = {
            "model": model_name,
            "cache_exists": entry.exists,
            "metadata_exists": entry.metadata_exists,
            "manifest_exists": entry.manifest_exists,
            "embedding_path": str(entry.embedding_path),
        }
        if entry.exists:
            array = np.load(entry.embedding_path, mmap_mode="r", allow_pickle=False)
            row["rows"] = int(array.shape[0])
            row["embedding_dimension"] = int(array.shape[1]) if array.ndim == 2 else np.nan
            row["cache_size_mb"] = entry.embedding_path.stat().st_size / (1024 * 1024)
        if entry.metadata_exists:
            metadata_payload = cache.load_metadata(model_name)
            row["checkpoint_hash"] = metadata_payload.get("checkpoint_hash")
            row["pooling"] = metadata_payload.get("pooling")
            row["dtype"] = metadata_payload.get("dtype")
            row["generated_date"] = metadata_payload.get("generated_date")
            row["runtime_seconds"] = metadata_payload.get("runtime_seconds")
            row["memory_rss_mb"] = metadata_payload.get("memory_rss_mb")
            row["embedding_sha256"] = metadata_payload.get("embedding_sha256")
            row["cache_version"] = metadata_payload.get("cache_version")
            row["cdr3_fallback_count"] = metadata_payload.get("cdr3_fallback_count")
        rows.append(row)
    return pd.DataFrame(rows)


def write_reports(
    *,
    summary: pd.DataFrame,
    per_fold: pd.DataFrame,
    embedding_stats: pd.DataFrame,
    dependency_report: dict[str, Any],
    skipped_reason: str | None = None,
) -> None:
    """Write Phase 5 markdown reports."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    embedding_stats.to_csv(EMBEDDING_STATS_PATH, index=False)
    dependency_path = REPORT_DIR / "dependency_versions.json"
    dependency_path.write_text(json.dumps(dependency_report, indent=2), encoding="utf-8")

    analysis_lines = [
        "# Phase 5 Embedding Analysis",
        "",
        f"Skipped reason: {skipped_reason}" if skipped_reason else "Benchmark executed.",
        "",
        "## Embedding Cache Statistics",
        "",
        _table_text(embedding_stats) if not embedding_stats.empty else "No embedding caches found.",
        "",
        "## Benchmark Summary",
        "",
        _table_text(summary) if not summary.empty else "No benchmark rows were produced.",
    ]
    ANALYSIS_PATH.write_text("\n".join(analysis_lines) + "\n", encoding="utf-8")

    scientific_lines = _scientific_comparison_lines(summary, skipped_reason)
    SCIENTIFIC_COMPARISON_PATH.write_text("\n".join(scientific_lines) + "\n", encoding="utf-8")

    report_lines = [
        "# Phase 5 Report",
        "",
        "## Overview",
        "Phase 5 benchmarks PLM embeddings against the Phase 4 handcrafted feature baseline using the frozen grouped fold protocol.",
        "",
        "## Models",
        "ESM-2, ProtT5, and AntiBERTy are supported through optional backend modules. "
        f"{ANTIBERTY_VHH_TRANSFER_CAVEAT}",
        "",
        "## Embedding Generation",
        "Embeddings are generated deterministically in batches, pooled as CDR3 "
        "mean-pool concatenated with whole-sequence mean-pool (README.md P1 - never "
        "whole-sequence pooling alone), and cached without overwriting existing "
        "artifacts unless requested.",
        "",
        "## Caching",
        "Layout: `data/processed/embeddings/<model>.npy` (float16), "
        "`<model>.metadata.json` (provenance: model name, checkpoint hash, pooling "
        "scheme, generation date), and `<model>.manifest.json` (sequence-content "
        "SHA-256 hash to row index - never row position; see `src/embedding_cache.py`).",
        "",
        "## Benchmark Protocol",
        "The protocol reuses Phase 4 folds: folds 1-4 rotate as CV holdouts; fold 0 is the frozen test set.",
        "",
        "## Results",
        _table_text(summary) if not summary.empty else f"No completed benchmark results. {skipped_reason or ''}",
        "",
        "## Best-Performing Model",
        _best_model_text(summary),
        "",
        "## Limitations",
        _limitations_text(summary, skipped_reason),
        "",
        "## Recommendations for Phase 6",
        "Run any missing PLM caches on a GPU-enabled environment, then repeat the same frozen benchmark and add calibration/error analysis for the top arm.",
    ]
    PHASE5_REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def run_and_write(
    *,
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> dict[str, Any]:
    """Run benchmark if artifacts exist and always write reports."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    dependency_report = validate_plm_dependencies()
    skipped_reason: str | None = None
    per_fold = pd.DataFrame()
    summary = pd.DataFrame()
    figures: list[Path] = []

    try:
        labels = load_labels_with_features()
        feature_arms = build_phase5_feature_arms(labels, cache_root=cache_root)
        if set(feature_arms) == {HANDCRAFTED_ARM}:
            skipped_reason = "Only handcrafted features are available; no PLM embedding caches were found."
        per_fold, curves = run_benchmark(labels, feature_arms)
        summary = summarize_benchmark(per_fold) if not per_fold.empty else pd.DataFrame()
        per_fold.to_csv(PER_FOLD_RESULTS_PATH, index=False)
        summary.to_csv(SUMMARY_RESULTS_PATH, index=False)
        figures = write_curve_figures(curves)
    except Exception as exc:
        skipped_reason = f"{type(exc).__name__}: {exc}"
        PER_FOLD_RESULTS_PATH.write_text("", encoding="utf-8")
        SUMMARY_RESULTS_PATH.write_text("", encoding="utf-8")

    embedding_stats = collect_embedding_statistics(cache_root=cache_root)
    write_reports(
        summary=summary,
        per_fold=per_fold,
        embedding_stats=embedding_stats,
        dependency_report=dependency_report,
        skipped_reason=skipped_reason,
    )
    return {
        "skipped_reason": skipped_reason,
        "per_fold_rows": len(per_fold),
        "summary_rows": len(summary),
        "figures": [str(path) for path in figures],
    }


def _metric_row(
    competitor: str,
    arm_name: str,
    model_name: str,
    fold: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "competitor": competitor,
        "feature_arm": arm_name,
        "model": model_name,
        "fold": fold,
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "mcc": metrics["mcc"],
        "n_train": metrics["n_train"],
        "n_test": metrics["n_test"],
        "fit_runtime_seconds": metrics["fit_runtime_seconds"],
    }


def _table_text(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```\n" + frame.to_csv(index=False) + "```"


def _curve_payload(
    competitor: str,
    arm_name: str,
    fold: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "competitor": competitor,
        "feature_arm": arm_name,
        "fold": fold,
        "y_true": metrics["y_true"],
        "y_score": metrics["y_score"],
    }


def _scientific_comparison_lines(summary: pd.DataFrame, skipped_reason: str | None) -> list[str]:
    lines = ["# Phase 5 Scientific Comparison", ""]
    questions = [
        ("Does ESM-2 outperform handcrafted features?", "esm2"),
        ("Does ProtT5 outperform handcrafted features?", "prott5"),
        ("Does AntiBERTy outperform handcrafted features?", "antiberty"),
        ("Does combining handcrafted + PLM features improve performance?", COMBINED_PREFIX),
    ]
    if summary.empty:
        lines.extend(
            [
                "No completed PLM comparison is available.",
                "",
                f"Reason: {skipped_reason}" if skipped_reason else "Reason: benchmark produced no rows.",
                "",
                "Limitations: PLM conclusions require generated caches for the frozen labeled dataset.",
            ]
        )
        return lines

    for question, arm_key in questions:
        lines.append(f"## {question}")
        answer = _answer_question(summary, arm_key)
        if arm_key == "antiberty":
            answer = f"{answer} {ANTIBERTY_VHH_TRANSFER_CAVEAT}"
        lines.append(answer)
        lines.append("")
    lines.append("## Which PLM performs best?")
    lines.append(_best_model_text(summary))
    lines.append("")
    lines.append("## Limitations")
    lines.append(_limitations_text(summary, skipped_reason))
    return lines


def _answer_question(summary: pd.DataFrame, arm_key: str) -> str:
    if arm_key == COMBINED_PREFIX:
        candidate = summary[summary["feature_arm"].str.startswith(f"{COMBINED_PREFIX}_")]
    else:
        candidate = summary[summary["feature_arm"].eq(arm_key)]
    handcrafted = summary[summary["feature_arm"].eq(HANDCRAFTED_ARM)]
    if candidate.empty or handcrafted.empty:
        return "Not answered because the required benchmark arm is unavailable."
    merged = candidate.merge(
        handcrafted[["competitor", "pr_auc_mean"]],
        on="competitor",
        suffixes=("", "_handcrafted"),
    )
    merged["delta_pr_auc"] = merged["pr_auc_mean"] - merged["pr_auc_mean_handcrafted"]
    wins = int((merged["delta_pr_auc"] > 0).sum())
    return f"Outperformed handcrafted on {wins}/{len(merged)} competitor comparisons by CV mean PR-AUC."


def _best_model_text(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "Not determined; no completed PLM benchmark results are available."
    best = summary.sort_values("pr_auc_mean", ascending=False).iloc[0]
    text = (
        f"{best['feature_arm']} on {best['competitor']} had the highest CV mean "
        f"PR-AUC ({best['pr_auc_mean']:.3f})."
    )
    if "antiberty" in str(best["feature_arm"]):
        text = f"{text} {ANTIBERTY_VHH_TRANSFER_CAVEAT}"
    return text


def _limitations_text(summary: pd.DataFrame, skipped_reason: str | None) -> str:
    limitations = [
        "The benchmark uses fixed Phase 4 model defaults and frozen grouped folds; it does not tune classifiers per embedding arm.",
        "PLM embeddings are CDR3+whole-sequence mean-pooled representations and do not explicitly model antigen structure.",
        ANTIBERTY_VHH_TRANSFER_CAVEAT,
        "Reported metrics may carry some CV/test optimism from near-duplicate VHH "
        "framework sequences surviving within the same 90%-identity split (see "
        "reports/Phase3_Summary.md, Known Limitations) - treat absolute numbers as a "
        "baseline reference point, not a final generalization estimate.",
    ]
    if skipped_reason:
        limitations.insert(0, f"Local execution was incomplete: {skipped_reason}")
    if summary.empty:
        limitations.append("No scientific PLM performance claim should be made until caches are generated.")
    return " ".join(limitations)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_and_write(cache_root=args.cache_root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
