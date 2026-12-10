"""Train and score the Tier-2 binder baselines, and write reports/cv_metrics.md.

    python scripts/run_baseline.py --data-source hf
    python scripts/run_baseline.py --data-source mock      # smoke test

**What this is and is not.** This trains a sequence -> binder classifier on
the rows the dataset card gives a `binary_label` to. That is *not* the SEPIQ
Track B deliverable, which is atomic complex structures assessed by CAPRI
(`SPEC.md` section 1). It is Tier-2 supervision, and `SPEC.md` says so; the
G7 submission gate is BLOCKED and the submission writer refuses to emit, so
nothing here can be mistaken for a submission.

Four models, chosen so that each one answers a question the next one cannot:

* **majority** -- the floor. AUROC 0.5 and AUPRC = prevalence by construction.
  Every other AUPRC is read against it.
* **shuffled-label control** -- the pipeline trained on permuted labels. Must
  land at AUROC 0.5. Above that means leakage in the plumbing and every other
  number on the page is void, so it is run *first* and reported at the top.
* **logistic on composition** -- can amino-acid frequencies alone do it? A
  linear model on 20 features is the cheapest real hypothesis.
* **LightGBM, class-weighted** -- the full feature set, non-linear.

Run order matters: the controls come before the models, so a leaking pipeline
is caught before any performance number is computed on it.

Everything written to `reports/` is aggregate: fold counts, means, stds and
bootstrap intervals. No sequence, no per-clone prediction, no row-level value
(CLAUDE.md rule 1). The out-of-fold prediction vector stays in memory and is
never serialised.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TRACK_B_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK_B_ROOT / "src"))

from sepiq_b import REPORT_DIR, load_pipeline_config, load_schema  # noqa: E402
from sepiq_b.cv import (  # noqa: E402
    bootstrap_cv_metric,
    run_cross_validation,
    shuffled_label_control,
)
from sepiq_b.features.matrix import build_feature_matrix  # noqa: E402
from sepiq_b.io import DataSourceError, load_dataset  # noqa: E402
from sepiq_b.models.baselines import build_model, matrix_for_model  # noqa: E402
from sepiq_b.eval.metrics import compute_metrics  # noqa: E402
from sepiq_b.splits import (  # noqa: E402
    GROUPING_LINKAGE,
    GROUPING_RELEASED,
    label_to_binary,
    make_grouped_folds,
    near_duplicate_audit,
    nearest_neighbour_scores,
)

MODELS = ("majority", "length_only", "logistic_aac", "lightgbm")

MODEL_NOTES = {
    "majority": "floor: predicts the training prevalence, cannot rank",
    "length_only": "sequence length alone -- the weakest non-trivial baseline",
    "logistic_aac": "logistic regression on the 20 amino-acid frequencies",
    "lightgbm": "class-weighted GBDT on the full sequence-derived matrix",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__ or "", formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-source", choices=("mock", "hf"), default="hf")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=None,
        help="bootstrap resamples (default: gates.g5_performance.bootstrap_resamples)",
    )
    parser.add_argument(
        "--grouping",
        choices=(GROUPING_RELEASED, GROUPING_LINKAGE),
        default=None,
        help=(
            "what the CV groups are (default: cv.grouping in pipeline.yaml). "
            f"{GROUPING_RELEASED!r} is the corpus's own Cluster column and "
            f"leaks near-duplicates across folds; {GROUPING_LINKAGE!r} is the "
            "single-linkage closure at >=93%% identity and does not. Pass it "
            "explicitly only to reproduce the comparison between the two."
        ),
    )
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    schema = load_schema()
    config = load_pipeline_config()
    seed = int(config["seed"])
    n_bootstrap = args.bootstrap or int(
        config["gates"]["g5_performance"]["bootstrap_resamples"]
    )

    try:
        dataset = load_dataset(args.data_source, schema=schema)
    except DataSourceError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 3

    tag = dataset.tag
    print(f"\nTrack B baseline - source: {args.data_source}  data: {tag}")
    if dataset.is_mock:
        print("  [MOCK] synthetic corpus; every number below is a smoke test.")
    print("-" * 72)

    # -- the supervised subset ---------------------------------------------
    include_soft = bool(
        config.get("training", {}).get("include_non_sig_as_soft_negatives", False)
    )
    subset, y, weights = label_to_binary(
        dataset.frame, schema=schema, include_non_sig=include_soft
    )
    # One grouping, computed once and used for the folds AND for the cluster
    # bootstrap below. Deriving the bootstrap's groups from a second call would
    # let the two drift apart, which silently widens or narrows every CI.
    assignment = make_grouped_folds(
        subset, y, schema=schema, config=config, grouping=args.grouping
    )
    prevalence = float(y.mean())
    n_groups = int(len(np.unique(assignment.group_of_row)))

    print(
        f"  labelled rows: {len(subset):,}  positives: {int(y.sum()):,} "
        f"({prevalence:.4f} prevalence)"
    )
    print(
        f"  grouping: {assignment.grouping} ({assignment.group_column}) - "
        f"{n_groups:,} groups, {assignment.n_singleton_groups:,} holding one row"
    )
    if assignment.grouping == GROUPING_RELEASED:
        print(
            "  WARNING: the released Cluster column leaks near-duplicates "
            "across folds (measured 46.2%). Numbers below are inflated."
        )
    print(
        f"  folds: {assignment.n_splits} grouped by {assignment.grouping}, "
        f"hold-out fold {assignment.holdout_fold} excluded from CV"
    )

    started = time.perf_counter()
    matrix = build_feature_matrix(subset, schema=schema, config=config)
    print(
        f"  features: {matrix.shape[1]:,} in blocks "
        f"{ {k: v[1] - v[0] for k, v in matrix.blocks.items()} } "
        f"({time.perf_counter() - started:.1f}s)"
    )
    cdr_provenance = matrix.provenance.get("cdr", {})

    # -- the control, FIRST -------------------------------------------------
    control = shuffled_label_control(
        matrix, y, assignment, repeats=5, seed=seed, config=config, blocks=["aac"]
    )
    tolerance = float(config["gates"]["g4_sanity"]["shuffled_label_auroc_tolerance"])
    control_ok = abs(control["mean_auroc"] - 0.5) <= max(
        tolerance, 2 * control["std_auroc"] / np.sqrt(max(control["repeats"], 1))
    )
    print(
        f"  shuffled-label control: AUROC {control['mean_auroc']:.4f} "
        f"+/- {control['std_auroc']:.4f} over {control['repeats']} permutations "
        f"-> {'OK' if control_ok else 'LEAKING'}"
    )
    if not control_ok:
        print(
            "\n  REFUSING to report model metrics: the pipeline scores above "
            "chance on permuted labels, so every number would be meaningless.",
            file=sys.stderr,
        )
        return 1

    # -- the models ---------------------------------------------------------
    results: dict[str, Any] = {}
    groups = assignment.group_of_row
    for name in MODELS:
        model = build_model(name, seed=seed, config=config)
        model_matrix = matrix_for_model(
            model, subset, schema=schema, config=config, full_matrix=matrix
        )
        cv = run_cross_validation(
            model_matrix,
            y,
            assignment,
            name,
            seed=seed,
            config=config,
            sample_weight=weights if include_soft else None,
        )
        entry = cv.as_dict()
        # Cluster bootstrap: rows inside a 93%-identity cluster are not
        # independent, so a row-level bootstrap would understate the interval.
        entry["bootstrap"] = {
            metric: bootstrap_cv_metric(
                cv, y, metric=metric, n_resamples=n_bootstrap, seed=seed, groups=groups
            )
            for metric in ("auprc", "auroc", "mcc")
        }
        results[name] = entry
        o = cv.overall
        print(
            f"  {name:<14} AUPRC {o.auprc:.4f} (x{o.auprc_lift:.2f})  "
            f"AUROC {o.auroc:.4f}  MCC {o.mcc:.4f}  F1 {o.f1:.4f}@{o.f1_threshold:.3f}  "
            f"balacc {o.balanced_accuracy:.4f}  [{cv.seconds:.1f}s]"
        )

    # -- how much of this is just neighbour recall? ------------------------
    audit = near_duplicate_audit(subset, assignment, schema=schema)
    nn_scores = nearest_neighbour_scores(subset, y, assignment, schema=schema)
    nn_mask = ~np.isnan(nn_scores)
    nn_metrics = compute_metrics(y[nn_mask], nn_scores[nn_mask])
    print(
        f"  {'1-NN (lookup)':<14} AUPRC {nn_metrics.auprc:.4f} "
        f"(x{nn_metrics.auprc_lift:.2f})  AUROC {nn_metrics.auroc:.4f}  "
        f"MCC {nn_metrics.mcc:.4f}  <- no fitting; pure nearest-neighbour recall"
    )
    if audit.get("computed"):
        print(
            f"  near-duplicates: "
            f"{audit['fraction_with_near_identical_training_neighbour']:.1%} of "
            "validation rows have a training neighbour at >=93% true identity"
        )

    print("-" * 72)

    payload = {
        "data_source": args.data_source,
        "data_tag": tag,
        "data_hash": dataset.data_hash,
        "is_mock": dataset.is_mock,
        "seed": seed,
        "n_rows_labelled": int(len(subset)),
        "n_positive": int(y.sum()),
        "prevalence": prevalence,
        "grouping": assignment.grouping,
        "group_column": assignment.group_column,
        "grouping_identity_threshold": assignment.identity_threshold,
        "n_clusters": n_groups,
        "n_singleton_groups": assignment.n_singleton_groups,
        "n_splits": assignment.n_splits,
        "holdout_fold": assignment.holdout_fold,
        "n_features": int(matrix.shape[1]),
        "feature_blocks": {k: v[1] - v[0] for k, v in matrix.blocks.items()},
        "cdr_backend": cdr_provenance.get("effective_backend", "unknown"),
        "cdr_provenance": cdr_provenance,
        "bootstrap_resamples": n_bootstrap,
        "shuffled_label_control": control,
        "near_duplicate_audit": audit,
        "nearest_neighbour_reference": nn_metrics.as_dict(),
        "models": results,
        "computed_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    json_path = args.json_out or REPORT_DIR / "cv_metrics.json"
    md_path = args.md_out or REPORT_DIR / "cv_metrics.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(f"  reports -> {md_path.name}, {json_path.name}  (in {md_path.parent})")
    return 0


def render_markdown(payload: dict[str, Any]) -> str:
    mock = payload["is_mock"]
    prevalence = payload["prevalence"]
    lines: list[str] = []
    title_tag = " [MOCK]" if mock else ""
    lines += [
        f"# Track B — cross-validated baseline metrics{title_tag}",
        "",
    ]
    if mock:
        lines += [
            "> **MOCK DATA.** Every number on this page comes from a synthetic",
            "> corpus with a planted signal. It demonstrates that the pipeline",
            "> runs; it is **not** evidence about VHH binding and must never be",
            "> quoted as a result (CLAUDE.md rule 5).",
            "",
        ]
    else:
        lines += [
            "> **REAL DATA** (`sepiq-2026/SEPIQ-2026-training-data-Track-B`).",
            "> Aggregate statistics only — no sequence and no per-clone",
            "> prediction appears here or in the JSON beside it.",
            "",
            "> **This is not the Track B deliverable.** Track B asks for atomic",
            "> complex structures assessed by CAPRI (`SPEC.md` §1). This is a",
            "> sequence → binder classifier: Tier-2 supervision, reported as",
            "> such.",
            "",
        ]
    lines += [
        f"Computed {payload['computed_at']} · seed `{payload['seed']}` · "
        f"raw data SHA-256 `{str(payload['data_hash'])[:16]}…`",
        "",
        "## Setup",
        "",
        f"- Labelled rows: **{payload['n_rows_labelled']:,}** "
        f"(`binary_label` in {{0, 1}}; `noise` and `non-sig.` excluded)",
        f"- Positives: **{payload['n_positive']:,}** → prevalence "
        f"**{prevalence:.4f}**",
        f"- Clusters: {payload['n_clusters']:,}, of which "
        f"{payload['n_singleton_groups']:,} are singleton groups standing in for "
        "rows with no cluster id",
        f"- CV: **{payload['n_splits']}-fold StratifiedGroupKFold grouped by cluster**; "
        f"fold {payload['holdout_fold']} is a frozen hold-out and is excluded",
        f"- Features: **{payload['n_features']:,}** from the sequence alone — "
        + ", ".join(f"`{k}` {v}" for k, v in payload["feature_blocks"].items()),
        f"- CDR backend: **{payload['cdr_backend']}**"
        + (
            " (the anchor heuristic documented in `features/cdr.py`; "
            "`abnumber` is not installed, so CDR spans are NOT IMGT-numbered)"
            if payload["cdr_backend"] != "abnumber/ANARCI (IMGT)"
            else ""
        ),
        f"- Confidence intervals: **cluster bootstrap**, B = "
        f"{payload['bootstrap_resamples']:,} (resampling clusters, not rows, "
        "because rows inside a 93%-identity cluster are not independent)",
        "",
        "## Control: shuffled labels",
        "",
    ]
    control = payload["shuffled_label_control"]
    lines += [
        f"Trained on permuted labels within the fixed fold structure, "
        f"{control['repeats']} permutations, model `{control['model']}`:",
        "",
        f"**AUROC {control['mean_auroc']:.4f} ± {control['std_auroc']:.4f}** "
        f"(per permutation: "
        + ", ".join(f"{v:.4f}" for v in control["per_repeat_auroc"])
        + ")",
        "",
        "Chance is 0.5. This is the number that licenses every other number on "
        "the page: labels were permuted while the grouped folds were held "
        "fixed, so an above-chance result here could not be blamed on the "
        "split — it would mean information is reaching the model through the "
        "plumbing, and the metrics below would be void.",
        "",
        "## How the split was built, and what it is worth",
        "",
    ]
    audit = payload.get("near_duplicate_audit", {})
    nn = payload.get("nearest_neighbour_reference", {})
    grouping = payload.get("grouping", "unknown")
    lines += [
        f"Groups: **`{grouping}`** (`{payload.get('group_column')}`) — "
        f"{payload.get('n_clusters', 0):,} groups over "
        f"{payload.get('n_rows_labelled', 0):,} labelled rows, "
        f"{payload.get('n_singleton_groups', 0):,} of them holding a single row.",
        "",
    ]
    if audit.get("computed"):
        fraction = audit["fraction_with_near_identical_training_neighbour"]
        lines += [
            f"**{fraction:.2%} of validation rows have a *training* neighbour at "
            f"≥{audit['identity_threshold']:.0%} true sequence identity** "
            f"({audit['n_with_near_identical_training_neighbour']:,} of "
            f"{audit['n_validation_rows_scored']:,}). Median nearest-neighbour "
            f"identity {audit['identity_median']:.3f}, maximum "
            f"{audit['identity_max']:.3f}.",
            "",
        ]
        if fraction <= 0.0 and grouping == "linkage":
            lines += [
                "That zero is structural, not lucky. The groups are the "
                "connected components of the ≥" 
                f"{audit['identity_threshold']:.0%} identity relation, so a "
                "validation row with a training neighbour above the threshold "
                "cannot exist — the two would be in the same component and "
                "therefore the same fold. G3 FAILS if this number is ever "
                "non-zero under this grouping, because that would mean the "
                "splitter and the audit disagree about identity.",
                "",
                "The released `Cluster` column does **not** have this property. "
                "It comes from greedy centroid assignment, which is not "
                "transitive: two sequences can each sit below 93% identity to "
                "*their own* centroid while being well above 93% identical to "
                "*each other*, landing in different clusters and so in "
                "different folds. Under that grouping the same measurement "
                "read 46.2%.",
                "",
            ]
        else:
            lines += [
                "The folds are clean in the sense G3 asserts — zero groups "
                "and zero sequences span folds — and that is **not enough** "
                "here. Greedy centroid clustering is not transitive, so two "
                "sequences can each sit below 93% identity to *their own* "
                "centroid while being well above 93% identical to *each "
                "other*, landing in different clusters and therefore in "
                "different folds.",
                "",
                "**The fix is not to relax this measurement.** It is "
                "`cv.grouping: linkage` — single-linkage components at "
                "≥93% identity — which makes this number zero by "
                "construction. Until then these numbers are an upper bound on "
                "generalisation to novel VHH families, not an estimate of it.",
                "",
            ]
        if nn:
            lines += [
                f"The memorisation reference: a **1-nearest-neighbour lookup** "
                f"— no fitting, just \"copy the most similar training "
                f"sequence's label\" — scores **AUPRC {nn['auprc']:.4f} / "
                f"AUROC {nn['auroc']:.4f} / MCC {nn['mcc']:.4f}** on this same "
                "split. Read every model below against that as well as against "
                "the prevalence floor: the margin over the lookup is the part "
                "that is learned rather than recalled.",
                "",
            ]
        lines += [f"Method: {audit['method']}", ""]
    lines += [
        "## Pooled out-of-fold metrics",
        "",
        f"AUPRC's random floor is the prevalence, **{prevalence:.4f}**; the lift "
        "column is AUPRC ÷ that floor. F1 is quoted with the threshold that "
        "produced it, chosen on the pooled out-of-fold vector.",
        "",
        "| Model | AUPRC | lift | AUROC | MCC | F1 @ thr | Balanced acc. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        o = payload["models"][name]["overall"]
        lines.append(
            f"| `{name}` | {o['auprc']:.4f} | ×{o['auprc_lift']:.2f} | "
            f"{o['auroc']:.4f} | {o['mcc']:.4f} | "
            f"{o['f1']:.4f} @ {o['f1_threshold']:.3f} | "
            f"{o['balanced_accuracy']:.4f} |"
        )
    if nn:
        lines.append(
            f"| _`1-NN lookup`_ | _{nn['auprc']:.4f}_ | _×{nn['auprc_lift']:.2f}_ | "
            f"_{nn['auroc']:.4f}_ | _{nn['mcc']:.4f}_ | "
            f"_{nn['f1']:.4f} @ {nn['f1_threshold']:.3f}_ | "
            f"_{nn['balanced_accuracy']:.4f}_ |"
        )
        lines += [
            "",
            "The italic row is not a model: it is the memorisation reference "
            "from the section above, included in the table so it cannot be "
            "overlooked.",
        ]
    lines += [
        "",
        "## Mean ± std across folds, with bootstrap 95% CIs",
        "",
        "The std is the point of this table: a model whose AUPRC swings widely "
        "between folds has not been shown to work, whatever its pooled value.",
        "",
        "| Model | AUPRC (fold mean ± std) | AUPRC 95% CI | AUROC (fold mean ± std) "
        "| AUROC 95% CI | MCC 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for name in MODELS:
        entry = payload["models"][name]
        summary = entry["per_fold_summary"]
        boot = entry["bootstrap"]

        def band(metric: str) -> str:
            b = boot[metric]
            low, high = b.get("ci_low"), b.get("ci_high")
            if low is None or high is None or not np.isfinite([low, high]).all():
                return "n/a"
            return f"[{low:.4f}, {high:.4f}]"

        def fold(metric: str) -> str:
            s = summary.get(metric)
            if not isinstance(s, dict) or not np.isfinite(s["mean"]):
                return "n/a"
            return f"{s['mean']:.4f} ± {s['std']:.4f}"

        lines.append(
            f"| `{name}` | {fold('auprc')} | {band('auprc')} | "
            f"{fold('auroc')} | {band('auroc')} | {band('mcc')} |"
        )
    lines += [
        "",
        "## What each model is",
        "",
    ]
    for name in MODELS:
        entry = payload["models"][name]
        lines.append(
            f"- **`{name}`** — {MODEL_NOTES[name]}. "
            f"{entry['n_features']:,} features, "
            f"{entry['n_folds']} scored folds, {entry['seconds']:.1f}s."
        )
    lines += [
        "",
        "## How to read these numbers",
        "",
        "- `majority` cannot rank, so its AUROC is 0.5 by construction and its "
        "AUPRC is the prevalence. It is the floor, not a competitor.",
        "- A model that does not clear `length_only` has learned nothing "
        "structural: sequence length alone is often surprisingly predictive.",
        "- The primary internal metric is AUPRC "
        "(`gates.g5_performance.default_primary_metric`). It is an **internal "
        "model-selection metric**, not an official one: the official Track B "
        "metric is DockQ, which has no counterpart for a per-sequence "
        "classifier (`SPEC.md` §2).",
        "- No number here was tuned on the hold-out fold, which has not been "
        "scored.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
