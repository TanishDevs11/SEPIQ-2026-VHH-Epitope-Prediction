"""Run the pre-registered ESM-2 experiment. Nothing here is decided at runtime.

The protocol, the four variants, their hyperparameters and the decision rule
were written down in `reports/esm2_preregistration.md` and committed **before
this file existed**. This script is the execution of that document and
nothing more: every threshold it applies is read from the constants below,
which are transcriptions of the registered ones.

Three guards, in run order, each of which stops the run rather than reporting
a number that cannot be trusted:

1. **Split integrity.** The handcrafted baseline is re-fitted and must
   reproduce the registered pooled AUPRC *bit-for-bit*. If it does not, the
   folds, features or seed differ from the registered ones, so no comparison
   against the registered baseline would be valid.
2. **No truncation.** `plm.embed` raises if a sequence's residue-token count
   does not equal its length, so a silently truncated sequence cannot be
   embedded.
3. **Shuffled-label controls**, one per variant. A control that strays from
   chance (the registered rule is two-sided) stops the run, and no final
   results page is written.

Memory and resumability (added 2026-12-10 after a run was stopped by the
host's low-memory guard; none of it changes a number):

* the full 1.84M-row table is released as soon as the labelled subset is
  taken, *and* pyarrow's memory pool is told to return the freed pages to
  the OS -- dropping the DataFrame alone does not, because the pool
  (mimalloc) keeps them: measured 1,390 MB RSS after ``del`` versus 342 MB
  after ``release_unused()``;
* each fold's model and row slices are freed before the next fold, and each
  variant's matrices before the next variant;
* the variants run one at a time, cheapest first (E1, E4, E2, E3), each
  followed immediately by its own control, and each finished variant is
  checkpointed to ``reports/esm2_partial.json`` (aggregate numbers only), so
  a stop loses one variant, not the run. Re-running resumes from it if the
  fingerprint (seed, rows, embedding digest, protocol constants) matches;
* before each step the free system memory is checked, and a watchdog stops
  the process cleanly (exit 4, checkpoint intact) if it falls below a floor,
  rather than pushing the machine into swap.

LightGBM's ``n_jobs`` and ``max_bin`` are **not** capped: both change the
fitted model, and the registered baseline must reproduce bit-for-bit.

Everything written to `reports/` is aggregate (pooled and per-fold metrics,
bootstrap intervals, counts, timings, memory). Out-of-fold prediction vectors
stay in memory: they are row-level derived data from a licensed corpus
(CLAUDE.md rule 1). Embeddings go only to the gitignored cache.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np

TRACK_B_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK_B_ROOT / "src"))

from sepiq_b import REPORT_DIR, load_pipeline_config, load_schema  # noqa: E402
from sepiq_b.cv import (  # noqa: E402
    bootstrap_cv_metric,
    restrict_to_blocks,
    run_cross_validation,
)
from sepiq_b.eval.metrics import (  # noqa: E402
    bootstrap_metric,
    compute_metrics,
    paired_bootstrap_delta,
    rank_average,
)
from sepiq_b.features.matrix import build_feature_matrix  # noqa: E402
from sepiq_b.features.plm import (  # noqa: E402
    append_plm_block,
    embed,
    plan_embedding,
    plm_feature_matrix,
)
from sepiq_b.io import DataSourceError, load_dataset  # noqa: E402
from sepiq_b.models.baselines import build_model, matrix_for_model  # noqa: E402
from sepiq_b.splits import (  # noqa: E402
    GROUPING_LINKAGE,
    label_to_binary,
    make_grouped_folds,
)

# ---------------------------------------------------------------------------
# Transcribed from reports/esm2_preregistration.md. Do not edit these to make
# a variant win: the document is in git history and the diff would show it.
# ---------------------------------------------------------------------------

#: The registered baseline, reproduced bit-for-bit before anything else runs.
REGISTERED_BASELINE_AUPRC = 0.7999751388803291
#: One baseline fold-to-fold standard deviation: the registered effect size.
MIN_DELTA_AUPRC = 0.033
#: Registered reference points, for the results table.
PREVALENCE_FLOOR = 0.3777
ONE_NN_LOOKUP_AUPRC = 0.5107
#: Criterion 2: paired CI, Bonferroni-adjusted for the four variants.
N_PREREGISTERED_VARIANTS = 4
PAIRED_CI_LEVEL = 1.0 - 0.05 / N_PREREGISTERED_VARIANTS  # 0.9875
#: Criterion 4: the G4 shuffled-label rule, 5 permutations.
CONTROL_REPEATS = 5

#: The pre-registered variants, in report order. ``model`` None means
#: "assembled in this script" (the rank-average ensemble has no fitted model).
VARIANTS: tuple[dict[str, Any], ...] = (
    {
        "id": "E1",
        "model": "logistic_plm",
        "features": "ESM-2 mean (480)",
        "head": "standardised + L2 logistic",
    },
    {
        "id": "E2",
        "model": "lightgbm_plm",
        "features": "ESM-2 mean (480)",
        "head": "LightGBM (baseline params)",
    },
    {
        "id": "E3",
        "model": "lightgbm",
        "features": "handcrafted + ESM-2",
        "head": "LightGBM (baseline params)",
    },
    {
        "id": "E4",
        "model": None,
        "features": "baseline + E1 scores",
        "head": "rank average (no fitted weights)",
    },
)
VARIANT_BY_ID = {v["id"]: v for v in VARIANTS}

#: Execution order: cheapest first (measured on the mock corpus). Changes
#: nothing about any variant; only which finishes first if a run is stopped.
RUN_ORDER: tuple[str, ...] = ("E1", "E4", "E2", "E3")

PARTIAL_NAME = "esm2_partial.json"
#: Exit code for "stopped for lack of memory; checkpoint intact, re-run to resume".
EXIT_LOW_MEMORY = 4
#: Exit code for "time budget reached; checkpoint intact, re-run to resume".
EXIT_TIME_BUDGET = 5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__ or "", formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-source", choices=("mock", "hf"), default="hf")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument(
        "--acknowledge-download",
        action="store_true",
        help="confirm the model download size has been reported to the user",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="print the embedding cost and exit without downloading anything",
    )
    parser.add_argument(
        "--skip-integrity",
        action="store_true",
        help="MOCK ONLY: skip the registered-baseline reproduction check",
    )
    parser.add_argument("--out", default=None, help="override the report stem")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="ignore and overwrite an existing checkpoint instead of resuming",
    )
    parser.add_argument(
        "--min-free-mb",
        type=float,
        default=1500.0,
        help="do not START a step with less free system memory than this",
    )
    parser.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help="do not START a step after this many minutes; exit 5 and resume later",
    )
    parser.add_argument(
        "--abort-free-mb",
        type=float,
        default=500.0,
        help="watchdog: stop the process if free system memory falls below this",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Memory: measurement, headroom check, watchdog
# ---------------------------------------------------------------------------


class MemoryMonitor:
    """Samples this process's RSS and the system's free memory every 50 ms.

    ``peak_mb`` is the highest RSS since the last :meth:`reset`. If free
    system memory drops below ``abort_free_mb`` the process exits with
    :data:`EXIT_LOW_MEMORY` immediately: the checkpoint on disk already holds
    every finished variant, so this loses at most the one in flight, and it
    is far better than driving the machine into swap.
    """

    def __init__(self, abort_free_mb: float | None = None, interval: float = 0.05) -> None:
        import psutil

        self._psutil = psutil
        self._process = psutil.Process()
        self.abort_free_mb = abort_free_mb
        self.interval = interval
        self.peak_mb = self.rss_mb()
        self.run_peak_mb = self.peak_mb
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def rss_mb(self) -> float:
        return self._process.memory_info().rss / 1e6

    def free_mb(self) -> float:
        return self._psutil.virtual_memory().available / 1e6

    def reset(self) -> None:
        self.peak_mb = self.rss_mb()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = self.rss_mb()
            self.peak_mb = max(self.peak_mb, rss)
            self.run_peak_mb = max(self.run_peak_mb, rss)
            if self.abort_free_mb is not None and self.free_mb() < self.abort_free_mb:
                print(
                    f"\n  WATCHDOG: free system memory {self.free_mb():.0f} MB < "
                    f"{self.abort_free_mb:.0f} MB (this process {rss:.0f} MB). Stopping "
                    "now; every finished variant is in the checkpoint. Free memory "
                    "and re-run to resume.",
                    file=sys.stderr,
                    flush=True,
                )
                os._exit(EXIT_LOW_MEMORY)
            time.sleep(self.interval)


def has_headroom(monitor: MemoryMonitor, min_free_mb: float, step: str) -> bool:
    free = monitor.free_mb()
    print(
        f"        [mem] before {step}: process {monitor.rss_mb():.0f} MB, "
        f"system free {free:.0f} MB",
        flush=True,
    )
    if free < min_free_mb:
        print(
            f"\n  STOPPING before {step}: {free:.0f} MB free < --min-free-mb "
            f"{min_free_mb:.0f}. The checkpoint holds every finished variant; "
            "free memory and re-run to resume.",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Checkpoint: aggregate-only, fingerprinted, atomic
# ---------------------------------------------------------------------------


class CheckpointMismatch(RuntimeError):
    """A checkpoint exists but was written by a different run setup."""


def run_fingerprint(
    *,
    data_tag: str,
    seed: int,
    n_rows: int,
    n_scored: int,
    embedding_sha256: str,
    revision: str,
    baseline_auprc: float,
    bootstrap: int,
) -> dict[str, Any]:
    """Everything that must be identical for a checkpointed number to be reusable."""
    return {
        "data_tag": data_tag,
        "seed": int(seed),
        "n_rows": int(n_rows),
        "n_scored": int(n_scored),
        "embedding_sha256": embedding_sha256,
        "revision": revision,
        "baseline_auprc": float(baseline_auprc),
        "bootstrap": int(bootstrap),
        "min_delta_auprc": MIN_DELTA_AUPRC,
        "paired_ci_level": PAIRED_CI_LEVEL,
        "control_repeats": CONTROL_REPEATS,
        "variants": [v["id"] for v in VARIANTS],
    }


def load_checkpoint(path: Path, fingerprint: dict[str, Any], fresh: bool = False) -> dict[str, Any]:
    """The checkpoint to resume from, or an empty one.

    Raises :class:`CheckpointMismatch` if a checkpoint exists for a different
    setup and ``fresh`` is false: silently mixing numbers from two different
    runs is the one thing a resume must never do.
    """
    empty = {
        "fingerprint": fingerprint,
        "variants": {},
        "controls": {},
        "controls_partial": {},
        "memory": {},
    }
    if fresh or not path.exists():
        return empty
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("fingerprint") != fingerprint:
        stored = state.get("fingerprint", {})
        differing = sorted(
            k for k in set(stored) | set(fingerprint) if stored.get(k) != fingerprint.get(k)
        )
        raise CheckpointMismatch(
            f"{path.name} was written by a different setup (differs in: "
            f"{', '.join(differing)}). Re-run with --fresh to discard it."
        )
    for key in ("variants", "controls", "controls_partial", "memory"):
        state.setdefault(key, {})
    return state


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Write atomically, so a stop mid-write cannot leave a corrupt file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _plm_config(config: dict[str, Any]) -> dict[str, Any]:
    """The pipeline config with PLM embeddings switched on for this run only.

    ``features.plm.enabled`` stays false in ``pipeline.yaml`` until the
    experiment says otherwise: the registered rule is that the file changes
    only if a variant wins.
    """
    patched = json.loads(json.dumps(config))
    patched.setdefault("features", {}).setdefault("plm", {})["enabled"] = True
    return patched


def _fold_printer(label: str, monitor: MemoryMonitor) -> Callable[[dict[str, Any]], None]:
    def show(info: dict[str, Any]) -> None:
        perm = (
            f" perm {info['repeat']}/{info['repeats']}" if "repeat" in info else ""
        )
        print(
            f"          {label}{perm} fold {info['index']}/{info['n_folds']} "
            f"(fold id {info['fold']}, {info['n_valid']:,} rows): fit "
            f"{info['fit_seconds']:.1f}s, AUPRC {info['auprc']:.4f}, "
            f"RSS {monitor.rss_mb():.0f} MB (peak {monitor.peak_mb:.0f})",
            flush=True,
        )

    return show


def _control_pass(mean: float, std: float, repeats: int, tolerance: float) -> tuple[float, bool]:
    allowed = max(tolerance, 2 * std / np.sqrt(max(repeats, 1)))
    return float(allowed), bool(abs(mean - 0.5) <= allowed)


def permuted_labels(y: np.ndarray, seed: int, repeat: int) -> np.ndarray:
    """The G4 convention: permutation ``repeat`` uses seed ``seed + 1000 + repeat``."""
    rng = np.random.default_rng(seed + 1000 + repeat)
    return rng.permutation(np.asarray(y).astype(int))


def control_permutation(
    matrix: Any,
    y: np.ndarray,
    assignment: Any,
    model_name: str,
    blocks: list[str] | None,
    seed: int,
    config: dict[str, Any],
    repeat: int,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> float:
    """Pooled OOF AUROC of one shuffled-label permutation.

    Exactly one iteration of :func:`sepiq_b.cv.shuffled_label_control` (same
    permutation seed, same block restriction, same CV call), split out so each
    permutation can be checkpointed. ``tests/test_esm2_experiment.py`` checks
    the two agree to the last bit.
    """
    working = matrix if blocks is None else restrict_to_blocks(matrix, blocks)
    result = run_cross_validation(
        working,
        permuted_labels(y, seed, repeat),
        assignment,
        model_name=model_name,
        seed=seed,
        config=config,
        progress=progress,
    )
    auroc = float(result.overall.auroc)
    del result, working
    gc.collect()
    return auroc


def ensemble_control_permutation(
    handcrafted: Any,
    plm_matrix: Any,
    y: np.ndarray,
    assignment: Any,
    seed: int,
    config: dict[str, Any],
    repeat: int,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> float:
    """E4's control, one permutation: both arms refitted on the SAME permuted
    labels, their OOF scores rank-averaged within fold, then scored.

    The arms are the ones E4 actually uses -- the handcrafted LightGBM and the
    ESM-2 logistic head -- so this tests the ensemble's own plumbing rather
    than the two arms' separately.
    """
    from sklearn.metrics import roc_auc_score

    permuted = permuted_labels(y, seed, repeat)
    arms = [
        run_cross_validation(
            matrix,
            permuted,
            assignment,
            name,
            seed=seed,
            config=config,
            progress=(
                None
                if progress is None
                else lambda info, n=name: progress({**info, "arm": n})
            ),
        )
        for matrix, name in ((handcrafted, "lightgbm"), (plm_matrix, "logistic_plm"))
    ]
    mask = arms[0].scored_mask
    folds = assignment.fold_of_row[mask]
    ensemble = rank_average([a.oof[mask] for a in arms], folds=folds)
    auroc = float(roc_auc_score(permuted[mask], ensemble))
    del arms, ensemble
    gc.collect()
    return auroc


def summarise_control(
    scores: list[float], tolerance: float, model: str, note: str
) -> dict[str, Any]:
    """The registered pass rule over the finished permutations."""
    array = np.array([v for v in scores if np.isfinite(v)], dtype=float)
    mean = float(array.mean()) if len(array) else float("nan")
    std = float(array.std(ddof=0)) if len(array) else float("nan")
    allowed, passed = _control_pass(mean, std, int(len(array)), tolerance)
    return {
        "mean_auroc": mean,
        "std_auroc": std,
        "repeats": int(len(array)),
        "per_permutation_auroc": [float(v) for v in scores],
        "allowed_deviation": allowed,
        "passed": passed,
        "model": model,
        "note": note,
    }


def _verdict(
    paired: dict[str, Any],
    per_fold_delta: list[float],
    control_passed: bool,
) -> dict[str, Any]:
    """The four registered criteria, applied without interpretation."""
    criteria = {
        "size_delta_ge_0.033": bool(paired["delta"] >= MIN_DELTA_AUPRC),
        "paired_ci_excludes_zero": bool(paired["excludes_zero"]),
        "all_folds_improve": bool(len(per_fold_delta) > 0)
        and all(d > 0 for d in per_fold_delta),
        "control_clean": bool(control_passed),
    }
    won = all(criteria.values())
    if won:
        wording = "pre-registered win"
    elif not paired["excludes_zero"]:
        wording = "indistinguishable from the baseline"
    elif paired["ci_high"] < 0:
        wording = "worse than the baseline"
    else:
        wording = "detectable but below the pre-registered threshold; not adopted"
    return {"criteria": criteria, "won": won, "wording": wording}


def _per_fold_summary(y: np.ndarray, scores: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    per_fold = [
        compute_metrics(y[folds == f], scores[folds == f]) for f in np.unique(folds)
    ]
    return {
        metric: {
            "mean": float(np.mean([r.get(metric) for r in per_fold])),
            "std": float(np.std([r.get(metric) for r in per_fold])),
            "per_fold": [float(r.get(metric)) for r in per_fold],
        }
        for metric in ("auprc", "auroc", "mcc", "balanced_accuracy")
    }


def main(argv: list[str] | None = None) -> int:  # noqa: C901
    args = parse_args(argv)
    # LightGBM is fitted on a named frame and scored on an array; harmless.
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    started_at = dt.datetime.now(dt.timezone.utc)
    monitor = MemoryMonitor(abort_free_mb=args.abort_free_mb)
    schema = load_schema()
    config = load_pipeline_config()
    seed = int(config["seed"])
    tolerance = float(config["gates"]["g4_sanity"]["shuffled_label_auroc_tolerance"])
    memory: dict[str, Any] = {"system_free_mb_at_start": round(monitor.free_mb(), 1)}

    try:
        dataset = load_dataset(args.data_source, schema=schema)
    except DataSourceError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 3

    data_tag, is_mock = dataset.tag, dataset.is_mock
    print(f"\nESM-2 experiment (pre-registered) - data: {data_tag}", flush=True)
    if is_mock:
        print("  [MOCK] synthetic corpus; every number below is a smoke test.")
    print("-" * 74)

    include_soft = bool(
        config.get("training", {}).get("include_non_sig_as_soft_negatives", False)
    )
    subset, y, weights = label_to_binary(
        dataset.frame, schema=schema, include_non_sig=include_soft
    )
    # Only the labelled rows are needed from here on. Holding the full table
    # (1.84M rows on the real corpus) for the rest of the run cost ~1.4 GB of
    # RSS for nothing; release it now. Row order is untouched, so the folds
    # are the registered ones.
    subset = subset.copy()
    memory["rss_with_full_table_mb"] = round(monitor.rss_mb(), 1)
    del dataset
    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:  # pragma: no cover - pyarrow is a hard dependency today
        pass
    memory["rss_after_release_mb"] = round(monitor.rss_mb(), 1)
    print(
        f"  released the full table: RSS {memory['rss_with_full_table_mb']:.0f} -> "
        f"{memory['rss_after_release_mb']:.0f} MB",
        flush=True,
    )

    assignment = make_grouped_folds(
        subset, y, schema=schema, config=config, grouping=GROUPING_LINKAGE
    )
    groups = assignment.group_of_row
    sequences = subset[schema.column("sequence")].astype(str).tolist()
    print(
        f"  rows {len(subset):,}  positives {int(y.sum()):,}  "
        f"groups {len(np.unique(groups)):,}  folds {assignment.n_splits} "
        f"({assignment.grouping}, hold-out {assignment.holdout_fold} excluded)"
    )

    # -- the embedding cost, reported BEFORE anything is downloaded ----------
    patched = _plm_config(config)
    plan = plan_embedding(len(sequences), config=patched)
    print("\n" + plan.render())
    if args.plan_only:
        print("\n--plan-only: nothing downloaded, nothing embedded.")
        return 0

    # -- guard 1: the registered baseline, bit-for-bit ----------------------
    print("\n  [1/3] reproducing the registered handcrafted baseline", flush=True)
    handcrafted = build_feature_matrix(subset, schema=schema, config=config)
    monitor.reset()
    baseline_cv = run_cross_validation(
        handcrafted,
        y,
        assignment,
        "lightgbm",
        seed=seed,
        config=config,
        sample_weight=weights if include_soft else None,
        progress=_fold_printer("baseline", monitor),
    )
    memory["baseline_peak_rss_mb"] = round(monitor.peak_mb, 1)
    baseline_auprc = baseline_cv.overall.get("auprc")
    matches = baseline_auprc == REGISTERED_BASELINE_AUPRC
    print(
        f"        AUPRC {baseline_auprc:.10f} vs registered "
        f"{REGISTERED_BASELINE_AUPRC:.10f} -> "
        f"{'identical' if matches else 'DIFFERENT'}",
        flush=True,
    )
    if not matches and not (args.skip_integrity and is_mock):
        print(
            "\n  STOPPING: the baseline does not reproduce the registered value, so "
            "the split, features or seed differ from the pre-registered ones and no "
            "comparison against the registered baseline would be valid.\n"
            f"  difference: {baseline_auprc - REGISTERED_BASELINE_AUPRC:+.3e}",
            file=sys.stderr,
        )
        return 1

    # -- the embeddings -----------------------------------------------------
    print("\n  [2/3] embedding the labelled sequences", flush=True)
    try:
        embeddings, meta = embed(
            sequences,
            config=patched,
            acknowledge_download=args.acknowledge_download,
            batch_size=args.batch_size,
            device=args.device,
            return_metadata=True,
        )
    except Exception as exc:
        print(f"\n  {type(exc).__name__}: {exc}\n", file=sys.stderr)
        return 1
    how = "cache hit" if meta["cache_hit"] else f"{meta['wall_seconds']}s"
    print(
        f"        {embeddings.shape[0]:,} x {embeddings.shape[1]} float32 on "
        f"{meta['device_name']}  revision {meta['revision'][:12]}  {how}",
        flush=True,
    )
    del sequences
    plm_matrix = plm_feature_matrix(embeddings)

    fold_of_scored = assignment.fold_of_row[baseline_cv.scored_mask]
    y_scored = y[baseline_cv.scored_mask]
    groups_scored = groups[baseline_cv.scored_mask]
    baseline_scored = baseline_cv.scored_oof
    baseline_fold_auprc = [
        compute_metrics(
            y_scored[fold_of_scored == f], baseline_scored[fold_of_scored == f]
        ).get("auprc")
        for f in np.unique(fold_of_scored)
    ]

    # -- the checkpoint -----------------------------------------------------
    stem = args.out or "esm2_results"
    partial_path = REPORT_DIR / (
        PARTIAL_NAME if stem == "esm2_results" else f"{stem}_partial.json"
    )
    fingerprint = run_fingerprint(
        data_tag=data_tag,
        seed=seed,
        n_rows=len(subset),
        n_scored=int(baseline_cv.scored_mask.sum()),
        embedding_sha256=meta["embedding_sha256"],
        revision=str(meta["revision"]),
        baseline_auprc=float(baseline_auprc),
        bootstrap=args.bootstrap,
    )
    try:
        state = load_checkpoint(partial_path, fingerprint, fresh=args.fresh)
    except CheckpointMismatch as exc:
        print(f"\n  STOPPING: {exc}", file=sys.stderr)
        return 1
    state["memory"].update(memory)
    state["invocations"] = int(state.get("invocations", 0)) + 1
    if state["variants"]:
        print(
            f"\n  resuming from reports/{partial_path.name}: "
            f"{', '.join(sorted(state['variants']))} already finished",
            flush=True,
        )
    for vid, control in state["controls"].items():
        if not control["passed"]:
            print(
                f"\n  STOPPING: the checkpoint records a failed control for {vid}. "
                "A resume does not get a second try at a control.",
                file=sys.stderr,
            )
            return 1

    # -- the variants, one at a time, each followed by its control ----------
    print(
        f"\n  [3/3] the {len(VARIANTS)} pre-registered variants, run order "
        f"{' -> '.join(RUN_ORDER)}, each followed by its shuffled-label control",
        flush=True,
    )
    oof_by_variant: dict[str, np.ndarray] = {}

    def over_budget(step: str, quiet: bool = False) -> bool:
        """True once the per-invocation time budget is spent (then resume)."""
        if args.time_budget_min is None:
            return False
        elapsed = (dt.datetime.now(dt.timezone.utc) - started_at).total_seconds() / 60
        if elapsed < args.time_budget_min:
            return False
        if not quiet:
            print(
                f"\n  PAUSING before {step}: {elapsed:.1f} min elapsed >= "
                f"--time-budget-min {args.time_budget_min:g}. Checkpoint saved; "
                "re-run the same command to resume.",
                flush=True,
            )
        return True

    def e1_scores() -> np.ndarray:
        """E1's OOF scores; recomputed (cheap) if E1 was finished in a prior run."""
        if "E1" not in oof_by_variant:
            cv = run_cross_validation(
                plm_matrix, y, assignment, "logistic_plm", seed=seed, config=config
            )
            recorded = state["variants"]["E1"]["overall"]["auprc"]
            if cv.overall.get("auprc") != recorded:
                raise RuntimeError(
                    "E1 recomputed for E4 does not match its checkpointed AUPRC "
                    f"({cv.overall.get('auprc')!r} vs {recorded!r}); not deterministic"
                )
            oof_by_variant["E1"] = cv.scored_oof
        return oof_by_variant["E1"]

    def fit_variant(vid: str, variant: dict[str, Any], name: str | None) -> dict[str, Any]:
        """Fit and score one variant against the baseline; aggregate entry only."""
        started = time.perf_counter()
        monitor.reset()
        if vid == "E4":
            # Rank average of the baseline's and E1's out-of-fold scores,
            # within fold. No model is fitted, so there is nothing to seed.
            scored = rank_average([baseline_scored, e1_scores()], folds=fold_of_scored)
            entry: dict[str, Any] = {
                "model": "rank_average(lightgbm, logistic_plm)",
                "n_scored": int(len(scored)),
                "n_folds": int(len(np.unique(fold_of_scored))),
                "overall": compute_metrics(y_scored, scored).as_dict(),
                "per_fold_summary": _per_fold_summary(y_scored, scored, fold_of_scored),
                "n_features": 2,
                "bootstrap": {
                    metric: bootstrap_metric(
                        y_scored,
                        scored,
                        metric=metric,
                        n_resamples=args.bootstrap,
                        seed=seed,
                        groups=groups_scored,
                    ).as_dict()
                    for metric in ("auprc", "auroc", "mcc")
                },
            }
        else:
            full = append_plm_block(handcrafted, embeddings) if vid == "E3" else plm_matrix
            model = build_model(name, seed=seed, config=config)
            model_matrix = matrix_for_model(
                model, subset, schema=schema, config=config, full_matrix=full
            )
            del model, full
            cv = run_cross_validation(
                model_matrix,
                y,
                assignment,
                name,
                seed=seed,
                config=config,
                sample_weight=weights if include_soft else None,
                progress=_fold_printer(vid, monitor),
            )
            del model_matrix
            gc.collect()
            scored = cv.scored_oof
            entry = cv.as_dict()
            entry["bootstrap"] = {
                metric: bootstrap_cv_metric(
                    cv,
                    y,
                    metric=metric,
                    n_resamples=args.bootstrap,
                    seed=seed,
                    groups=groups,
                )
                for metric in ("auprc", "auroc", "mcc")
            }
            del cv

        if vid == "E1":
            oof_by_variant["E1"] = scored
        # Paired comparison against the baseline on identical rows.
        paired = paired_bootstrap_delta(
            y_scored,
            baseline_scored,
            scored,
            metric="auprc",
            n_resamples=args.bootstrap,
            level=PAIRED_CI_LEVEL,
            seed=seed,
            groups=groups_scored,
        )
        variant_fold_auprc = entry["per_fold_summary"]["auprc"]["per_fold"]
        entry.update(
            {
                "id": vid,
                "features": variant["features"],
                "head": variant["head"],
                "paired_delta_auprc": paired.as_dict(),
                "per_fold_delta_auprc": [
                    float(v - b) for v, b in zip(variant_fold_auprc, baseline_fold_auprc)
                ],
                "seconds": round(time.perf_counter() - started, 2),
                "peak_rss_mb": round(monitor.peak_mb, 1),
            }
        )
        del scored
        gc.collect()
        o = entry["overall"]
        print(
            f"        {vid} AUPRC {o['auprc']:.4f} (d {paired.delta:+.4f}, "
            f"{PAIRED_CI_LEVEL * 100:.2f}% CI [{paired.low:+.4f}, {paired.high:+.4f}])  "
            f"AUROC {o['auroc']:.4f}  MCC {o['mcc']:.4f}  "
            f"[{entry['seconds']:.1f}s, peak RSS {entry['peak_rss_mb']:.0f} MB]",
            flush=True,
        )
        return entry

    for vid in RUN_ORDER:
        variant = VARIANT_BY_ID[vid]
        name = variant["model"]
        matrix = None
        if vid in state["variants"] and vid in state["controls"]:
            print(f"\n      {vid}: finished in a previous run (checkpoint); skipped")
            continue
        print(f"\n      {vid} - {variant['features']}, {variant['head']}", flush=True)
        if vid in state["variants"]:
            print(f"        {vid} fit: finished in a previous run (checkpoint)", flush=True)
        else:
            if over_budget(vid) or not has_headroom(monitor, args.min_free_mb, vid):
                save_checkpoint(partial_path, state)
                return EXIT_TIME_BUDGET if over_budget(vid, quiet=True) else EXIT_LOW_MEMORY
            state["variants"][vid] = fit_variant(vid, variant, name)
            save_checkpoint(partial_path, state)

        # -- this variant's control, one checkpointed permutation at a time --
        done = state["controls_partial"].setdefault(vid, {"auroc": [], "seconds": [], "peak_rss_mb": []})
        while len(done["auroc"]) < CONTROL_REPEATS:
            repeat = len(done["auroc"])
            step = f"{vid} control perm {repeat + 1}/{CONTROL_REPEATS}"
            if over_budget(step) or not has_headroom(monitor, args.min_free_mb, step):
                save_checkpoint(partial_path, state)
                return EXIT_TIME_BUDGET if over_budget(step, quiet=True) else EXIT_LOW_MEMORY
            monitor.reset()
            perm_started = time.perf_counter()
            printer = _fold_printer(f"{vid} control", monitor)
            show = lambda info, r=repeat: printer({**info, "repeat": r + 1, "repeats": CONTROL_REPEATS})  # noqa: E731
            if vid == "E4":
                auroc = ensemble_control_permutation(
                    handcrafted, plm_matrix, y, assignment, seed, config, repeat, show
                )
            else:
                if vid == "E3" and matrix is None:
                    matrix = append_plm_block(handcrafted, embeddings)
                auroc = control_permutation(
                    matrix if vid == "E3" else plm_matrix,
                    y,
                    assignment,
                    name,
                    None if vid == "E3" else ["plm"],
                    seed,
                    config,
                    repeat,
                    show,
                )
            done["auroc"].append(auroc)
            done["seconds"].append(round(time.perf_counter() - perm_started, 2))
            done["peak_rss_mb"].append(round(monitor.peak_mb, 1))
            save_checkpoint(partial_path, state)
            print(
                f"        {step}: AUROC {auroc:.4f}  [{done['seconds'][-1]:.1f}s, "
                f"peak RSS {done['peak_rss_mb'][-1]:.0f} MB]",
                flush=True,
            )
        matrix = None
        gc.collect()

        control = summarise_control(
            done["auroc"],
            tolerance,
            model="rank_average(lightgbm, logistic_plm)" if vid == "E4" else name,
            note=(
                "both arms refitted per permutation, then rank-averaged"
                if vid == "E4"
                else "labels permuted within the fixed grouped-fold structure"
            ),
        )
        control["seconds"] = round(float(sum(done["seconds"])), 2)
        control["peak_rss_mb"] = float(max(done["peak_rss_mb"]))
        print(
            f"        {vid} control AUROC {control['mean_auroc']:.4f} +/- "
            f"{control['std_auroc']:.4f} over {control['repeats']} permutations "
            f"(allowed |d| <= {control['allowed_deviation']:.4f}) -> "
            f"{'OK' if control['passed'] else 'NOT CHANCE'}  "
            f"[{control['seconds']:.1f}s, peak RSS {control['peak_rss_mb']:.0f} MB]",
            flush=True,
        )
        state["controls"][vid] = control
        save_checkpoint(partial_path, state)
        if not control["passed"]:
            print(
                f"\n  STOPPING: shuffled-label control strays from chance for {vid} "
                "(the registered rule is two-sided). Something is leaking or broken, "
                "so no variant metric is reported as a result.",
                file=sys.stderr,
            )
            return 1

    # -- the verdicts -------------------------------------------------------
    results = {v["id"]: state["variants"][v["id"]] for v in VARIANTS}
    controls = {v["id"]: state["controls"][v["id"]] for v in VARIANTS}
    print("\n  verdicts (four registered criteria, all required)")
    for vid, entry in results.items():
        verdict = _verdict(
            entry["paired_delta_auprc"],
            entry["per_fold_delta_auprc"],
            controls[vid]["passed"],
        )
        entry["verdict"] = verdict
        met = sum(verdict["criteria"].values())
        print(f"        {vid}: {verdict['wording']} ({met}/4 criteria)")

    winners = [v for v, e in results.items() if e["verdict"]["won"]]
    print(
        "\n  RESULT: "
        + (
            f"pre-registered criterion MET by {', '.join(winners)}"
            if winners
            else "pre-registered criterion NOT met by any variant; "
            "the handcrafted baseline stands"
        )
    )

    state["memory"]["run_peak_rss_mb"] = round(monitor.run_peak_mb, 1)
    monitor.stop()
    payload = {
        "experiment": "esm2_preregistration.md",
        "data_source": args.data_source,
        "data_tag": data_tag,
        "is_mock": is_mock,
        "seed": seed,
        "grouping": assignment.grouping,
        "n_rows_labelled": int(len(subset)),
        "n_positive": int(y.sum()),
        "n_scored": int(baseline_cv.scored_mask.sum()),
        "n_groups": int(len(np.unique(groups))),
        "n_splits": assignment.n_splits,
        "holdout_fold": assignment.holdout_fold,
        "embedding": {k: v for k, v in meta.items() if k != "note"},
        "registered": {
            "baseline_auprc": REGISTERED_BASELINE_AUPRC,
            "baseline_auprc_reproduced": float(baseline_auprc),
            "reproduced_exactly": bool(matches),
            "min_delta_auprc": MIN_DELTA_AUPRC,
            "paired_ci_level": PAIRED_CI_LEVEL,
            "prevalence_floor": PREVALENCE_FLOOR,
            "one_nn_lookup_auprc": ONE_NN_LOOKUP_AUPRC,
        },
        "baseline": {
            "model": "lightgbm (handcrafted)",
            "overall": baseline_cv.overall.as_dict(),
            "per_fold_summary": baseline_cv.summary,
            "seconds": round(baseline_cv.seconds, 2),
            "n_features": handcrafted.shape[1],
            "bootstrap": {
                metric: bootstrap_cv_metric(
                    baseline_cv,
                    y,
                    metric=metric,
                    n_resamples=args.bootstrap,
                    seed=seed,
                    groups=groups,
                )
                for metric in ("auprc", "auroc", "mcc")
            },
        },
        "variants": results,
        "controls": controls,
        "winners": winners,
        "run_order": list(RUN_ORDER),
        "invocations": int(state["invocations"]),
        "memory": state["memory"],
        "bootstrap_resamples": args.bootstrap,
        "computed_at": started_at.isoformat(timespec="seconds"),
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{stem}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (REPORT_DIR / f"{stem}.md").write_text(render_markdown(payload), encoding="utf-8")
    # The run is complete, so the checkpoint has served its purpose.
    partial_path.unlink(missing_ok=True)
    print(f"\n  wrote reports/{stem}.md and reports/{stem}.json\n")
    return 0


def render_markdown(payload: dict[str, Any]) -> str:
    """The results page. Aggregate only; every variant appears, winners or not."""
    mock = payload["is_mock"]
    tag = "MOCK" if mock else payload["data_tag"]
    reg = payload["registered"]
    emb = payload["embedding"]
    base = payload["baseline"]["overall"]
    base_folds = payload["baseline"]["per_fold_summary"]["auprc"]

    lines: list[str] = [
        f"# Frozen, mean-pooled `{emb['checkpoint'].split('/')[-1]}` embeddings "
        "on the leak-free split: results",
        "",
        f"Finished {payload['finished_at']} from `{payload['data_source']}` "
        f"(**{tag}**), seed {payload['seed']}, in "
        f"{payload.get('invocations', 1)} invocation(s) of the script "
        "(a run stopped by its time or memory budget resumes from a checkpoint; "
        "every resume re-checks the baseline bit-for-bit).",
        "",
    ]
    if mock:
        lines += [
            "> **MOCK data.** Every number on this page is a pipeline smoke test "
            "and says nothing about the real task.",
            "",
        ]
    lines += [
        "Protocol, variants and decision rule were fixed in advance in "
        "[`esm2_preregistration.md`](esm2_preregistration.md), committed before "
        "any model ran. All four pre-registered variants are reported below, "
        "including the ones that lose.",
        "",
        "## What this page is, and is not, evidence about",
        "",
        "**Tested:** *frozen, mean-pooled* embeddings from "
        f"`{emb['checkpoint']}` -- the **smallest** ESM-2 checkpoint "
        f"({emb['dim']} dims) -- at a pinned revision, used as features for the "
        "four pre-registered variants below, against the handcrafted LightGBM "
        "baseline on one split. No weights were updated: every variant is a "
        "head fitted on fixed vectors.",
        "",
        "**Not tested, and therefore not claimed either way:**",
        "",
        "- larger ESM-2 checkpoints (150M, 650M) or other protein language "
        "models (ProtT5, AbLang, AntiBERTy);",
        "- **fine-tuning** or any form of domain adaptation of the encoder;",
        "- **per-residue** features, or pooling restricted to the CDRs, rather "
        "than one mean over the whole sequence;",
        "- attention- or contact-map-derived features;",
        "- any pooling of an intermediate layer (only the last layer was used).",
        "",
        "So the finding below is about **this representation**, not about ESM-2 "
        "as a model, and not about protein language models in general.",
        "",
        "## What was held fixed",
        "",
        f"- {payload['n_rows_labelled']:,} labelled rows, "
        f"{payload['n_positive']:,} positive; "
        f"{payload['n_scored']:,} scored out-of-fold rows",
        f"- {payload['grouping']} grouping, {payload['n_groups']:,} groups, "
        f"{payload['n_splits']} folds, hold-out fold "
        f"{payload['holdout_fold']} excluded",
        f"- baseline reproduced bit-for-bit: "
        f"{reg['baseline_auprc_reproduced']:.10f} vs registered "
        f"{reg['baseline_auprc']:.10f} -> "
        f"**{'identical' if reg['reproduced_exactly'] else 'DIFFERENT'}**",
        "",
        "## The embedding",
        "",
        f"| | |",
        "|---|---|",
        f"| checkpoint | `{emb['checkpoint']}` |",
        f"| revision | `{emb['revision']}` |",
        f"| pooling | {emb['pooling']}, {emb['layer']}, {emb['dtype']} |",
        f"| shape | {emb['n_sequences']:,} x {emb['dim']} |",
        f"| device | {emb['device_name']} |",
        f"| wall time | {emb['wall_seconds']} s |",
        f"| peak GPU memory | "
        f"{emb['peak_gpu_mb'] if emb['peak_gpu_mb'] is not None else 'n/a (CPU)'} MB |",
        f"| peak process RSS | {emb['peak_process_rss_mb']} MB |",
        f"| cache | {'hit: the rows above describe the run that computed it' if emb.get('cache_hit') else 'computed in this run'} |",
        f"| torch / transformers | {emb['torch']} / {emb['transformers']} |",
        f"| SHA-256 | `{emb['embedding_sha256'][:32]}...` |",
        "",
        "Cached under `track_b/cache/plm/` (gitignored) with that digest beside "
        "it, so the run is reproducible without the embeddings entering git.",
        "",
        "## Results",
        "",
        "Pooled out-of-fold, same rows for every row of the table. "
        f"Cluster-bootstrap CIs, B = {payload['bootstrap_resamples']:,}, "
        "resampling linkage groups.",
        "",
        "| Variant | Features | AUPRC | 95% CI | AUROC | MCC | bal. acc. | "
        "fold mean ± sd |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def row(label: str, features: str, overall: dict[str, Any], boot: dict[str, Any], folds: dict[str, Any]) -> str:
        ci = boot["auprc"]
        return (
            f"| {label} | {features} | **{overall['auprc']:.4f}** | "
            f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] | "
            f"{overall['auroc']:.4f} | {overall['mcc']:.4f} | "
            f"{overall['balanced_accuracy']:.4f} | "
            f"{folds['mean']:.4f} ± {folds['std']:.4f} |"
        )

    lines.append(
        row(
            "**baseline**",
            "handcrafted (8,651)",
            base,
            payload["baseline"]["bootstrap"],
            base_folds,
        )
    )
    for vid, entry in payload["variants"].items():
        lines.append(
            row(
                vid,
                entry["features"],
                entry["overall"],
                entry["bootstrap"],
                entry["per_fold_summary"]["auprc"],
            )
        )
    lines += [
        f"| _prevalence floor_ | _all-positive_ | _{reg['prevalence_floor']:.4f}_ | "
        "_-_ | _0.5000_ | _0.0000_ | _0.5000_ | _-_ |",
        f"| _1-NN lookup_ | _no fitting_ | _{reg['one_nn_lookup_auprc']:.4f}_ | "
        "_-_ | _-_ | _-_ | _-_ | _-_ |",
        "",
        "The baseline's CI is recomputed here with the same procedure and seed; "
        "it is the same model on the same rows as `cv_metrics.md`.",
        "",
        "## Against the baseline, paired",
        "",
        "Δ = variant − baseline AUPRC, with both models scored on each resampled "
        "set of linkage groups. Paired, because the two share rows and therefore "
        "share noise; comparing two separate intervals for overlap would be far "
        "too conservative. The level is "
        f"{reg['paired_ci_level'] * 100:.2f}%: 95% Bonferroni-adjusted for the "
        f"{N_PREREGISTERED_VARIANTS} pre-registered variants.",
        "",
        "| Variant | Δ AUPRC | adjusted CI | folds improved | Δ per fold | "
        "control AUROC | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for vid, entry in payload["variants"].items():
        paired = entry["paired_delta_auprc"]
        deltas = entry["per_fold_delta_auprc"]
        control = payload["controls"][vid]
        improved = sum(1 for d in deltas if d > 0)
        lines.append(
            f"| {vid} | {paired['delta']:+.4f} | "
            f"[{paired['ci_low']:+.4f}, {paired['ci_high']:+.4f}] | "
            f"{improved}/{len(deltas)} | "
            + ", ".join(f"{d:+.3f}" for d in deltas)
            + f" | {control['mean_auroc']:.4f} "
            f"{'OK' if control['passed'] else 'LEAKING'} | "
            f"{entry['verdict']['wording']} |"
        )

    lines += [
        "",
        "## Was the pre-registered criterion met?",
        "",
    ]
    winners = payload["winners"]
    if winners:
        lines += [
            f"**Yes, by {', '.join(winners)}.** All four registered criteria hold: "
            f"Δ ≥ {reg['min_delta_auprc']}, the adjusted paired interval excludes "
            "zero, every fold improves, and the shuffled-label control is clean.",
            "",
        ]
    else:
        lines += [
            "**No.** No variant satisfies the four criteria fixed in advance "
            f"(Δ ≥ {reg['min_delta_auprc']}, adjusted paired CI excluding zero, "
            "improvement in every fold, clean control).",
            "",
            "The handcrafted LightGBM baseline stays the headline result, and "
            "`features.plm.enabled` stays `false`. **This is the finding, not a "
            "failed run:** a negative result on a pre-registered comparison is "
            "evidence.",
            "",
            "Stated at the width it was measured: **frozen, mean-pooled "
            f"`{emb['checkpoint'].split('/')[-1]}` embeddings do not improve this "
            "classifier on this split.** Not \"ESM-2 does not help\", and not "
            "\"protein language models do not help\" -- neither was tested.",
            "",
            "It points the same way as Track A's Phase 6, without being a "
            "replication of it: Phase 6 used the larger **150M** checkpoint with "
            "**CDR3 mean-pool concatenated with whole-sequence mean-pool** "
            "(1,280 dims) on these same 19,367 labelled rows, but under Track A's "
            "per-competitor framing and its own split, and found no consistent "
            "win either (3/9 comparisons, sign test p = 0.51; "
            "`../../reports/phase6/encoder_comparison.md`). Two different "
            "representations, two different task framings, same direction.",
            "",
        ]
        for vid, entry in payload["variants"].items():
            paired = entry["paired_delta_auprc"]
            lines.append(
                f"- **{vid}** ({entry['features']}): Δ {paired['delta']:+.4f}, "
                f"{entry['verdict']['wording']}."
            )
        lines += [
            "",
            "### Why mean-pooling is a poor fit here (hypothesis, NOT measured)",
            "",
            "**This subsection is an untested explanation, not a finding.** "
            "Nothing in this experiment tested it, and no number above depends "
            "on it. It is recorded because it is the obvious next thing to "
            "check, and because it predicts which follow-up would be worth "
            "running.",
            "",
            "A VHH is mostly framework. The framework regions take up most of "
            "the sequence length and are near-constant across clones in a "
            "single-library panning corpus like this one, while the CDRs carry "
            "the variation that decides whether a clone binds. One mean over "
            "all residue tokens therefore averages the few informative "
            "positions into a much larger, nearly identical background -- "
            "diluting precisely the signal the task needs, and leaving rows "
            "that differ mainly in their CDRs mapped to nearby vectors.",
            "",
            "Two things on this page are consistent with that reading, which is "
            "weaker than evidence for it:",
            "",
            "- the handcrafted features win while containing explicit CDR "
            "extraction and 8,192 hashed 3-mers, neither of which is averaged "
            "across the whole sequence the way a single mean-pool is;",
            f"- E1 and E2 land at {payload['variants']['E1']['overall']['auprc']:.2f}"
            f"-{payload['variants']['E2']['overall']['auprc']:.2f} AUPRC, well "
            f"above the {reg['one_nn_lookup_auprc']:.4f} 1-NN lookup and the "
            f"{reg['prevalence_floor']:.4f} prevalence floor, so the embeddings "
            "clearly carry real signal -- it is the *form* this pooling leaves "
            "it in that the heads cannot exploit, not an absence of signal.",
            "",
            "**The framework-to-CDR length ratio was not measured.** It would "
            "need a pass over the sequences that no committed report provides, "
            "and this pass re-ran nothing, so no figure for it is quoted here. "
            "The closest committed observation is G3's: across 2,000 sampled "
            "validation sequences the median MinHash(5-mer) Jaccard against the "
            "training fold is 0.492 while the exact >=93%-identity "
            "near-duplicate rate is 0.0%, and `reports/gates.md` attributes "
            "that floor to \"the shared VHH framework every clone has in common "
            "regardless of relatedness\" -- i.e. unrelated clones already share "
            "about half their 5-mers. That is about the framework being large "
            "and shared; it does not establish the pooling mechanism above.",
            "",
            "### What would be a different experiment, not a retry",
            "",
            "Per-residue features, pooling restricted to CDR3, or a fine-tuned "
            "head would each change the representation under test, so none is a "
            "re-run of this comparison and none could be reported against this "
            "page's decision rule; each needs its own pre-registration. Note "
            "that CDR3-restricted pooling is not untouched territory: Phase 6 "
            "tried CDR3 ⊕ whole-sequence pooling at 150M on these same rows "
            "under a different framing and found no consistent win, which is a "
            "reason to expect modest returns rather than a reason to skip it. "
            "**Nothing here is planned, scheduled or promised** -- this "
            "paragraph exists so that a future session knows what was and was "
            "not ruled out.",
            "",
        ]

    mem = payload.get("memory", {})
    lines += [
        "## Run cost",
        "",
        "Variants ran one at a time in the order "
        f"{' -> '.join(payload.get('run_order', []))} (cheapest first), each "
        "followed by its own control and checkpointed. Order changes no number.",
        "",
        "| Step | wall time (s) | peak process RSS (MB) |",
        "|---|---|---|",
        f"| baseline re-fit | {payload['baseline']['seconds']} | "
        f"{mem.get('baseline_peak_rss_mb', '-')} |",
    ]
    for vid in payload.get("run_order", []):
        entry = payload["variants"][vid]
        control = payload["controls"][vid]
        lines.append(
            f"| {vid} | {entry.get('seconds', '-')} | {entry.get('peak_rss_mb', '-')} |"
        )
        lines.append(
            f"| {vid} control (x{control['repeats']}) | {control.get('seconds', '-')} | "
            f"{control.get('peak_rss_mb', '-')} |"
        )
    lines += [
        "",
        f"Process RSS with the full table loaded: "
        f"{mem.get('rss_with_full_table_mb', '-')} MB; after releasing it: "
        f"{mem.get('rss_after_release_mb', '-')} MB. Peak RSS over the last "
        f"invocation: {mem.get('run_peak_rss_mb', '-')} MB. Steps resumed from a "
        "checkpoint show the numbers of the invocation that ran them.",
        "",
    ]
    for note in payload.get("notes", []):
        lines += [f"> {note}", ""]
    lines += [
        "## Controls",
        "",
        "| Variant | mean AUROC | sd | permutations | allowed \\|Δ\\| | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for vid, control in payload["controls"].items():
        lines.append(
            f"| {vid} | {control['mean_auroc']:.4f} | {control['std_auroc']:.4f} | "
            f"{control['repeats']} | {control['allowed_deviation']:.4f} | "
            f"{'chance, OK' if control['passed'] else 'NOT CHANCE'} |"
        )
    lines += [
        "",
        "Labels permuted with the fold assignment held fixed, so a leaking split "
        "would show up here as above-chance performance on labels that carry no "
        "information.",
        "",
        "## Amendments",
        "",
        "None: the four variants above are exactly the pre-registered set, with "
        "the pre-registered hyperparameters, and nothing was added after seeing "
        "results.",
        "",
        "---",
        "",
        "Regenerate with `python -u scripts/run_esm2_experiment.py --data-source hf "
        "--acknowledge-download --time-budget-min 7`, repeated until it exits 0 "
        "(exit 5 = paused at the time budget, 4 = paused for memory; both "
        "resume). Aggregate numbers only: no sequence, no per-clone prediction, "
        "no embedding is written here.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
