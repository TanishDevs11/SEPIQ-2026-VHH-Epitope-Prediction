# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-09-12 — H-branch PR #12 triage: WSL fix + experiment harness landed, stale bundle rejected

**What happened.** PR #12 (`H-branch` -> `main`) claimed to fix ANARCI-on-WSL
and add a CDR ablation experiment, but its base predates Phase 5 on `main`
(diverged 2026-07-26) — the recurring stale-base pattern from this
contributor (PRs #3/#5/#7). Diagnosis confirmed a partial "sync" commit had
already brought the invariant source files (`her2_numbering.py`,
`priors.py`, `features.py`, `clustering.py`, `embeddings.py`, `submissions/`,
frozen `splits.parquet`/`labels.parquet`) forward byte-identical to `main` —
so the catastrophic risk (a numbering reversion) never materialized. The
real regressions were confined to docs/reports: `docs/gates.md` reverted
G2b from CLOSED back to BLOCKED/PROVISIONAL, `README.md` reverted to the
pre-Phase-9 status board, `requirements.txt` dropped ANARCI/torch/
transformers/ImmuneBuilder and other deps, `.gitignore` dropped
`data/external/*` patterns, and `reports/phase6/` was deleted wholesale.

**What was kept.** Extracted exactly the two genuinely-new items onto a
fresh branch off current `main` (PR #13, merged as a fast-forward):
1. `src/numbering.py`'s Windows->WSL path fix (`windows_path.as_posix()`
   instead of `str(windows_path)`) — verified live against this repo's
   actual (space-containing) path, and end-to-end through a real WSL/ANARCI
   call. Existing numbering cache already at the known-good 19,365/19,367.
2. `scripts/run_experiment1.py`, a dev-fold-only (1-4) CDR-feature ablation
   harness. Found and fixed a real compatibility bug while verifying it:
   the ported script hardcoded old CamelCase model names (`LightGBM`,
   `RandomForest`) that no longer match current main's registry
   (`lightgbm`, `random_forest`), so its result tables silently came out
   empty. Fixed and re-verified: reproduces the locked arm-H dev baselines
   within ~1%, never uses `fold == "frozen_test"` in its GO/NO_GO selection
   (frozen fold 0 is evaluated by the shared `model_sweep.run_sweep()` for
   reporting only), and touches no frozen artifact or the deployed
   submission. Its dev-CV baselines (Pert ~0.976, Trast ~0.968) are
   optimistic relative to this project's frozen-test numbers (0.935/0.946,
   the documented CV-optimism finding) — a header note in the script and
   its `summary.txt` output flag that any GO verdict needs a frozen-test
   re-check before adoption, not just the dev-CV bar.

**Post-merge verification.** `her2_numbering.py` byte-identical to pre-PR
`main`, G2b still CLOSED in `docs/gates.md`, 43/43 tests green,
`python -m src.submit --validate` passes at 3,120 rows (5 x 624) with
correct P04626 full-length numbering. PR #12 closed with a one-line
supersession note, no itemized review (per instruction).
