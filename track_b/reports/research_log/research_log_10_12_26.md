# Research log — 2026-12-10 — Track B: the last three gates, README honesty pass, and the ESM-2 pre-registration

**Branches:** `track-b-gates-789`, `track-b-readme-fixes`, `track-b-esm2`
(current). **Scope:** Track B only; the root `README.md` is the sole file
outside `track_b/` touched, which is the one allowance in CLAUDE.md rule 6.

**One-line summary.** G7–G9 are implemented, so all ten gates now run on real
data (4 PASS, 5 WARN, 1 BLOCKED, 0 FAIL); the README was corrected where it
had drifted from the code; and the ESM-2 comparison was **pre-registered and
committed before any model ran**. The experiment itself is **incomplete** —
the embeddings exist, the variants had not finished when work stopped.

---

## 1. A generated gate-progress table in the README

`track_b/scripts/update_readme_gates.py` regenerates the block between
`<!-- TRACK_B_GATES_START -->` and `<!-- TRACK_B_GATES_END -->` in the root
README from `track_b/reports/gates.json` plus `GATE_SEQUENCE`. It refuses to
run on a MOCK report (top-level tag or any single gate), is idempotent, and is
byte-identical outside the markers — `tests/test_update_readme_gates.py`
checks all four properties, CRLF included.

Pushed straight to `main` as `05d2d74` at Tanish's instruction (no PR).

## 2. G7, G8, G9: the remaining gates

Merged as PR #15, merge commit `9b68281`.

**A fourth gate state, `BLOCKED`.** `PASS` / `WARN` / `BLOCKED` / `FAIL`,
where `BLOCKED` means "implemented and correct, but cannot pass for a reason
outside this repository". It does **not** count as a pass and does **not**
halt the run; only `FAIL` halts. Without that distinction G7's block would
have stopped G8 and G9 from ever producing hygiene and reproducibility
evidence. Written up in CLAUDE.md rule 11.

**G9's name was ambiguous and is now settled.** The root README called G9
"licence", `track_b/README.md`, `pipeline.yaml`, the Makefile and the code all
called it reproducibility. The root README was inheriting Track A's
`docs/gates.md` numbering. G9 is **reproducibility**, and licence provenance
became `licence.*` sub-checks inside it.

**G7 (submission).** Validates against a new machine-readable contract in
`SPEC.md` §10 rather than against anything inferred. It is `BLOCKED` for two
independent reasons, and the second is the decisive one:

1. two contract fields are still `UNKNOWN` — the file-naming pattern and the
   exact `HEADER` target token;
2. the deliverable is DockQ-scored 3D complex coordinates while this pipeline
   produces per-sequence probabilities, so **G7 stays blocked even once the
   format is fully known**.

`submit/writer.py` raises rather than emit any file claiming to be a Track B
entry. G7 `FAIL`s if `allow_guessed_format` is ever set. A test fills the
`UNKNOWN`s in a throwaway spec and asserts the gate flips to PASS/FAIL with no
code change, so the block cannot silently become permanent.

**G8 (hygiene)** wraps `hygiene.py` with one measurement per rule, and gained
an effective-`.gitignore` probe (`git check-ignore --no-index`) and a
sequence-run scan with no exemption for `reports/`. Its Track A baseline is
`6f5c149`, the commit before Track B existed — diffing against `main` would
pass trivially now that Track B is merged.

**G9 (reproducibility)** re-runs the out-of-fold predictions and compares at
tolerance **0.0**; checks seeds, the LightGBM `deterministic` flag,
`reports/environment.txt` against the pinned `requirements.txt`, and the raw
data SHA-256 against `processed_metadata`, `data_check.json` and
`CHECKSUMS.sha256`.

**Real-data run** (`reports/gates.json`, 2026-12-10 08:48:18 UTC,
`data_tag: REAL`):

| Gate | Status |
|---|---|
| G0 spec · G1 schema · G2 labels · G3 splits | WARN |
| G4 sanity · G5 performance | PASS |
| G6 calibration | WARN |
| G7 submission | **BLOCKED** (reasons above) |
| G8 hygiene · G9 reproducibility | PASS |

G9's OOF rerun difference was **0.0** and the raw SHA matched 3/3 recorded
places. No gate failed, and no threshold was loosened to achieve that.

## 3. The README honesty pass

Merged as PR #16, merge commit `7c658b4`. Three kinds of problem, all found by
re-reading the docs against the code rather than by a test failing.

**Stale prose.** G7 was described as failing "by construction" in four places
(root README, `SPEC.md` §4/§9, `reports/task_mismatch.md`, the `g0_spec`
message, `run_baseline.py`'s docstring); it is `BLOCKED`. "G0–G6" became
"G0–G9". `SPEC.md` §4/§9 now name **both** unknowns — the earlier text
mentioned only the file-naming one.

**Commands that did not exist.** An audit of every command in the four docs
found five advertised and missing: `make cv`, `scripts/train_cv.py`,
`scripts/predict.py`, `models/cnn.py`, `models/ensemble.py`. The `cv` target
was removed and the four files moved to a new "Planned, not implemented"
section rather than being written to make the docs true. `make submit-check`
existed but **crashed** (`ModuleNotFoundError`: `sepiq_b` is not pip-installed,
so `python -m` could not import it) — fixed with an explicit `sys.path`.
`tests/test_documented_commands.py` now walks every documented command and
fails if a script, module or make target is missing, or cannot import
`sepiq_b`. Run against the old `main` it flags `train_cv.py`.

**Exit codes for `BLOCKED`.** Decided: **0** when nothing failed and every
blocked gate is in `ACKNOWLEDGED_BLOCKED` (today only `g7_submission`, with
its reason recorded in the script); **2** for any other blocked gate, or for
any block under `--strict-blocked`; **1** for a `FAIL`; **3** when the run
cannot start. Acknowledging a block changes the exit code only — the gate
stays `BLOCKED` in every report and never counts as a pass. A *new* block
(e.g. G0 if Hugging Face access lapsed) still exits 2.

Other contradictions fixed: real reports were called "unlabelled" (they are
tagged `REAL`); `verified_against_real_data` was documented as staying `false`
(set `true` on 2026-12-09); "grouped by 93%-identity cluster" was actually
single-linkage groups; and `train_cv.py`/`predict.py` were said to call
`require_fresh_gates()`, which **nothing** calls. Test count in the README
updated to 440.

## 4. Token advice, made consistent

`63d06c1`. The two READMEs disagreed: the root said authenticate with
`hf auth login` and never pass a token on a command line, while
`track_b/README.md` showed `export HF_TOKEN=hf_...`, which puts the token in
shell history (and in PowerShell's `ConsoleHost_history.txt`). Both now
recommend `hf auth login`, with a secret `HF_TOKEN` environment variable as a
**CI-only** alternative and that caveat stated. No code path changed:
`io.py` still checks the environment first, then the CLI cache.

## 5. ESM-2: pre-registered, then started

**The pre-registration is `b8d4e33`, committed before the experiment script
existed and pushed before any model ran.** It is
`reports/esm2_preregistration.md`, and it fixes in advance:

- the comparison — ESM-2 features vs the handcrafted LightGBM baseline (AUPRC
  **0.7999751388803291**, MCC 0.4800, fold sd 0.0330, from
  `reports/cv_metrics.json`) on the **unchanged** split: linkage grouping,
  8,438 groups, 5 folds, hold-out fold 0 excluded, seed **20261129**, the same
  19,367 labelled rows (15,490 scored out-of-fold);
- the pinned checkpoint `facebook/esm2_t12_35M_UR50D` at revision
  `6fbf070e65b0b7291e7bbcd451118c216cff79d8`;
- exactly four variants — **E1** logistic head on mean-pooled embeddings,
  **E2** LightGBM on embeddings, **E3** handcrafted ⊕ embeddings, **E4** rank
  average of the baseline and E1 — with hyperparameters copied from the models
  they are compared against, so no variant can be tuned while the baseline is
  not;
- the decision rule: a win needs **all four** of ΔAUPRC ≥ **+0.033** (one
  baseline fold sd), a **98.75%** paired cluster-bootstrap interval excluding
  zero (95% Bonferroni-adjusted for four variants, paired because both models
  are scored on the same resampled groups), improvement in **4/4** folds, and a
  clean shuffled-label control;
- that every variant is reported including the losers, and that **"ESM-2 does
  not help" is an acceptable, publishable outcome** — the prior is modest,
  since Track A's Phase 6 found no consistent ESM-2 win on this corpus.

**Code written since (uncommitted at the time of writing):**
`scripts/run_esm2_experiment.py`, `features/plm.py` extended (pinned revision,
residue-only mean pooling, cache keyed by model+revision+pooling+row set with a
metadata JSON recording the array's SHA-256),
`eval/metrics.py::paired_bootstrap_delta` and `rank_average`, two model classes
`logistic_plm`/`lightgbm_plm`, and `revision`/`pooling` keys in
`pipeline.yaml`. `features.plm.enabled` stays **`false`**: the script enables
embeddings in-memory for its own run only, because the registered rule is that
the config changes only if a variant wins.

**Where the run got to.** The split-integrity guard (re-fit the baseline and
require the registered AUPRC bit-for-bit) and the embedding step completed; the
variants and controls had not finished when work was stopped. From the cache
metadata (`track_b/cache/plm/…json`, gitignored):

| | |
|---|---|
| download | 136.0 MB (`model.safetensors`), revision as pinned |
| embedded | 19,367 × 480 float32, residue-mean, last layer |
| device | NVIDIA RTX 4060 Laptop GPU, torch 2.11.0+cu128 / transformers 5.15.0 |
| wall time | **97.9 s** |
| peak GPU memory | **332.6 MB** (batch 32) |
| peak process RSS | 2,788.8 MB |
| embedding SHA-256 | `94ae38682c3843a3…` |

**No ESM-2 result exists yet, and none is reported here.** `reports/
esm2_results.md` has not been written. The remaining work is: finish the four
variants and their five-permutation controls, write the results page, and
apply the registered decision rule.

**One quirk worth recording:** `plm.weights_cached()` returns `False` even
though the weights are on disk, because it probes the default `main` revision
while the download used the pinned commit SHA. Harmless (it only gates the
download-acknowledgement prompt) but it should take the revision.

---

## State at stop

- `main` is at `7c658b4`; branch `track-b-esm2` is at `b8d4e33` and pushed.
- Working tree, uncommitted: `scripts/run_esm2_experiment.py` (new),
  `configs/pipeline.yaml`, `src/sepiq_b/eval/metrics.py`,
  `src/sepiq_b/features/plm.py`, `src/sepiq_b/models/baselines.py`.
- `pytest -q`: **440 passed** (`../.venv/Scripts/python.exe -m pytest -q`).
  Tests for the new embedding-cache and feature paths are **not written yet**.
- Full-history safety scan over 182 commits: every check 0 — no data-shaped
  file, no path under `data/`/`artifacts/`/`cache/`, nothing over 5 MB, no
  token-shaped string, no sequence-shaped run in any version of `reports/`.
- No PR opened for the ESM-2 branch.

---

*Data: `sepiq-2026/SEPIQ-2026-training-data-Track-B` (gated; SEPIQ/COGNANO).
Aggregate statistics only — no sequence, per-clone value or embedding appears
in this log, and embeddings live only in the gitignored cache. This work is
Tier-2 supervision, not a Track B submission: the official Track B deliverable
is atomic complex structures assessed by CAPRI (`track_b/SPEC.md` §1).*
