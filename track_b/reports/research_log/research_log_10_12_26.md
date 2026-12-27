# Research log — 2026-12-10 — Track B: the last three gates, README honesty pass, the ESM-2 pre-registration and result, and the scoping pass

**Branches:** `track-b-gates-789`, `track-b-readme-fixes`, `track-b-esm2`,
`track-b-esm2-scope` (current). **Scope:** Track B only; the root `README.md` is the sole file
outside `track_b/` touched, which is the one allowance in CLAUDE.md rule 6.

**One-line summary.** G7–G9 are implemented, so all ten gates now run on real
data (4 PASS, 5 WARN, 1 BLOCKED, 0 FAIL); the README was corrected where it
had drifted from the code; and the ESM-2 comparison was **pre-registered and
committed before any model ran**, then run: **no variant met the registered
criterion**, so **frozen, mean-pooled** ESM-2 embeddings are documented as
tried-and-not-adopted and the handcrafted baseline stays the headline (§6).
A later documentation-only pass narrowed that claim to what was actually
tested and recorded the suspected mechanism as an explicit hypothesis (§7).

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

## 6. ESM-2: the run, the memory problem, and the result

**The first real run was killed.** Claude Code's low-memory guard stopped the
background process while the variants were running (no output survived: stdout
was block-buffered to a file). The guard was left on: disabling it would trade
a stopped run for a machine driven into swap. Instead the memory was measured,
then fixed.

**Measured, per phase** (scratch profiler, peak process RSS):

| | |
|---|---|
| real load of the full table | peak 1,980 MB; **~1.4 GB stayed resident all run** |
| full table | 1,843,875 rows, 793 MB deep |
| labelled subset | 19,367 rows, 35 MB |
| handcrafted matrix | CSR **float32**, density 0.032, **43 MB** (dense float64 would be 1,340 MB) |
| mock (2,363 rows) per variant | E1 260, E4 252, E2 437, E3 500 MB; controls 262 / 298 / 470 / 506 MB |
| system | 16.9 GB, only ~3.7–4.4 GB free (other programs) |

So the matrix was already sparse float32 and was not the problem; the
**retained full table** was the waste.

**Fixes** (none changes a number; the baseline reproduces bit-for-bit after
each): release the table, *and* call `pyarrow.default_memory_pool()
.release_unused()` — dropping the DataFrame alone does not return mimalloc's
pages (measured 1,390 MB after `del`, 342 MB after release; this second part
was found *after* the real run, so that run still carried ~1.05 GB it did not
need, as the results page notes); `del` + `gc.collect()` per fold and per
variant; variants one at a time, cheapest first (E1 → E4 → E2 → E3), each
followed by its control; checkpoint every variant **and every control
permutation** to `reports/esm2_partial.json` (aggregate only, fingerprinted,
resumes after re-checking the baseline, never retries a failed control); a
start-of-step headroom check (1.5 GB) and a watchdog (exit 4 below 500 MB
free); and `--time-budget-min` (exit 5), because the run is ~35 min and a
foreground command here is capped at 10. LightGBM `n_jobs`/`max_bin` were
**not** capped: both change the fitted model. The split-out per-permutation
control is asserted bit-identical to `cv.shuffled_label_control`.

**The real run** completed in three foreground invocations (exit 5, 5, 0),
peak RSS **2,273 MB** (E3 control); free system memory at every step start
was at least 3,862 MB (the watchdog samples continuously and never fired).

| Variant | AUPRC | Δ vs 0.8000 | 98.75% paired CI | folds up | control | verdict |
|---|---|---|---|---|---|---|
| E1 ESM-2 → logistic | 0.6574 | −0.1425 | [−0.2070, −0.0827] | 0/4 | 0.5004 | worse |
| E2 ESM-2 → LightGBM | 0.6939 | −0.1061 | [−0.1702, −0.0569] | 0/4 | 0.4995 | worse |
| E3 handcrafted ⊕ ESM-2 | 0.7973 | −0.0026 | [−0.0306, +0.0226] | 1/4 | 0.5005 | indistinguishable |
| E4 rank avg (base, E1) | 0.7866 | −0.0133 | [−0.0537, +0.0236] | 0/4 | 0.4981 | indistinguishable |

**The pre-registered criterion was not met.** The embeddings alone are
clearly worse than the handcrafted features (though well above the 0.5107 1-NN
lookup and the 0.3777 floor, so they carry real signal); concatenating them, or
averaging with them, buys nothing detectable. Read at the width it was
measured: *frozen, mean-pooled 35M* embeddings, last layer, as features — see
§7 for the scoping and for what was not tested. The handcrafted baseline stays the headline,
G5 is untouched, `features.plm.enabled` stays `false` with the decision
recorded in `plm.py`, `pipeline.yaml` and the root README. The
pre-registration gained a dated, **execution-only** amendment (run order,
checkpointing, memory release); no variant, metric or threshold changed. This
agrees with Track A's Phase 6.

Full page: `reports/esm2_results.md` (+ `.json`). Commits `991ddd4` (runner,
fixes, tests) and `ab4be51` (result and decision).

## 7. The scoping pass: saying only what was tested

Documentation only, on `track-b-esm2-scope`. **No experiment was re-run and no
recorded number changed** — the 45 table rows of `reports/esm2_results.md` and
all of `esm2_results.json` are byte-identical before and after (diffed, not
assumed). The results page is generated, so the wording lives in
`scripts/run_esm2_experiment.py::render_markdown` and the page was
re-rendered from the **existing** JSON.

**What the claim now says.** "ESM-2 does not help" was too wide for the
experiment that ran. Everywhere the result appears — the results page, the
root README, `track_b/README.md`, `features/plm.py`, `pipeline.yaml` and §6
above — it now reads: *frozen, mean-pooled embeddings from
`facebook/esm2_t12_35M_UR50D` (the **smallest** ESM-2 checkpoint, last layer,
480 dims), used as features for the four pre-registered variants, do not
improve this classifier on this split.* The verdict is unchanged: tried, not
adopted.

**Stated as untested, therefore not claimed either way:** larger checkpoints
(150M, 650M) and other protein LMs; fine-tuning or domain adaptation;
per-residue or CDR-restricted pooling; attention- or contact-derived features;
intermediate layers.

**The mechanism, recorded as a hypothesis and labelled as one.** A VHH is
mostly framework: the framework regions dominate the sequence length and are
near-constant across clones in a single-library panning corpus, while the CDRs
carry the variation that decides binding. One mean over all residue tokens
therefore averages the informative positions into a much larger, nearly
identical background. Two observations are *consistent* with that (which is
weaker than support): the handcrafted features win while containing explicit
CDR extraction and 8,192 hashed 3-mers, neither diluted that way; and E1/E2 at
0.66–0.69 sit well above the 0.5107 lookup, so the embeddings carry signal but
not in a form these heads can use.

**The framework-to-CDR length ratio was NOT measured** — no committed report
holds it and measuring it needs a pass over the sequences, which this pass did
not do. The nearest committed figure is G3's, quoted rather than recomputed:
median MinHash(5-mer) Jaccard 0.492 between validation and training rows while
the exact ≥93%-identity near-duplicate rate is 0.0%, which `reports/gates.md`
already attributes to "the shared VHH framework every clone has in common
regardless of relatedness". That says the framework is large and shared; it
does not establish the pooling mechanism.

**On Phase 6, more carefully than before.** §6 called this result "consistent
with" Track A's Phase 6; the pages now say it *points the same way without
replicating it*, and say why. Phase 6 used the **150M** checkpoint with **CDR3
mean-pool ⊕ whole-sequence mean-pool** (1,280 dims) on these same 19,367
labelled rows, but under Track A's per-competitor framing and its own split
(`reports/phase6/encoder_comparison.md`, `esm2_embedding_cache.md`): 3/9
comparisons won, sign test p = 0.51. Worth recording because it means
**CDR3-restricted pooling is not untouched territory** — a reason to expect
modest returns from that route, not a reason to call it ruled out.

**Why no re-run.** The memory diagnosis from §6 — the full 1.84M-row table
resident for the whole run (~1.4 GB); `del` alone insufficient because
pyarrow's pool retained the freed blocks (1,390 MB after `del` vs 342 MB after
`release_unused()`); the feature matrix already sparse float32 at 43 MB and
never the problem — was fixed *after* the measured run, so that run carried
about 1.05 GB it did not need. **No reported number depends on it:** memory
affects what fits, not what is computed, and the baseline reproduced
bit-for-bit inside every invocation. So the run stands as recorded and was not
repeated; the results page says so in its own words.

**Next steps, with nothing promised.** Per-residue features, CDR3-restricted
pooling or a fine-tuned head would each be a *different* experiment, needing
its own pre-registration, and could not be reported against this page's
decision rule. None is planned or scheduled.

Also in this pass: `scripts/run_esm2_experiment.py --plan-only` is now listed
among the root README's commands, and the `pytest -q` comment went 440 →
**481**. Not 480: `tests/test_documented_commands.py` parametrises one case
per documented command, so documenting that script *adds its own test* —
checked with `--collect-only` rather than assumed
(`test_documented_command_target_exists[README.md (Track B):script:scripts/run_esm2_experiment.py]`). The gates did **not** re-run,
so the generated gate table and its summary line are byte-identical
(SHA-256 of the block verified unchanged).

---

---

## State at stop

- `track-b-esm2` merged to `main` as PR #17 (merge commit `6994849`); branch
  kept. `track-b-esm2-scope` carries the §7 documentation pass on top of it.
- `pytest -q`: **481 passed** at the scope branch tip — 480 at the result pass
  (40 new: `test_plm.py`, `test_esm2_experiment.py`, additions to
  `test_metrics.py`), plus the one parametrised case that documenting
  `scripts/run_esm2_experiment.py` in the README adds by itself (§7). Mock
  corpus regenerates cleanly (`make` is
  not installed on this machine; the `mock` target's command was run directly).
- Hygiene on the staged diff: nothing outside `track_b/` and `README.md`; no
  data-shaped file, nothing over 5 MB, no token- or sequence-shaped string;
  the longest list in `esm2_results.json` has 5 entries (no row-level vector);
  pre-commit guard clean. Embeddings live only in `track_b/cache/plm/`.
- Gates were **not** re-run (no variant won), so the README gate table is
  unchanged — in both the result pass and the scoping pass.
- The scoping pass changed no number: `esm2_results.json` untouched and the
  results tables byte-identical, verified by diff.

---

*Data: `sepiq-2026/SEPIQ-2026-training-data-Track-B` (gated; SEPIQ/COGNANO).
Aggregate statistics only — no sequence, per-clone value or embedding appears
in this log, and embeddings live only in the gitignored cache. This work is
Tier-2 supervision, not a Track B submission: the official Track B deliverable
is atomic complex structures assessed by CAPRI (`track_b/SPEC.md` §1).*
