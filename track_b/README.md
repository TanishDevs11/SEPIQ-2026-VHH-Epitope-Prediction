# SEPIQ 2026 — Track B pipeline

A gated-data pipeline for the SEPIQ 2026 Challenge Track B training corpus
(`AVIDa-hHER2`, ~1.84M unique VHH sequences panned against HER2).

**Scope warning, read this first.** The folder name says "Track B" because that
is the name of the *dataset*. The SEPIQ Track B **deliverable** is something
else: predicted antigen–VHH **atomic complex structures**, assessed by CAPRI
with DockQ. See [`SPEC.md`](SPEC.md) §1 for the sourced evidence and §6 for the
deadline status. What this folder builds is a **sequence → binder classifier**
on the released training corpus — Tier-2 supervision in the root README's
three-tier table — which is the only task the released columns actually
support. It is not, and is never presented as, a Track B submission.

---

## Data use and acknowledgement

This pipeline consumes
[`sepiq-2026/SEPIQ-2026-training-data-Track-B`](https://huggingface.co/datasets/sepiq-2026/SEPIQ-2026-training-data-Track-B),
a **gated** dataset provided by **SEPIQ / COGNANO**. Per the dataset card's
data-use terms, the data is used only for SEPIQ Challenge participation and
related approved non-commercial research, and we **do not redistribute,
rehost, sell, publish, or share** the dataset or substantial subsets of it.

Accordingly **no real data, derived row-level data, embedding of a real
sequence, or sequence-bearing model output is committed to this repository.**
`data/`, `artifacts/` and `cache/` are gitignored; only aggregate statistics
appear in `reports/`. This is enforced in code by `sepiq_b/hygiene.py` via a
git pre-commit hook, the G8 gate, and `tests/test_hygiene.py`.

We acknowledge SEPIQ/COGNANO as the source of the AVIDa-hHER2 dataset.

---

## Quickstart

Everything runs from this directory against the repository's shared `.venv`.

```bash
cd track_b
make hooks        # install the licence-protection pre-commit hook (do this first)
make mock         # generate the synthetic MOCK corpus -- no real data needed
make gates        # run G0-G9 in order on MOCK; FAIL halts, BLOCKED does not
make test         # pytest
```

Without `make`, every target is one command — see the `Makefile`, or:

```bash
../.venv/Scripts/python.exe scripts/make_mock_data.py          # Windows
../.venv/bin/python scripts/make_mock_data.py                  # POSIX
```

### When Hugging Face approves access

Authenticate once with the Hugging Face CLI. It prompts for a **read** token
and stores it in the local Hugging Face cache, where both `huggingface_hub`
and this pipeline find it:

```bash
hf auth login                    # recommended: interactive, nothing typed on a command line
make data                        # or: python scripts/download_data.py
python scripts/run_gates.py --data-source hf
python scripts/update_readme_gates.py     # refresh the root README gate table
```

**CI alternative only:** set `HF_TOKEN` as a secret environment variable in the
CI system. Avoid `export HF_TOKEN=hf_...` in an interactive shell: an exported
token lands in shell history (`~/.bash_history`, and on Windows PowerShell's
`ConsoleHost_history.txt`). Both methods keep working; the pipeline checks
`HF_TOKEN` first, then the `hf auth login` cache, and never prints, logs or
writes the token.

Cross-validation runs inside the gate sequence (G5 and G6); there is no
separate CV command yet (see [Planned, not implemented](#planned-not-implemented)).

The same commands work for MOCK and real data. The schema was checked
against the real headers on 2026-12-09 (`configs/schema.yaml`:
`verified_against_real_data: true`); if a future release renames a column,
G1 reports exactly which.

---

## MOCK vs. real

| | MOCK (`--data-source mock`) | Real (`--data-source hf`) |
|---|---|---|
| Needs HF approval | no | yes |
| Schema, label rules, cluster structure | identical by construction | ground truth |
| Sequence signal | **planted**, tunable via `mock.signal_strength` | unknown |
| What a metric means | the pipeline wired up correctly | a real result |
| Labelled in reports as | `MOCK` everywhere | `REAL` |

A `MOCK` number is a smoke test. It is never evidence about the real task, and
every report writes the `MOCK` tag next to it so the two cannot be confused
later.

---

## Gates

Each gate is a module in `src/sepiq_b/gates/`, has its thresholds in
`configs/pipeline.yaml`, has a pytest, and writes a machine-readable entry to
`reports/gates.json` plus a human row in `reports/gates.md`.
`scripts/run_gates.py` runs them in order and **halts on the first FAIL**
(`--continue-on-fail` is for diagnostics only). `gates/base.py` provides
`require_fresh_gates()` so a later stage can refuse to run without a fresh
PASS recorded against the current data hash; nothing calls it yet, because
the stages that would are [not implemented](#planned-not-implemented).

Gate states:

| State | Meaning | Counts as pass? | Halts the run? |
|---|---|---|---|
| `PASS` | every measurement within its threshold | yes | no |
| `WARN` | ran, and found something worth knowing | yes | no |
| `BLOCKED` | implemented and correct, but cannot pass for a reason outside this repository (an `UNKNOWN` in `SPEC.md`, unapproved data access) | **no** | **no** |
| `FAIL` | a defect | no | **yes** |

`BLOCKED` exists so that G7, which cannot pass while the submission format
is partly `UNKNOWN`, does not stop G8 and G9 producing their evidence.

**Exit codes of `scripts/run_gates.py` (and `make gates`):**

| Code | Meaning |
|---|---|
| `0` | no `FAIL`, and every `BLOCKED` gate is on the **acknowledged** list |
| `1` | a gate FAILED (the run halted there) |
| `2` | a gate is `BLOCKED` and **not** acknowledged — a new block nobody has signed off, e.g. G0 when Hugging Face access is refused |
| `3` | the run could not start |

The acknowledged list is `ACKNOWLEDGED_BLOCKED` in `scripts/run_gates.py`.
Each entry carries its reason; today it holds only `g7_submission`. An
acknowledged block is still `BLOCKED` in `gates.json`, `gates.md`, the
console summary and the README table, and still never counts as a pass. The
exit code only stops a known, permanent block from turning every CI run red,
while a new block still does. `--strict-blocked` makes any `BLOCKED` exit 2.
Adding a gate to the list is a decision with a reason, not a way to get a
clean exit code.

| Gate | What it asserts |
|---|---|
| **G0** | Spec & access: HF reachability, and the task/metric/format/deadline facts in `SPEC.md` |
| **G1** | Schema & integrity: required columns, canonical amino acids, length sanity, ID uniqueness, cluster-size consistency |
| **G2** | Label consistency & leakage: `Label` re-derived from the IE-scores, forbidden-feature enforcement, read-count leakage probe |
| **G3** | Split integrity: cluster-grouped folds, zero cluster/sequence overlap, per-fold class ratio, max-identity proxy |
| **G4** | Sanity & null models: majority, shuffled-label control, length-only and composition-only floors, feature determinism, runtime budget |
| **G5** | Performance: cluster-grouped CV beats the strongest G4 baseline by a configured margin, with bounded fold variance |
| **G6** | Calibration & robustness: OOF-only calibration, ECE before/after, subgroup stratification, cross-seed rank stability |
| **G7** | Submission format: validates produced files against the contract in `SPEC.md` §10 (filename, record structure, model/row count, target-ID set, value types and ranges, no NaN/inf, no duplicates). **BLOCKED** while a contract field is `UNKNOWN`, and while the deliverable (3D complex coordinates, DockQ) is not what this per-sequence pipeline produces; `submit/writer.py` refuses to emit |
| **G8** | Repo hygiene & licence: no tracked data-shaped/oversized files, no token shapes (`hf_`, `hf_oauth_`, `oauth-`), no data paths anywhere in git history, `.gitignore` entries present *and* effective, no sequence-shaped text in `reports/` (fixtures allowlisted), this notice present, Track A unchanged since the recorded pre-Track-B baseline |
| **G9** | Reproducibility & provenance: seeds fixed (Python, NumPy, LightGBM, torch when used), versions in `reports/environment.txt` vs the root pins, raw-data SHA-256 vs every recorded digest, bit-identical OOF on a seeded rerun; licence sub-checks: download provenance recorded, acknowledgement present, no held-out-target URLs in code |

Current status is in [`reports/gates.md`](reports/gates.md) after a run.

---

## Models: what has been tried

| Representation | Status | Evidence |
|---|---|---|
| 8,651 handcrafted sequence features (`aac`, `dpc`, `physchem`, hashed 3-mers, `cdr`) into LightGBM | **the headline model** — AUPRC 0.8000 on the linkage split | [`reports/cv_metrics.md`](reports/cv_metrics.md), G5 |
| **Frozen, mean-pooled** `esm2_t12_35M_UR50D` embeddings (smallest checkpoint, last layer, 480 dims), as features for 4 pre-registered variants | **tried, not adopted** — no variant met the pre-registered criterion | [`reports/esm2_preregistration.md`](reports/esm2_preregistration.md) → [`reports/esm2_results.md`](reports/esm2_results.md) |

The ESM-2 claim is deliberately narrow: **that representation** does not
improve this classifier on this split (alone it is *worse*, AUPRC 0.657/0.694
vs 0.800; concatenated or rank-averaged it is *indistinguishable*, Δ −0.003
and −0.013 with paired 98.75% intervals spanning zero; all four
shuffled-label controls at chance). **Not tested, so not claimed:** larger
checkpoints, fine-tuning, per-residue or CDR-restricted pooling, and
attention- or contact-derived features. The results page records an
explicitly *untested* hypothesis for the mechanism — a VHH's near-constant
framework dominates its length, so one mean over all residues dilutes the CDR
variation that carries the signal — and states that the framework-to-CDR
length ratio was **not measured**. Any of the untested alternatives would be a
new experiment needing its own pre-registration, not a retry; none is planned.

`features.plm.enabled` stays `false` in `configs/pipeline.yaml`, and
`features/plm.py` records the decision at its definition.

---

## Layout

```
track_b/
  README.md  SPEC.md  CLAUDE.md      this file, the task spec, the hard rules
  Makefile   pyproject.toml
  configs/   schema.yaml             columns, labels, FORBIDDEN features
             pipeline.yaml           seeds, CV, model params, gate thresholds
  src/sepiq_b/
    io.py  schema.py  labels.py  splits.py  linkage.py  cv.py
    hygiene.py  reproducibility.py
    features/   aa_composition.py kmer.py cdr.py plm.py matrix.py
    models/     baselines.py
    eval/       metrics.py calibration.py
    gates/      g0_spec.py ... g9_reproducibility.py
    submit/     validator.py (SPEC.md §10 contract)  writer.py (refuses)
  scripts/   make_mock_data.py download_data.py run_gates.py run_baseline.py
             build_linkage_groups.py compare_splits.py update_readme_gates.py
             write_environment.py install_hooks.py pre_commit_guard.py
             make_figures.py         README figures, from committed reports
  tests/     one per gate + unit tests for features/labels/splits
  reports/   gates.md cv_metrics.md environment.txt figures/   (aggregate only, no sequences)
  docs/figures/                                  generated SVGs, never hand-edited
  data/ artifacts/ cache/                        (GITIGNORED -- real data lives here)
```

---

## Rules that bind every session here

Summarised from [`CLAUDE.md`](CLAUDE.md), which is the authoritative copy:

1. Never commit real data, derived row-level data, or sequence-bearing output.
2. No hidden-label inference — do not probe or reconstruct the organisers'
   evaluation.
3. The HF token is read only from `$HF_TOKEN` or the `hf auth login` cache;
   never printed or written.
4. Do not invent the spec. `UNKNOWN` in `SPEC.md` means a loud stub, not a
   guess.
5. No fabricated results. MOCK numbers are labelled `MOCK`.
6. Do not touch Track A. Only `track_b/`, the root README's Track B section
   and `.gitignore` may differ from the recorded pre-Track-B baseline commit
   (`gates.g8_hygiene.track_a_baseline_sha`); G8 checks it.
7. The IE-scores, `Total`, the sublibrary counts and `#ONU ID` are **target
   leakage** and are forbidden as features.
8. All splits are grouped by single-linkage components at >=93% identity
   (`cv.grouping: linkage`), not by the released `Cluster` column, which
   leaks near-duplicates across folds.

---

## Planned, not implemented

None of these exists. They are listed so the gap is visible, and no `make`
target or documented command points at them.
`tests/test_documented_commands.py` fails if a documented command names a
file that does not exist.

| Planned | What it would do | Today |
|---|---|---|
| `scripts/train_cv.py` | standalone cluster-grouped CV run, writing `reports/cv_metrics.md` | G5/G6 run the CV inside `run_gates.py`; `run_baseline.py` writes `cv_metrics.md` |
| `scripts/predict.py` | score new sequences, refusing to run without fresh gates (`require_fresh_gates()`) | no prediction entry point |
| `src/sepiq_b/models/cnn.py` | Stage-2 sequence CNN | config block `models.cnn` exists, `enabled: false` |
| `src/sepiq_b/models/ensemble.py` | Stage-2 ensemble | nothing |
