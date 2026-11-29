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
make gates        # run G0-G9 in order on MOCK, halting at the first FAIL
make cv           # cluster-grouped cross-validation on MOCK
make test         # pytest
```

Without `make`, every target is one command — see the `Makefile`, or:

```bash
../.venv/Scripts/python.exe scripts/make_mock_data.py          # Windows
../.venv/bin/python scripts/make_mock_data.py                  # POSIX
```

### When Hugging Face approves access

```bash
export HF_TOKEN=hf_...          # a READ token; never written to any file
make data                        # or: python scripts/download_data.py
python scripts/run_gates.py --data-source hf
python scripts/train_cv.py --data-source hf
```

The same commands work unchanged; the only expected edits are
`configs/schema.yaml` fixes if the real headers differ from the public card
(G1 reports exactly which, and `verified_against_real_data` stays `false`
until they match).

---

## MOCK vs. real

| | MOCK (`--data-source mock`) | Real (`--data-source hf`) |
|---|---|---|
| Needs HF approval | no | yes |
| Schema, label rules, cluster structure | identical by construction | ground truth |
| Sequence signal | **planted**, tunable via `mock.signal_strength` | unknown |
| What a metric means | the pipeline wired up correctly | a real result |
| Labelled in reports as | `MOCK` everywhere | unlabelled |

A `MOCK` number is a smoke test. It is never evidence about the real task, and
every report writes the `MOCK` tag next to it so the two cannot be confused
later.

---

## Gates

Each gate is a module in `src/sepiq_b/gates/`, has its thresholds in
`configs/pipeline.yaml`, has a pytest, and writes a machine-readable entry to
`reports/gates.json` plus a human row in `reports/gates.md`.
`scripts/run_gates.py` runs them in order and **halts on the first FAIL**
(`--continue-on-fail` is for diagnostics only). `train_cv.py` and `predict.py`
refuse to run unless the gates they depend on have a fresh PASS recorded
against the current data hash.

| Gate | What it asserts |
|---|---|
| **G0** | Spec & access: HF reachability, and the task/metric/format/deadline facts in `SPEC.md` |
| **G1** | Schema & integrity: required columns, canonical amino acids, length sanity, ID uniqueness, cluster-size consistency |
| **G2** | Label consistency & leakage: `Label` re-derived from the IE-scores, forbidden-feature enforcement, read-count leakage probe |
| **G3** | Split integrity: cluster-grouped folds, zero cluster/sequence overlap, per-fold class ratio, max-identity proxy |
| **G4** | Sanity & null models: majority, shuffled-label control, length-only and composition-only floors, feature determinism, runtime budget |
| **G5** | Performance: cluster-grouped CV beats the strongest G4 baseline by a configured margin, with bounded fold variance |
| **G6** | Calibration & robustness: OOF-only calibration, ECE before/after, subgroup stratification, cross-seed rank stability |
| **G7** | Submission format: validates a produced file against `SPEC.md`; **FAILS rather than guessing** when the format is UNKNOWN |
| **G8** | Repo hygiene & licence: no data/tokens/large files, required `.gitignore` entries, this notice present, Track A untouched |
| **G9** | Reproducibility: fixed seeds, pinned versions, raw-data SHA-256, bit-identical OOF on rerun |

Current status is in [`reports/gates.md`](reports/gates.md) after a run.

---

## Layout

```
track_b/
  README.md  SPEC.md  CLAUDE.md      this file, the task spec, the hard rules
  Makefile   pyproject.toml
  configs/   schema.yaml             columns, labels, FORBIDDEN features
             pipeline.yaml           seeds, CV, model params, gate thresholds
  src/sepiq_b/
    io.py  schema.py  labels.py  splits.py  hygiene.py
    features/   aa_composition.py kmer.py cdr.py plm.py matrix.py
    models/     baselines.py cnn.py ensemble.py
    eval/       metrics.py calibration.py
    gates/      g0_spec.py ... g9_reproducibility.py
    submit/     writer.py validator.py
  scripts/   make_mock_data.py download_data.py run_gates.py train_cv.py predict.py
  tests/     one per gate + unit tests for features/labels/splits
  reports/   gates.md cv_metrics.md figures/     (aggregate only, no sequences)
  data/ artifacts/ cache/                        (GITIGNORED -- real data lives here)
```

---

## Rules that bind every session here

Summarised from [`CLAUDE.md`](CLAUDE.md), which is the authoritative copy:

1. Never commit real data, derived row-level data, or sequence-bearing output.
2. No hidden-label inference — do not probe or reconstruct the organisers'
   evaluation.
3. The HF token is read only from `$HF_TOKEN`; never printed or written.
4. Do not invent the spec. `UNKNOWN` in `SPEC.md` means a loud stub, not a
   guess.
5. No fabricated results. MOCK numbers are labelled `MOCK`.
6. Do not touch Track A. Only `track_b/`, the root README pointer, and
   `.gitignore` may differ from `main`.
7. The IE-scores, `Total`, the sublibrary counts and `#ONU ID` are **target
   leakage** and are forbidden as features.
8. All splits are grouped by 93%-identity cluster.
