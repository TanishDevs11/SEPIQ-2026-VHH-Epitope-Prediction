# Phase 15E — invariant baseline (recorded at Task 0)

Pre-experiment main commit: `e0f49fb41d862fcce1dec45e5ef6b0c93b5c5541`
("Submission build: consolidate Track A variants + docs").
Branch: `phase15e-qiskit-feasibility`, created off that commit.

This is a research experiment. Nothing deployed may change. The protected set:

| protected path | role |
|---|---|
| `submissions/latest.csv` | deployed submission |
| `submissions/track_a/**` | deployed Track A variants (v1-v5, 15 files) |
| `src/her2_numbering.py` | single source of truth for HER2 numbering (G2b) |
| `src/priors.py` | Composite Prior v1 builder |
| `data/reference/her2_residue_prior.parquet` | Composite Prior v1 (deployed) |
| `data/reference/her2_residue_prior_v2.parquet` | Composite Prior v2 (Phase 12) |
| `data/processed/splits.parquet` | frozen splits |
| `data/processed/labels.parquet` | frozen labels |
| `models/**` | model checkpoints |

## Baseline check at Task 0

```
$ git diff e0f49fb --stat -- <protected paths>
(empty)
$ pytest -q
43 passed in 15.15s
```

Both re-verified at the end of the experiment (see `reports/qiskit_feasibility.md`,
final section).

## Read-only usage

`src/her2_numbering.py` (`get_residue_ids`), `src/priors.py`
(`load_structure`, `compute_relative_sasa`, `PDB_AUTHOR_TO_P04626_OFFSET`),
`src/phase10_domain_coverage.py` (domain boundaries),
`src/phase12_improved_prior.py` (external corpus loader) and the two prior
parquets are IMPORTED/READ by this experiment, never modified.
