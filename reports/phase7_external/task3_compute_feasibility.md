# Task 3 — external-set compute feasibility

## Antigen size distribution (907 CLEAN candidates with a resolved sequence)

| stat | residues |
|---|---:|
| min | 9 |
| p25 | 235 |
| median | 361 |
| p75 | 477 |
| p90 | 695 |
| p95 | 997 |
| p99 | 1623 |
| max | 5037 |

Full table: `reports/phase7_external/clean_antigen_size_distribution.csv`.
HER2's extracellular domain, the construct the existing docking sampler
(`src/structure/dock.py`) and priors (`src/priors.py`) already run on, is
630 residues (581 with CA resolved in 1N8Z) — **the median CLEAN external
antigen (361 residues) is smaller than HER2**, and 75% of the set is under
477 residues. 102/907 (11.2%) exceed 630 residues; the extreme tail is 8
entries >2000 residues, dominated by Ryanodine receptor 1/2 (RyR1: 5037
residues, one of the largest single-chain cryo-EM structures ever solved)
and RNA-directed RNA polymerase L (3990 residues).

## Is anything actually infeasible on 8GB?

**No — for the sampler this project actually uses.** `dock_one_arm()` is a
CA-level rigid-body sampler (`cKDTree` nearest-neighbor queries over CA
coordinates only, no side chains, no energy function), so its cost scales
with the *number of CA points*, not atom count or any physics term. Timed
directly against real cached Phase 7 artifacts (`ONU13`'s NBB2 ensemble vs
the 581-CA HER2 receptor, `N_POSES=400`, `TOP_K=30`): **0.45 s per arm,
~0.9 s for both A8+A9 arms** — see the measurement script referenced
below. Even RyR1 at ~8.6x HER2's CA count would not push this into
minutes; `cKDTree` construction/query is `O(n log n)`, not linear-blowing.
Memory is a few hundred KB of float64 coordinates regardless of antigen
size. So no antigen in the CLEAN set needs to be excluded on 8GB-memory or
wall-clock grounds *for this sampler*.

The caveat that does matter: this conclusion is specific to the
lightweight CA-level sampler this project uses precisely because HADDOCK/
ClusPro/LightDock all failed to install here (documented in
[[sepiq_phase7_thesis_verdict]] and `src/structure/dock.py`'s own
docstring). A genuine full-atom energy-minimization docking tool, if it
ever became available, plausibly *would* choke on RyR1-scale antigens on
an 8GB machine — but that tool isn't in play, so it isn't this audit's
constraint.

## Wall-clock estimate for NBB2-fold + dock across the CLEAN set

- **NBB2 fold:** ~4-6 s/clone on GPU (measured in the prior Phase 7
  session, `reports/phase7/README.md`). This cost depends only on VHH
  length (always ~110-150 residues), not on antigen size.
- **Docking (both arms):** ~0.9 s/structure at HER2 scale, measured
  directly this session; larger antigens add at most a few seconds even
  in the RyR1 tail case (order-of-magnitude estimate, not separately
  re-measured, since the `O(n log n)` scaling makes it a rounding error
  either way).
- **Per-structure total: ~5-7 s.**

| scope | n | estimated wall-clock |
|---|---:|---:|
| raw CLEAN co-complexes (Task 1) | 925 | ~925 x 6s = ~93 min (~1.5 h) |
| distinct target-relevant antigen clusters (Task 1, the right unit for a scored eval) | 231 | ~231 x 6s = ~23 min |

Both are comfortably a single working session on this machine, GPU
included for the NBB2 step. Compute is not the constraint on whether
Phase 7 can become a statistical evaluation — see the Task 4 verdict for
what is.

(Measurement script: ad hoc, not committed — timed `dock_one_arm()`
directly against `load_receptor_ca()` + `load_ligand_ensemble("ONU13")`
from `src/structure/dock.py`, read-only against those frozen artifacts,
no output files written.)
