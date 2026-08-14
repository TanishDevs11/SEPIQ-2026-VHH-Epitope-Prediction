# Task 1 -- external epitope-recovery harness run

Ran `src/external_validation/harness.py` on all 235 scorable cluster
representatives (`scorable_cluster_representatives.csv`, Task 0's output).
For each: NanoBodyBuilder2-folded the real VHH sequence (extracted
directly from the resolved co-complex chain), docked the folded ensemble
against the real antigen structure using `src/structure/dock.py`'s
CA-level pose-sampling primitives (imported directly, not reimplemented),
both arms (A8 unrestrained / A9 SASA-restrained -- see `harness.py`'s
module docstring for why relative-SASA substitutes for HER2's
competition-assay footprint here), scored against the true epitope (real
4.5 A heavy-atom contacts).

## Result

**232/235 (98.7%) scored OK.** 3 failures, all the same root cause: WSL
ANARCI could not number the extracted VHH sequence (disordered-loop gaps
in the resolved structure break the domain HMM match) -- a real data-
quality edge case among genuinely resolved-but-imperfect structures, not a
harness bug; recorded with the exact ANARCI error, not silently dropped.
Wall-clock: 1667 s (~28 min) for all 235, in line with the original
audit's ~23 min estimate for this scale.

| metric | mean A8 (unrestrained) | mean A9 (restrained) |
|---|---:|---:|
| PR-AUC | 0.1247 | 0.1403 |
| A9 beats A8 (PR-AUC) | -- | 137/232 (59%) |
| DockQ-style fnat (best single pose) | 0.0037 | 0.0000 |

**A genuine, non-obvious pattern, reported as observed, not smoothed
over:** A9 shows a real PR-AUC edge (a *distributional* measure: how well
the aggregated top-k contact-frequency profile ranks true-epitope residues
above others), but fnat (whether the single *best-scoring* pose's exact
residue-pair contacts overlap the true interface) is ~0 for both arms and
literally 0.0000 for every A9 case. These are different things: PR-AUC
credits A9 for concentrating predicted probability mass in roughly the
right neighborhood across many poses, while fnat requires one specific
pose to land almost exactly on the true interface patch -- a much
stricter bar that neither arm clears at this sampler's resolution
(coarse CA-level rigid-body search, `N_POSES=400` over antigen surfaces up
to ~2500 residues). Full numbers: `external_epitope_recovery.csv` (232
scored rows + 3 documented failures).

This raw per-complex table is the input to Task 2's stratified CLAIM A
verdict, not the verdict itself -- see `task2_claim_a_verdict.md`.
