# Task 1 -- reasoned fusion weights, checked (not fit) against ground truth

## The formula

```
score(r, v) = W_BIN   * bin_to_footprint(r, v)
            + W_DOCK  * docking_A9_restrained(r, v)
            + W_PRIOR * composite_prior(r)
            , hard-masked by exposure afterward
```

## The weights, and why (reasoned, NOT fit to the 3 real HER2 cases)

| weight | value | evidence used | evidence NOT used |
|---|---:|---|---|
| `W_PRIOR` (composite prior) | **0.50** (substantial) | **Pattern** evidence from 2 independent ground-truth encounters (Phase 7 external audit, Phase 8B routing counterfactual): the VHH-agnostic prior generalizes better than either VHH-specific route on real HER2 epitopes. | Not fit to the 3 cases' actual PR-AUC numbers -- the pattern (2/2 encounters agree) is the evidence, not the magnitude. |
| `W_DOCK` (docking, A9 arm) | **0.30** (moderate) | Phase 7 CLAIM A: restraint-guided docking beats unrestrained on **n=232 real external nanobody-antigen complexes** (sign-test p=0.007, mean PR-AUC 0.1403 vs 0.1247, a real but modest ~12.5% relative uplift). A legitimate n that calibrates the *relative scale* of this weight (moderate, not dominant, not negligible). | This is explicitly non-HER2 docking-machinery data -- it informs "docking has real modest value as a mechanism," never HER2 route balance, which that dataset cannot answer. |
| `W_BIN` (bin-to-footprint) | **0.20** (modest, smallest) | Phase 7 Task 1: the underlying competition-assay classifier signal is real and learnable (4/4 leave-target-out direction-correct on genuinely held-out blind targets) -- not zeroed out. | Its SPATIAL projection has now LOST to the plain prior on both real-ground-truth encounters (Phase 7 CLAIM B, Phase 8B) -- kept modest, explicitly NOT dominant, because the classifier's competitor-identification is sound even though its footprint mapping under-covers (Domain I/III has zero representation). |

Ordering (`W_PRIOR` > `W_DOCK` > `W_BIN`) matches the phase brief's own
language ("substantial" > "moderate" > "modest") and is set once, before
looking at how it performs on the 3 real cases below.

## The check (not a fit)

| target | reasoned fusion | composite_prior alone | fusion beats prior-alone? |
|---|---:|---:|---|
| 27A05 | 0.0420 | 0.0433 | **No** |
| 47D05 | 0.0691 | 0.1234 | **No** |
| 29E09 | 0.0377 | 0.0392 | **No** |
| **MEAN** | **0.0496** | **0.0686** | **No, on every case and on the mean** |

**The reasoned fusion does NOT beat the prior-alone baseline -- on any of
the 3 real cases individually, or on the mean.** Per this task's own
governing instruction: when the check fails, prefer the simpler
prior-dominant config, not the fusion. **This is what happens: mixing in
`bin_to_footprint` and `docking_A9` at these reasoned weights actively
HURTS every real case**, including 47D05, the one case where
`composite_prior` alone shows real signal (0.1234) -- fusing in the two
weaker routes drags it down to 0.0691, a >40% relative loss, because
`W_BIN` and `W_DOCK` together (0.50 of the weight) dilute the one route
that actually works there.

## Decision

**The deployed route is `composite_prior` alone, not the reasoned
fusion.** The fusion formula and weights above are retained and reported
in Task 5's ablation ladder (as A10, "full routed fusion") -- honestly
labeled as losing to A2 (prior alone), not silently dropped. This is
Occam's razor plus ground truth: the simpler config is both easier to
justify and empirically better on every piece of real HER2 evidence this
project has. Nothing here was tuned to reach this conclusion -- the
weights were set once, from reasoning, before the check; the check failed
cleanly and consistently (3/3 cases), and the response is to say so, not
to re-weight until it passes (which would be exactly the n=3 overfitting
this phase was told to avoid).
