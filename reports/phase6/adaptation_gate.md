# Phase 6 Task 4: AntiBERTy framing and the domain-adaptation go/no-go gate

## AntiBERTy: did not run in this environment

No AntiBERTy number exists to frame. `antiberty==0.1.3` imports cleanly, but
instantiating `AntiBERTyRunner()` raises `AttributeError: 'AntiBERTy' object
has no attribute 'all_tied_weights_keys'` inside `transformers` 5.15.0's
`_finalize_model_loading` - a version incompatibility between the antiberty
package (built against an older `transformers` internal model-loading API)
and the transformers release available for Python 3.14 in this environment
(see `reports/phase6/esm2_embedding_cache.md`). This was not patched around:
monkeypatching a third-party package's use of a removed internal
`transformers` API to force a result would risk producing a number that
looks real but isn't validated against the actual released weights loading
correctly.

Consequently, the roadmap caveat this project has carried since Phase 5
(AntiBERTy/AbLang are trained on conventional paired VH/VL antibody
sequences, not camelid single-domain VHH - domain transfer to VHH was never
assumed to work, only tested) remains exactly that: untested here. **Any
future AntiBERTy result, whenever it is obtained, is one data point in an
open comparison against ESM-2/ProtT5 - never evidence AntiBERTy is validated
for VHHs**, per `src.embedding_benchmark.ANTIBERTY_VHH_TRANSFER_CAVEAT`.

## The adaptation gate

Domain adaptation (roadmap Phase 5, `configs/adaptation.yaml`) would measure
one further delta on top of what this session already measured: adapted
ESM-2 vs. **frozen** ESM-2. That delta is necessarily a refinement of an
already-frozen encoder, not a change of encoder family - the same or a
smaller effect size than what Phase 6 Task 2/3 just measured for frozen
ESM-2 vs. handcrafted+CDR. If frozen ESM-2 itself does not clearly clear
handcrafted+CDR through this project's own noise band, adapted-vs-frozen
ESM-2 is even less likely to produce a measurable delta at this sample size.

**Does frozen ESM-2 beat handcrafted+CDR by a margin this project's noise
band can resolve? Mostly no, with one narrow, real exception.**

1. **Mean level (Task 2, `sign_test_results.csv`):** Neither `esm2` nor
   `combined_esm2` shows a statistically consistent win across the 3 model x
   3 competitor grid (3/9 wins, win rate 33%, sign-test p=0.508 - no better
   than chance, contrast Phase 4's CDR-vs-whole-sequence p=4.8e-7). Of the 3
   individual deltas that exceed their own fold-noise band, **all 3 are
   losses** for embeddings (Pertuzumab/random_forest -0.052, Pertuzumab/
   lightgbm -0.058, Trastuzumab/random_forest -0.047) - the only individual
   comparisons resolvable above noise say embeddings are *worse*, not
   better. `frozen_test` mean delta is negative for both arms (-0.031
   combined, -0.030 esm2-alone).
2. **Model-family split (Task 2, `sign_test_by_model.csv`):** logistic_l2
   wins 3/3 competitors in both embedding arms (mean delta +0.050 to
   +0.056); random_forest and lightgbm lose 3/3 each (mean delta -0.026 to
   -0.045). This is a real, repeatable pattern (identical direction across
   both arms), not noise - but it means any embedding benefit is
   conditional on model choice, not a property of the encoder alone, and
   Phase 4's own recommended model for all three competitors is
   random_forest (`reports/phase4/README.md`), the family that loses here.
3. **Distance-decay tail (Task 3, `distance_decay.md`):** the one place a
   real embeddings-clear-the-noise signal shows up. For Pertuzumab and
   Trastuzumab with logistic_l2, the embedding-vs-handcrafted delta grows
   sharply in the far (low-training-identity) bucket - Pertuzumab
   near-bucket delta 0.000, far-bucket delta **+0.245**; Trastuzumab
   near-bucket delta ~0.003-0.005, far-bucket delta **+0.061 to +0.076**.
   These far-bucket swings are large relative to those configs' own
   cv_pool fold std (Pertuzumab logistic_l2: 0.056-0.077), plausibly a real
   effect, not noise. But it is narrow: confined to 4/12 (competitor,
   model) combinations, present only with logistic_l2, absent for
   random_forest in every competitor (0/6), and **absent for RabMAb with
   either model (0/4)** - RabMAb's far-bucket delta is more negative than
   its near-bucket delta in every combination, the opposite direction from
   Trastuzumab/Pertuzumab.

## Recommendation: DEFER domain adaptation this round

This is not a case of "no measurable effect anywhere" - the far-bucket
logistic_l2 signal for Trastuzumab/Pertuzumab is real. But the gate
question is about **adapted vs. frozen** ESM-2, a smaller expected effect
than what was just measured, and what was just measured is: no mean-level
win, the only noise-clearing mean-level deltas are losses, the benefit is
conditional on a model family (linear) that Phase 4 did not select as the
per-competitor winner, and the one clean positive slice (far-bucket,
logistic_l2, Trastuzumab/Pertuzumab) excludes RabMAb entirely - the
competitor whose weak signal (0.510-0.514 PR-AUC baseline,
`reports/phase4/rabmab_verdict.md`) most needs help. Spending the
domain-adaptation compute budget to chase adapted-vs-frozen deltas on top
of an encoder that mostly does not clear the noise floor against the
existing handcrafted+CDR baseline is not the best use of the remaining
week; the structural pipeline is a better bet for that time.

**What would change this recommendation:** if a future session revisits
frozen ESM-2 with a linear/regularized classifier specifically (not
random_forest) and confirms the far-bucket Trastuzumab/Pertuzumab
advantage replicates under proper resampling (this analysis used a single
near/far split per Phase 4's own sample-size constraint, not repeated
folds within each bucket), that would be a narrower, cheaper thing to
pursue first - recalibrating which model pairs with which feature arm -
before committing to the more expensive adapted-vs-frozen domain
adaptation step.

This is a genuine gate, not a default: the recommendation is DEFER because
the evidence, taken as a whole, does not clear this project's own noise
bar for the adaptation step's *expected* effect size, not because
proceeding was assumed unfavorable going in.
