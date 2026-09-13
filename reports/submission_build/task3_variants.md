# Task 3: the 5 official-format submission variants

`scripts/build_track_a_submission.py` writes all 5 variants x 3 targets
(15 files) to `submissions/track_a/<variant>/prediction_ONUxx.csv`. Chain B
(paratope) is identical across all 5 variants — the CDR-extraction route
(Task 2) has no HER2-side hedge dependency. Only chain A (HER2 epitope,
Task 1) varies by variant.

## Per-variant construction and what it protects

| # | variant dir | chain-A construction | HEDGE target(s) | protects |
|---|---|---|---|---|
| **V1** | `v1_deployed` | `composite_prior_static`, Phase 9's deployed binary top-19-overlap routing (`reports/phase9/task2_routing.csv`) | ONU13 | The safe default — empirically the strongest single route on every real HER2 case tested (Phase 9 Task 0), unchanged routing logic |
| **V2** | `v2_evidence_corrected` | Same base route, hedge trigger = direct competition-assay evidence (`reports/final_readiness_audit.md` S3) | ONU11, ONU23 | The audit's headline correction: ONU13 has a clean Domain IV signal and should be TRUSTED, not hedged; ONU11/ONU23 both show direct evidence of failing to compete with either structurally-covered domain |
| **V3** | `v3_phase8b_routing` | Same base route, hedge trigger = Phase 8B's continuous `route_disagreement_score`, median split (see note below) | ONU13 | The alternate structural-uncertainty signal, computed independently of Phase 9's binary rule |
| **V4** | `v4_fully_sharp` | Same base route, **no hedge anywhere** | none | The possibility that every hedge trigger is too noisy at n=3 to trust; leaves the empirically-best single route at its natural shape everywhere |
| **V5** | `v5_fusion` | Phase 9's reasoned (checked-and-losing) fusion: `0.50*composite_prior + 0.30*docking_A9_restrained + 0.20*bin_to_footprint`, computed fresh from frozen checkpoints | n/a (fusion has no separate hedge pass) | The chance that Phase 9's own n=3 internal check (fusion lost on all 3 real cases) was itself unrepresentative; the only variant bringing independent docking evidence into the score at all |

## A finding worth stating plainly: V1 and V3 are byte-identical for ONU11/13/23

`reports/phase8b/README.md`'s printed route_disagreement table
(ONU11=0.2878, ONU13=0.2849, ONU23=0.2682) is **stale** — it predates the
G2b renumbering fix's downstream regeneration (`sepiq-g2b-closure` memory:
"Phase 8B's median-split routing-rank... softened from 3/3 to 2/3 correct").
`final_readiness_audit.md` section 3.4 reused those same stale numbers
without noticing the drift. Recomputing the median split fresh from the
**current** frozen `reports/phase8b/route_disagreement.csv` (the actual
artifact, post-recompute) gives a different pattern entirely:

| target | stale README score | stale decision | **current CSV score** | **current decision** |
|---|---:|---|---:|---|
| ONU11 | 0.2878 | HEDGE | **0.2810** | **TRUST** |
| ONU13 | 0.2849 | TRUST | **0.2939** | **HEDGE** |
| ONU23 | 0.2682 | TRUST | **0.2606** | **TRUST** |

The current numbers put ONU13 = HEDGE, ONU11/ONU23 = TRUST — which is
**exactly Phase 9's deployed binary rule's pattern for these 3 targets**,
even though the two rules use different metrics (continuous JS-divergence
median-split vs. binary top-19-overlap AND) and disagree on the 3 real
HER2 cases (27A05 flips from HEDGE to TRUST between the two). V3 is built
from the current, correct artifact (not the stale numbers) — so it is
submitted anyway, as a legitimately independent construction that happens
to land on the same answer for these 3 specific clones, not silently
skipped. This drift is flagged here, not fixed in `reports/phase8b/
README.md` itself (out of this build's scope — the module docstring for
`src.chain_a_predictions.phase8b_current_routing()` carries the same note).

## Weighted-PR-AUC / core-concentrated spread (reasoned, not built as a 6th variant)

The task brief asks whether concentrating prediction mass on the
high-area footprint CORE (rather than spreading it across the full
6–8 Å dilated periphery) might score better under the competition's
area-weighted PR-AUC variant, and whether a core-concentrated spread is
cheap enough to offer as the sharp end of V2/V4.

**Reasoned answer: plausible in direction, but not built as a 6th variant
here.** `reports/final_readiness_audit.md` section 1.3 already found the
deployed footprint is *proximity*-weighted (uniform 1.0 inside 6 Å, linear
taper to 8 Å), not *area*-weighted, and that this gap is shared identically
across every variant in this build (all of them are `composite_prior` or a
linear combination that includes it) — so it is not a reason to prefer one
of the 5 variants over another, and building a 6th "core-concentrated"
variant would need a genuinely new per-residue feature (true Voronoi
contact area, not proximity) rather than a re-weighting of what already
exists. That is new feature construction, which this build's "no new
models" scope excludes; it is recorded here as a legitimate follow-up
(consistent with the audit's own "flagged as a known limitation, not fixed
here" framing), not attempted as a cheap reweighting that would just be
guessing at a core/periphery split with no real area data behind it.

## Invariants

`git diff` against `src/her2_numbering.py`, `src/priors.py`,
`data/reference/her2_residue_prior.parquet`, `submissions/latest.csv`,
`models/checkpoints/*.joblib` is empty — this task only reads frozen
artifacts and writes new files under `submissions/track_a/`.
