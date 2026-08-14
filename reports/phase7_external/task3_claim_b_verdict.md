# Task 3 -- CLAIM B verdict: the HER2 case study (9MTE/9MTX)

The highest-value test this project can run: does the ACTUAL frozen HER2
pipeline (composite prior, bin-classifier bin->footprint, CA-level
docking, both arms) recover the TRUE epitope of a REAL HER2-nanobody
structure -- not a proxy, not a competition-label stand-in, the real
solved cryo-EM interface? Numbering verified against 1N8Z before any
comparison (see `her2_alignment.py`; 27A05/29E09 map at 100.0%/99.75%
sequence identity over the mapped region, 47D05 at 100.0%). Full
per-residue predictions: `claim_b_her2_case_study_predictions.csv`.
Auto-generated per-case detail: `claim_b_summary.md`.

## Result, plainly: two of three VHHs bind where the pipeline has no signal at all

| VHH | true epitope size | literature domain(s) | base rate (n/581) | best route PR-AUC | best route |
|---|---:|---|---:|---:|---|
| 27A05 (9MTE) | 23 | Domain I, Domain III | 0.0396 | 0.0433 | composite_prior / bin_to_footprint (tied) |
| 47D05 (9MTE) | 14 | Domain I, Domain II | 0.0241 | **0.1234** | **composite_prior** |
| 29E09 (9MTX) | 19 | Domain I, Domain III | 0.0327 | 0.0553 | docking_A8_unrestrained |

**27A05 and 29E09 bind Domain I/III** -- a region neither of this
project's two real co-structures (1N8Z/trastuzumab domain IV, 1S78/
pertuzumab domain II) has any contact information about. Zero residue
overlap with either footprint for both. Every route's PR-AUC sits at or
barely above its own base rate (27A05: 0.0433/0.0433/0.0355/0.0396 vs
base 0.0396; 29E09: 0.0392/0.0392/0.0553/0.0327 vs base 0.0327) --
**indistinguishable from random guessing.** This is not a failure of any
one route; it is the honest, structural consequence of a pipeline built
entirely from two competitor footprints being asked about a third region
it was never given any information about. The bin classifier's own
P(compete) predictions for these two are ambiguous rather than
confidently wrong (27A05: 0.43/0.47 tras/pert; 29E09: 0.67/0.68 tras/pert
-- both competitors scored similarly high, which the classifier cannot
resolve into "neither," since it was never trained on a domain I/III
label to begin with).

**47D05 touches Domain II** (2 of 14 true-epitope residues directly
overlap the real pertuzumab contact set) and is the one case where a real
signal appears -- but only via the **VHH-agnostic composite prior**
(PR-AUC 0.1234, 5.1x its own base rate of 0.0241), not via the
bin-classifier-weighted route this project has otherwise called its
current best Track A route (0.0577, 2.4x base -- real but much weaker),
and NOT via docking either arm (A8 0.0217, actually *below* base rate;
A9 0.0303, barely above). The VHH-agnostic prior wins here specifically
because it isn't gated by this VHH's P(compete) prediction -- and that
prediction (P(compete_pertuzumab)=0.657) is a real, correctly-directed
signal, just not confident or precise enough for the bin-to-footprint
weighting to outperform simply not weighting by it at all.

## Docking underperforms the two simpler routes in every single case

`docking_A8_unrestrained` and `docking_A9_restrained` are the LOWEST- or
near-lowest-scoring route for all three VHHs (27A05: A8 worst of 4;
47D05: A8 worst of 4, A9 second-worst; 29E09: A9 worst of 4, though A8 is
actually the best route there by coincidence of a broad, evenly-spread
search happening to touch part of the true patch). Restraint-guided (A9)
does not consistently beat unrestrained (A8) here either -- A9 wins for
27A05 and 47D05, loses for 29E09 -- consistent with CLAIM A's own finding
that the docking mechanism's benefit is real but modest and not
uniform, now observed directly on the actual target antigen rather than
an external stand-in.

## Sequence distance from SEPIQ training: not a memorization story

| VHH | identity to nearest SEPIQ training clone |
|---|---:|
| 27A05 | 0.3068 |
| 47D05 | 0.3926 |
| 29E09 | 0.3293 |

All three sit at moderate-low identity (~0.31-0.39, max 3-mer Jaccard,
the same measure `dock.py`'s own far/near split uses) -- far enough from
the SEPIQ training corpus that these results are not an artifact of
near-duplicate memorization, but not so far that a null result here could
be dismissed as "an unfair, totally alien sequence." These are ordinary
working nanobodies, structurally and sequence-wise unremarkable relative
to what this project's classifier was trained on.

## Verdict: a real, honest, mostly-negative result -- reported as such, not tuned

**The frozen HER2 pipeline does not reliably recover real HER2-nanobody
epitopes.** Of three genuine test cases, two (67%) are indistinguishable
from chance across every route this project has built, because they bind
a receptor region (Domain I/III) this project's supervision (two
competitor footprints, domain IV and domain II only) structurally cannot
speak to. The one case with partial signal (47D05, Domain II, overlapping
the pertuzumab region) is recovered only by the simplest, VHH-agnostic
route -- not by the bin-to-footprint route this project has called its
current best Track A submission mechanism, and not by docking either arm.

This is exactly the kind of finding the task instructions asked not to
paper over ("If it doesn't [recover the epitopes], that is equally
important to know before submission. Do not tune to make it pass.") --
and it is a materially important one: **this project's structural
supervision covers 2 of HER2's 4 domains** (IV and II, from 1N8Z/1S78),
and on real evidence, VHHs binding the other two domains get no benefit
from any route built so far, docking included. It does not undermine
CLAIM A's finding (the docking *mechanism* generalizes, on the 232-complex
external set, when there IS a usable signal to bias toward) -- it shows
that for THIS specific target, the signal the pipeline currently has
access to simply doesn't cover most of the epitope space a real VHH can
occupy.
