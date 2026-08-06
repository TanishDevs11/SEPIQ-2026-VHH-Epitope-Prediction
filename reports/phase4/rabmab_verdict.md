# RabMAb go/no-go diagnosis

**Question.** Phase 3's whole-sequence random-forest baseline scored
Trastuzumab 0.918 and Pertuzumab 0.885 PR-AUC, but RabMAb only 0.510. Is that
a labels problem (too few / degenerate RabMAb labels) or a signal problem
(labels are fine, sequence features just don't separate RabMAb competition)?

**Verdict: (b) weak-but-real signal, not labels-broken.** Every label-quality
metric Phase 2 already computed puts RabMAb at parity with, or ahead of,
Trastuzumab and Pertuzumab. RabMAb is not disqualified on data-quality
grounds. It is a real, harder target — recommend demoting it from primary to
secondary/exploratory supervision target, not dropping it outright (see
Recommendation).

## Evidence against (a) LABELS-BROKEN

**1. Effective independent-cluster count (Phase 2, `reports/phase2/effective_sample_size.md`).**
A grouped-CV fold can't separate two clones in the same cluster, so cluster
count, not raw clone count, is what determines how much independent signal a
competitor actually carries:

| Competitor | Clones (usable) | Independent clusters (overall) | Per-fold range |
|---|---|---|---|
| Trastuzumab | 2,874 | 481 | 94–100 |
| Pertuzumab | 2,768 | 457 | 86–98 |
| **RabMAb** | **3,024** | **488** | **92–102** |

RabMAb has the *most* usable clones and the *most* independent clusters of
the three, both overall and in every fold. It is not the undersampled
competitor — if anything it is the best-powered one.

**2. Binary label balance (`data/processed/labels.parquet`, this session).**

| Competitor | Usable n | Positive rate (overall) | Test-fold n | Test-fold positive rate |
|---|---|---|---|---|
| Trastuzumab | 767 | 54.8% | 93 | 53.8% |
| Pertuzumab | 808 | 42.8% | 99 | 40.4% |
| **RabMAb** | **589** | **47.2%** | **82** | **35.4%** |

RabMAb's overall positive rate (47.2%) is the closest to balanced of the
three — not degenerate, not a 95/5 split, nothing that would make a binary
classifier collapse to a trivial majority-class rule. (RabMAb does have the
fewest *usable* rows post-hurdle-masking, 589 vs. 767–808, but that's a
~25–30% gap, not an order of magnitude, and the cluster-count numbers above
already establish it isn't under-powered on the axis that actually
constrains grouped CV.)

**3. Missing/hurdle-masking rate.** `missing_RabMAb` is `True` for 80.2% of
all 19,367 rows, essentially identical to Trastuzumab (80.8%) and Pertuzumab
(81.1%). The hurdle/zero-as-missing rule isn't masking RabMAb any more
aggressively than the other two competitors.

**4. `diff_RabMAb` shape.** Non-null `diff_RabMAb` (n=3,824) has mean 0.024,
median 0.246, std 3.43 — a distribution shape consistent with
`diff_Trastuzumab`/`diff_Pertuzumab` (same sign convention, similar
central tendency, no obvious truncation or spike at a single value that
would indicate a construction bug).

None of the four checks Phase 2's own label-construction pipeline supports
shows RabMAb as worse-off. If anything, on cluster count and class balance,
it's the *best*-conditioned of the three competitors. Labels-broken is ruled
out.

## Evidence for real, if weak, signal (not zero signal)

The 0.510 PR-AUC headline number needs a no-skill baseline to be legible.
For the frozen test fold (n=82), the positive rate is 35.4% — a classifier
with zero information still averages PR-AUC ≈ 0.35 on this fold by chance.
Phase 3's random-forest baseline reached 0.510 (ROC-AUC 0.656), which is
**+0.156 absolute, +44% relative, over the no-skill baseline** — small
compared to Trastuzumab (no-skill ≈ 0.54, achieved 0.918) or Pertuzumab
(no-skill ≈ 0.40, achieved 0.885), but not literally uninformative. Whole-
sequence handcrafted features carry some real signal for RabMAb competition;
they are just far weaker than for the other two competitors.

## Why RabMAb is plausibly the harder target, biologically

`docs/g3_verdict.md` already flagged this at the G3-gate stage, independent
of any modeling result: **"The RabMAb competitor has no known structural
epitope in the project's current literature set (only 1N8Z/1S78 exist for
Trastuzumab/Pertuzumab)... treating RabMAb-competition as an unlocalized
signal."** Trastuzumab and Pertuzumab each block a specific, atomically
characterized HER2 footprint (domain IV and domain II respectively); a VHH's
sequence-level features (composition, CDR chemistry) plausibly correlate
with occupying one of those two well-defined pockets. RabMAb (anti-HER2
rabbit monoclonal, clone D8F12) has no published co-structure, so its
"competition" mechanism may be more diffuse (a broader footprint, steric
hindrance, or allostery rather than a tight epitope) — exactly the kind of
mechanism whole-sequence physicochemical descriptors would be least suited
to capture. This is a plausible explanation for the gap, not a confirmed
one; it is consistent with, not proven by, the modeling result.

## Recommendation

- **Not labels-broken** — no revisit to label construction is warranted;
  Phase 2's RabMAb labels are as reliable as Trastuzumab's/Pertuzumab's by
  every metric checked here.
- **Demote RabMAb from primary to secondary/exploratory supervision
  target.** It should stay in the Phase 4 model sweep (Task 3) — CDR-region
  features (Task 2) are a real chance to close some of the gap if RabMAb's
  competition mechanism has *any* sequence-level signature the coarse
  whole-sequence descriptors miss — but Trastuzumab and Pertuzumab remain
  the primary targets for anything downstream that assumes strong,
  reliable supervision (e.g. Track B epitope localization, which RabMAb
  cannot support anyway given its missing co-structure).
- If CDR-aware features (Task 2/3) do not meaningfully close the gap either,
  that would be the point to drop RabMAb from primary modeling entirely —
  not before, since the labels themselves have passed every check here.
