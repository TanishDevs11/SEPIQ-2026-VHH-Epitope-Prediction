# Supervision strategy for the competition-assay (Tier 1) signal

**Phase 0D, 2026-07-25.** This document compares candidate learning targets
for turning the 26 raw `Marin-*` IE-score columns (decoded in
`docs/assay_dictionary.md`) into epitope-bin supervision for the Tier-1
thesis (`docs/g3_verdict.md`, verdict: PROCEED SIMPLIFIED, 3,746 usable
labeled binders). This is a design comparison, not an implementation — no
thresholds are chosen, no labels are constructed, no splits are made here.

**Evidence this comparison is grounded in, all from prior work this
session/last session:**

1. **Unimodal distributions.** `reports/figures/g4_competition_ie_score_distribution.png`
   (last session) showed all three competitor conditions are strongly
   unimodal, corpus-wide and restricted to labeled binders — a sharp peak
   near 0, long left tail to the `-500` clamp. **No natural bimodal
   valley exists to threshold at** (`docs/gates.md` G4).
2. **Redundancy.** This session's PCA/clustering (`docs/assay_dictionary.md`
   §4) found ~8–11 effective independent dimensions across the 26 raw
   columns, not 26 and not simply 3 (one per antibody) — a
   phase/cycle/temperature batch structure partially confounds antibody
   identity, so per-antibody signals are not cleanly separable from
   technical covariates in the raw scores.
3. **Scale.** Only 3,746 labeled binders carry any usable competition data
   at all (`docs/g3_verdict.md`), with per-antibody sub-counts of
   2,768–3,024 — small by deep-learning standards, comparable to a
   classical-ML regime.
4. **Sign convention.** Competition is signaled by a *rise* in IE-score from
   the matched same-phase `Her2` baseline to the antibody-blocked arm, not
   by the raw blocked-arm value alone (`docs/assay_dictionary.md` §2a) —
   any label construction must difference against the correct baseline.

---

## Option A: Binary classification (competes / doesn't, per antibody)

Three independent binary heads (Trastuzumab / Pertuzumab / RabMAb), each
predicting compete-vs-not from a thresholded, baseline-differenced
IE-score.

**Pros:**
- Matches the roadmap's own G3-simplified fallback exactly
  (`docs/g3_verdict.md`); simplest to implement, easiest to regularize
  given only ~2,700–3,700 labels per head.
- Directly interpretable: "this VHH plausibly occupies the Trastuzumab
  footprint" is a sentence a structural biologist can act on.
- Naturally extends to a multi-label (not multi-class) setup, since 2,000
  of 3,746 binders (53%) have data for all three antibodies simultaneously
  and competition is not mutually exclusive across competitors
  (`docs/g3_verdict.md`).

**Cons — and this is the evidence-grounded objection, stated head-on:**
- **A clean binary target does not exist in this data.** Finding 1 above is
  decisive: the raw competition-arm distributions are unimodal with no
  natural cut point. Any binary label requires an arbitrarily chosen
  threshold on a continuous, batch-confounded quantity (finding 2), and a
  wrong threshold silently inverts or dilutes the supervision signal for
  the entire downstream pipeline — exactly the failure mode the roadmap's
  G4 gate exists to prevent. Binarizing here is a real information loss
  imposed on data that doesn't natively support a sharp cut.
- Discards the batch structure entirely rather than correcting for it —
  the threshold would be applied to whatever residual signal survives
  after conflating phase/cycle/temperature effects with antibody identity.

## Option B: Multi-task regression on all 26 (or the effective-independent subset) IE scores

Predict the continuous IE-score (or the baseline-differenced score) for
each of the 26 raw columns — or, informed by finding 2, for a reduced set
of ~8–11 effective components — as a multi-task regression head.

**Pros:**
- **Matches the data's actual shape.** The signal is continuous and
  unimodal (finding 1); regression doesn't force an artificial cut. This is
  the most evidence-consistent option of the four.
- The ~8–11 effective-dimension finding (finding 2) is a direct, principled
  recipe for a smaller multi-task head (e.g., regress onto the top PCA
  components, or onto one summary score per batch-corrected antibody arm)
  rather than either the unwieldy full 26 or an oversimplified 3.
- Multi-task regression naturally shares statistical strength across
  correlated targets (e.g., the two Trastuzumab-C1/C2 columns, or the
  Pertuzumab/RabMAb/Tras-C3 batch cluster) via a shared representation,
  which partially compensates for small per-target label counts (finding
  3).
- Regression targets can still be converted to a bin call downstream at
  inference/reporting time by whatever threshold Phase 2 settles on,
  without having committed to that threshold during training — strictly
  more flexible than Option A, which bakes the threshold in upstream.

**Cons:**
- Harder to explain/interpret directly; a stakeholder wants "does it
  compete," and a regression output requires an extra translation step.
- Still inherits the batch-confound problem unless the *baseline-corrected*
  score (finding 4), not the raw column, is the regression target — this
  is a a real design requirement, not a minor detail: regressing raw
  `Tras_C3` values, for instance, would partly be learning to predict
  Pertuzumab/RabMAb batch effects (their rho with `Tras_C3` is 0.87–0.89,
  higher than `Tras_C3`'s correlation with its own `Tras_C1`/`C2`
  replicates).
- 26-dimensional (or even 8–11-dimensional) multi-task regression is more
  moving parts than Option A for a project whose G3 verdict already forced
  a "simplified," heavily-regularized scope.

## Option C: Latent competition embedding

Learn a low-dimensional (e.g., 2–4 dim) latent embedding per clone from the
26 raw columns (e.g., via the PCA/factor structure in
`docs/assay_dictionary.md` §4, or a learned autoencoder), used as an
auxiliary representation or distance metric rather than a directly
supervised target.

**Pros:**
- Directly motivated by finding 2: if ~8–11 dimensions capture the real
  signal, a compact learned embedding could in principle separate
  genuine antibody-competition axes from the phase/cycle/temperature batch
  axes that are currently entangled in the raw correlation structure —
  something neither A nor B does explicitly.
- Could in principle produce a continuous "competition space" where
  structural-bin assignment becomes a downstream clustering/nearest-neighbor
  step rather than a hard classification/regression commitment.

**Cons — the largest of any option here:**
- With only 783 fully-complete rows and ~277K rows with ≥6 of 26 non-null
  (`docs/assay_dictionary.md` §4), there is not enough densely-observed data
  to fit an embedding that reliably disentangles the batch axes from the
  antibody axes — the PCA already run this session is itself evidence of
  this difficulty, not a solution to it (finding 2's caveat about the
  clamp-value-dominated PC1/PC2 scatter is a preview of how messy this gets
  in practice).
- Unsupervised/latent representations are the hardest of the four options
  to validate against ground truth with only 3,746 labeled, competition-
  assayed binders — there's no obvious way to check "did the embedding
  actually separate Trastuzumab-competition from Pertuzumab-competition"
  without already having the labels Option A/B would use directly.
- Least interpretable, hardest to explain in a technical report, and the
  option most likely to consume disproportionate engineering time for
  uncertain payoff given the project's "SIMPLIFIED" G3 branch and the
  solo/coursework timeline constraint (`Sepiq2026 pipeline plan v3.md` §11).
  This is exactly the kind of scope this plan's own cut-order logic says to
  defer or drop.

## Option D: Hybrid

Multi-task regression (Option B) as the primary training signal, on the
baseline-corrected scores for a reduced ~8–11-dimensional effective target
set, with a binary compete/non-compete call (Option A) derived
*downstream* at inference/reporting time by thresholding the regression
output — never trained directly as a classification loss.

**Pros:**
- Gets Option B's evidence-consistency (no premature binarization during
  training, shared statistical strength across correlated targets) *and*
  Option A's interpretability at the point where a human actually needs an
  answer ("does it compete with Trastuzumab: yes/no").
- The threshold decision is deferred to exactly one place (post-hoc, at
  reporting time) rather than baked into the loss function — if Phase 2's
  eventual threshold work revises the cut, only the reporting layer needs
  to change, not a retrained model.
- Consistent with the roadmap's Phase 9 fusion design, which already
  expects a continuous score to be thresholded/calibrated downstream
  (`Sepiq2026 pipeline plan v3.md` §Phase 9), so this isn't a novel
  architecture pattern for this project.

**Cons:**
- Most moving parts of any option that doesn't also try Option C's latent
  embedding — regression head, baseline-differencing logic, and a
  post-hoc threshold rule are all still required.
- Still depends entirely on Phase 2 resolving what the "correct" baseline
  differencing and eventual threshold actually are; a hybrid design doesn't
  remove that dependency, it just isolates it to one well-defined
  downstream step instead of scattering it through training.

---

## Ranked recommendation

1. **Option D (hybrid): regress on baseline-differenced scores over a
   reduced effective-dimension set; derive binary calls downstream by
   thresholding.** This is the option most consistent with all four
   findings simultaneously — it respects the unimodal continuous
   distribution (finding 1), exploits the ~8–11-dimension redundancy
   structure (finding 2) rather than either ignoring it (Option A) or
   over-engineering around it with too little data (Option C), and defers
   the one genuinely unresolved decision (the numeric threshold) to a
   single, explicit, revisable location rather than a training-time
   commitment.
2. **Option B (pure multi-task regression), as a fallback if Option D's
   extra threshold-calibration step proves not worth the engineering time**
   given the project's SIMPLIFIED-branch, solo-timeline constraints
   (`Sepiq2026 pipeline plan v3.md` §11). Nearly as evidence-consistent as
   D; loses only the built-in interpretable output.
3. **Option A (pure binary classification), acceptable only under time
   pressure**, and only if implemented with the baseline-differenced score
   (finding 4) rather than a raw-column threshold — a raw-column threshold
   is not recommended under any circumstance, given finding 1's unimodality
   and finding 2's batch confound.
4. **Option C (latent embedding) — not recommended for this phase.** The
   data density needed to make it pay off (dense multi-column coverage per
   clone) doesn't exist at meaningful scale (783–277K rows depending on
   completeness threshold, out of 3,746 labeled binders total), and it is
   the option most likely to blow the solo/coursework timeline for a
   payoff that the simpler options already substantially capture. Revisit
   only if Phase 4/5 representation work independently produces a strong
   embedding space that this could piggyback on.

**This ranking is explicitly conditional, not locked in.** What Phase 2
must resolve before Option D (or any option) is finalized:

- **The exact baseline-differencing rule**: which `Her2*` column is the
  "matched baseline" for each competition column (same phase, same cycle
  where one exists — `docs/assay_dictionary.md` §2a establishes the
  *principle*, not the exact per-column pairing table, which is Phase 2
  work).
- **The numeric threshold** (or, under Option D, the *reporting-time*
  threshold) for calling a difference "competing" — Phase 2's own
  mandate per the roadmap (`Sepiq2026 pipeline plan v3.md` §Phase 2), since
  no distribution-derived cut exists (finding 1).
- **Whether the ~8–11 effective dimensions found this session survive
  baseline-differencing** — this session's redundancy analysis was run on
  *raw* IE-scores, not baseline-differenced ones; the batch structure that
  drives much of the current redundancy could shrink, persist, or shift
  once each column is expressed relative to its matched baseline. Re-running
  the correlation/PCA analysis on differenced scores is a natural
  Phase 2 first step, not a repeat of this session's work.
- **How many binders survive baseline-differencing with a non-degenerate
  score** (some clones' matched baseline may itself be null or clamped,
  shrinking the 3,746 further) — this directly affects whether Option A's
  per-antibody label counts stay viable.

## The RabMAb structural gap

**Flagged explicitly, not glossed over:** Trastuzumab and Pertuzumab each
have a published co-crystal structure with HER2 (PDB 1N8Z, domain IV; PDB
1S78, domain II — `Sepiq2026 pipeline plan v3.md` §2.2), so a "competes with
Trastuzumab" call can be mapped to a specific structural footprint by any of
the four options above. **RabMAb (Cell Signaling, clone D8F12) has no known
co-crystal structure with HER2 in this project's current literature set**
(`docs/g3_verdict.md`, `docs/gates.md` G4) — despite RabMAb having the
*highest* per-binder data coverage of the three competitors (41.3% vs.
39.3%/37.8%, `docs/g3_verdict.md`).

**Consequence for every option above, equally:** a "competes with RabMAb"
output, however it is produced (binary call, regression score, or latent
axis), is currently an **unlocalized signal** — it says a clone's epitope
overlaps a known immunodominant region of HER2, but not *which* region,
until either (a) a D8F12 co-structure or vendor epitope-mapping reference is
sourced, or (b) RabMAb-competition is used only as corroborating/ensemble
evidence alongside a Trastuzumab or Pertuzumab call rather than as a
standalone localization signal. This is a data-sourcing task for whoever
picks up Phase 3 (composite HER2 prior) or Phase 8A (structural modelling),
not something resolvable from the training CSV or its dataset card — it is
noted here so the choice of supervision target (all four options alike)
does not implicitly assume a structural mapping for RabMAb that doesn't yet
exist.
