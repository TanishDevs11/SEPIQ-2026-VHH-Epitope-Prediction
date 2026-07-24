# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-07-25 — Phase 0A/2 data access: gates closed, G3 verdict

**What happened.** The SEPIQ 2026 training data (`sepiq-2026/SEPIQ-2026-training-data`,
gated on HuggingFace) was downloaded for the first time this session —
`data/raw/` had been empty prior to this (only `.gitkeep`), despite earlier
planning documents assuming it was already in hand. Access was granted via
a user-provided HF token; the file (`AVIDa-hHER2.csv`, 499.3 MB, 1,843,875
rows × 36 columns) plus its `README.md` and (empty) `LICENSE` were pulled
down and hashed (`data/reference/raw_manifest.yaml`).

**G3 verdict: PROCEED SIMPLIFIED.** 7,316 labeled binders in the corpus;
3,746 (51.2%) carry at least one usable competition-assay value across the
Trastuzumab/Pertuzumab/RabMAb sublibrary columns. That lands inside the
roadmap's 1,000–5,000 bracket, not the >5,000 full-pipeline bracket and
nowhere near the <1,000 pivot bracket. Tier 1 survives, at reduced scale.
Full counts and the bias analysis (competition-assayed binders skew toward
higher NGS read depth and stronger enrichment scores — an ascertainment
effect, not a random subsample) are in `docs/g3_verdict.md`.

**What contradicted the roadmap's assumptions, plainly:**

1. **A third competitor exists that was never in the plan**: an anti-HER2
   rabbit monoclonal antibody ("RabMAb", Cell Signaling D8F12), tested
   under the same panning design as Trastuzumab and Pertuzumab, with
   comparable data coverage (41.3% of binders vs. 39.3%/37.8%). No
   structural epitope reference for it exists yet in the project's
   literature set — 1N8Z/1S78 only cover Trastuzumab/Pertuzumab.
2. **The `TRAS`/`PERT`/"IE score" schema in the roadmap was speculative and
   wrong in the specifics.** Real columns are 26 continuous per-sublibrary
   IE-scores (`Marin-*`, temperature × cycle × replicate) plus two
   aggregates (`background_IE_score`, `target_IE_score`). "Competition" is
   not a precomputed field anywhere in the file — it has to be derived by
   differencing antibody-blocked IE-scores against the unblocked `Her2*`
   baseline, which is Phase 2 work, deliberately not done this session.
3. **The corpus is a single alpaca's repertoire** ("Marin"), not a
   multi-animal pool — simplifies any future camelid-divergence analysis
   (fewer confounds) but also means there is no cross-animal generalization
   evidence available from this release alone.
4. **Binder labels are far rarer than "1.84M sequences" suggests.** Only
   19,367 rows (1.05%) carry any `Yes`/`Not` call at all; 98.95% are
   `non-sig.` or `noise`. Tier 2 (binder/non-binder supervision) is ~19K
   labels, not 1.84M — the 1.84M is Tier 3 (unlabeled) scale only.
5. **The competition-assay values are strongly unimodal**, not bimodal
   (`reports/figures/g4_competition_ie_score_distribution.png`). There is
   no natural distribution-derived compete/non-compete threshold; Phase 2
   will need a reasoned rule, not a modality cut.
6. **Only 5 challenge target clones are published, not 7** (ONU11, ONU13,
   ONU23, ONU24, ONU429, per the challenge HF Space's "Tracks" tab), and one
   of them (ONU11) is labeled `noise` in the training data — not a
   confirmed binder. G6 ("are the blind targets guaranteed binders?") is
   answered directly: no.
7. **G2/G2b (submission residue numbering and format) remain genuinely
   BLOCKED** — the challenge platform states submission formats and
   templates are still being finalized. `src/her2_numbering.py` and
   `src/submit.py`'s schema were deliberately left provisional rather than
   guessed at, to avoid locking in a wrong numbering convention (the
   roadmap's own highest-risk failure mode).

**Gates closed this session:** G1 (closed), G3 (closed), G5 (closed), G6
(closed), G9 (closed). Partial: G4, G7, G10. Still blocked: G2/G2b, G8. Full
evidence trail in `docs/gates.md`.

**Engineering changes:** `configs/targets.yaml` now lists the real 5 target
IDs instead of `TARGET_0N` placeholders. `python -m src.submit --null`
produces a 3,150-row (5 targets × 630 provisional residues) submission that
passes `--validate`; `pytest -q` is 8/8 green. No submission template exists
yet from the organizers to validate against.

**Explicitly not done this session** (deferred to the next phase, now that
the G3 branch is known): MMseqs2/clustering, split generation, feature
engineering, embeddings, model training, and the broader Phase 1 EDA. The
G3 verdict determines what that EDA should specifically look for (e.g., the
read-depth bias found here should be a named covariate in the cluster/EDA
work), so it was correctly sequenced after this session, not before.

**Next:** Phase 1 EDA and cluster-aware split design, informed by the
PROCEED SIMPLIFIED verdict and the read-depth bias documented in
`docs/g3_verdict.md`.
