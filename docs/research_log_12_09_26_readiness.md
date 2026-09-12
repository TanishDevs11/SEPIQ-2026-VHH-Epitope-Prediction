# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-09-12 — Endgame readiness audit (Track A open, real templates/5F7L released)

**What happened.** Track A opened (1 Sep - 31 Oct 2026); the organizers
released the 5F7L worked example, the real `prediction_template_ONU11/13/
23.csv` templates, and corrected the IE-score description from natural log
to log10. Blind set changed to 3 clones (ONU11, ONU13, ONU23 — ONU24/429
withdrawn). Ran a read-only audit against all of this; nothing deployed
(`her2_numbering.py`, `priors.py`, `submissions/latest.csv`, frozen
splits/labels) was touched. Full writeup: `reports/final_readiness_audit.md`.

**5F7L gate.** Installed Voronota-LT (prebuilt Cosmopolitan binary, runs
natively on Windows) and reproduced the organizers' published example
numbers exactly (residue A102 area=26.2887, B1 area=97.4462). 5F7L turned
out to be a non-HER2 toy structure (H. pylori BabA/nanobody), so also ran
Voronota-LT against our own 1N8Z/1S78 co-crystals and diffed against our
4.5A binary contact definition: ours is a strict subset (misses 17-23% of
contact residues) but 11/12 missed residues already carry >=0.77 weight in
the deployed spatially-dilated footprint — no past conclusion is
materially affected. New, real gap found: the official ground truth is
area-weighted; our footprint is only proximity-weighted (forward-looking,
not a past-conclusion correction).

**Log-base correction.** Confirmed real (our cached README said "natural
logarithm," the live one says "common logarithm"), but the significance
thresholds (1.3/-1.3/-3) are byte-identical old vs new — if the values had
actually been rescaled, those thresholds would have had to move too. Our
code never recomputes the transform itself (only subtracts pre-computed
columns), so nothing downstream needs correction. Found a separate, real
issue while tracing consumers: `bin_classifier.py` trains directly on the
binary competition label, contradicting `labels.py`'s own docstring
claiming it's "never trained on directly."

**ONU11/13/23 domain inference.** Direct competition-assay evidence:
ONU23 fails to compete with both Trastuzumab (Domain IV) and Pertuzumab
(Domain II), competing only with domain-unknown RabMAb — real evidence for
Domain I/III. ONU11 shows the same pattern but is separately flagged
`noise` by the organizers' own labeling algorithm (excluded from our own
frozen splits/labels entirely) and by Phase 8B's route-disagreement
ranking (independently, rank 7/8 least confident) — doubly low-confidence.
ONU13 has an unusually clean Domain IV signal. Cross-referencing surfaced
that the currently-deployed submission's hedge routing (Phase 9's top-19-
overlap trigger: hedges ONU13, trusts ONU11/ONU23) runs backwards relative
to this direct evidence, and disagrees with a third already-built signal
(Phase 8B's continuous route-disagreement median split, which hedges
ONU11 instead) — three internal signals, three different answers, not
resolved unilaterally; written up as one of the 5-submission variants
instead.

**Submission format.** Live blocker, not a numbering nuance: required
schema is `chain, seqNum, resName, prediction`, per-clone files, VHH
numbering sequential (not IMGT), and the 5F7L worked example's ground
truth explicitly scores both chains (HER2 epitope AND VHH paratope). Our
deployed submission uses a different schema, one combined file, and has
no VHH-side predictions at all. HER2-side numbering is already correct
(confirmed against `sepiq.uk/detail`). One item left genuinely blocked:
exact template row set/ordering — `sepiq-2026/SEPIQ-2026-training-data` is
gated, no `HF_TOKEN` available this session (confirmed via 401 + public
datasets-server API, not just unattempted).

**5-submission plan.** Deployed prior as-is; an alternate-hedge variant
using Phase 8B's route-disagreement signal; an evidence-corrected hedge
using this session's ONU11/23 finding; a fully-sharp no-hedge variant
(Phase 9's "A2" config); and the already-built Phase 9 fusion (already
checked and found to lose at n=3, kept as a hedge against small-sample
noise). Camelid-enhanced prior excluded per Phase 11/13's own NO-GO.

**Verification.** All named deployed artifacts diff empty against
pre-audit `main`; `pytest -q`: 43/43 passed. External tool use (Voronota-LT,
RCSB/HF/sepiq.uk fetches) was read-only, outside the repo, using no
repository or account credential beyond public HTTP access.
