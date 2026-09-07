# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-16 — G2b closure: official HER2 numbering, the offset audit

**What happened.** The organizers emailed the exact HER2 antigen construct
used for the challenge — full-length UniProt P04626 numbering (signal
peptide included), the ECD plus a C-terminal 6xHis tag — closing G2b, the
gate the project's own roadmap had flagged as the single highest-
probability catastrophic bug (a numbering offset "scores like noise and
looks like a modelling failure"). The same email moved the submission
deadline out 1-2 months (June-September 2026 window from G8 becomes later;
exact new date not restated here since only the shift, not a fresh fixed
date, was communicated — re-check before relying on any specific date).

**Task 0.** Stored the construct verbatim
(`data/reference/her2_official_construct.fasta`) and verified it against a
live UniProt fetch: `construct[0:624]` matches `P04626[0:624]` exactly
(signal peptide 1-22 + mature ECD 23-624); residues 625-630 are `HHHHHH`,
not native sequence, replacing native P04626 625-652. Decision: His tag
excluded from scoring. Real scored set: P04626 full-length 1-624 (624
residues) — diffed against the old `PROVISIONAL_RESIDUE_IDS = range(1,
631)`: similar raw endpoints hid a real problem, because the old scheme's
numbers were actually MATURE (1N8Z/1S78 PDB author numbering) unmodified,
not full-length.

**Task 1.** `src/her2_numbering.py` updated in one function-swap:
`NUMBERING_SCHEME = "P04626_full_length"`, `get_residue_ids() ==
range(1, 625)`. Null submission row count changed 3,150 -> 3,120 (5
targets x 624 residues, was x630), `--validate` passes, 43/43 tests green
with no hardcoded counts needing updates.

**Task 2, the offset audit.** Verified directly (not assumed) that
1N8Z/1S78 use MATURE numbering: zero mismatches across 1704 checked
residue identities against a live P04626 fetch, a clean uniform +22
offset — independently cross-validated by the pre-existing
`her2_alignment.py` finding of the same +22 for external structure 9MTE
(found in an earlier phase for an unrelated reason). Recomputed footprints
land correctly: trastuzumab in Domain IV (full-length 579-624, 5 residues
of the dilated footprint fall just outside the construct and are dropped,
documented not silent), pertuzumab predominantly in Domain II (150-337).

**Task 3, the downstream ripple.** Fixing the prior parquet's numbering
broke every internal cross-reference against 1N8Z's own native receptor
numbering (`dock.py`, `uncertainty.py`, `claim_b.py`, `fusion.py`,
`phase7_docking_figures.py`) — a real discovery made while testing the
Task 2 fix, not anticipated up front. Architecture decision: kept 1N8Z's
native MATURE numbering as the internal reference frame for all
docking/validation machinery (already validated, self-consistent, no
reason to touch it) and converted by the verified offset only at each
seam touching the now-full-length prior, plus once more at the true
submission-output boundary. Regenerated the full downstream chain in
order (docking -> CLAIM B -> Phase 8B -> Phase 9 fusion -> figures) and
re-checked every real-ground-truth conclusion: all held, with one
real, honestly-reported exception — Phase 8B's median-split routing rank
(a research-level, non-deployed finding) softened from 3/3 to 2/3 correct,
driven by rerunning the stochastic docking pose sampler on an
already-fragile near-median tie, not by a residual numbering bug (the
CLAIM B contact-overlap sanity check came back byte-identical before and
after, the strongest evidence the fix itself is correct). The actually
*deployed* routing rule (`fusion.py`'s binary AND-of-two-zero-overlaps)
is unaffected and still 3/3 correct.

**Task 4.** `submissions/latest.csv` regenerated (3,120 rows,
`composite_prior`-alone, unchanged deployed choice, `--validate` 5/5
PASS). `docs/gates.md` G2b marked CLOSED. Full evidence trail:
`reports/g2b_closure.md`.

**Net assessment.** The catastrophic-risk item is closed correctly, not
just closed. The offset was real and would have silently misaligned every
structural artifact against the organizer's grading numbering had it
shipped as-is. The internal scientific validation (Phase 7 CLAIM A/B,
Phase 8B, Phase 9's fusion-check) was, by design, already self-consistent
in its own reference frame and did not need to change — only the true
submission boundary did. Re-running the full downstream chain rather than
assuming "the code change is enough" caught the internal-machinery
breakage (a real bug, now fixed) and surfaced the one genuine, if
inconsequential, side effect (the routing rank softening) rather than
leaving it undiscovered.
