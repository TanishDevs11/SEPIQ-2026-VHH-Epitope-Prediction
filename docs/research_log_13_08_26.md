# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-13 — Phase 7/8A: the structural pipeline and the competition-assay thesis test

**What happened.** Four tasks, run in sequence, building the
competition-bin -> HER2-epitope bridge that is this project's central
thesis, and testing it end to end for the first time.

**Task 0 (composite prior):** Fetched 1N8Z/1S78 from RCSB, computed real
heavy-atom (<=4.5 A) contacts via `src/priors.py` rather than trusting a
literature table. The computed contacts landed almost exactly where the
literature places these epitopes without being told to (trastuzumab
557-605, domain IV; pertuzumab 128-315, domain II) - a real sanity check
that the geometry pipeline is doing the right thing. Bio.PDB's
Shrake-Rupley SASA avoided needing the `freesasa` C-extension (which later
turned out not to build on this Windows/Python-3.14 environment anyway -
relevant for Task 3 below). RabMAb: no footprint, documented UNLOCALIZABLE
(no co-structure). `data/reference/her2_residue_prior.parquet` written
(regenerable, gitignored per this project's existing `data/reference/`
convention).

**Task 1 (bin-to-footprint):** No Phase 4 checkpoint had ever been
persisted (`models/registry.yaml` was empty) - `src/bin_classifier.py`
retrains Phase 4's winning config (random_forest, whole_sequence_plus_cdr)
as a real deployable artifact. Discovered mid-task that 4 of the 5 blind
target IDs already carry real competition labels in the training release
- excluded them from training (leave-target-out) so scoring them is
genuinely out-of-sample, and got a real validation as a side effect: 4/4
correct compete/no-compete direction for both Trastuzumab and Pertuzumab,
1/4 for RabMAb (matching Phase 4's finding that RabMAb has no structural
anchor). `src/submit.py --from-prior` now produces a real,
`--validate`-passing submission from this plus Task 0's footprints -
zero docking, the structural floor.

**Task 2 (structure ensembles):** Checked ImmuneBuilder/NanoBodyBuilder2
installability directly rather than assuming - it installs cleanly on
Python 3.14 + CUDA 12.8 (this venv's torch is `2.11.0+cu128`, not the
CPU-only build an earlier exploration mistakenly found by querying the
wrong Python). One real wall: its numbering step needs the pip `anarci`
package, which is genuine ANARCI needing HMMER, no native Windows build -
monkeypatched its numbering call to reuse the WSL bridge Phase 4 already
validated (`src/numbering.py`), rather than standing up a second WSL
toolchain. All 15/15 target clones (5 blind + 10 held-out) folded as
4-member ensembles, ~4-6s each on GPU, real per-residue error estimates.
IgFold installs and imports but its checkpoint fails to load under this
torch build's `weights_only=True` security default - clean-skipped rather
than forcing `weights_only=False` on an untrusted pickle.

**Task 3 (the thesis test):** HADDOCK, ClusPro, and LightDock were each
checked and none fit this environment (license-gated CNS binary,
webserver-only, and a Windows-incompatible C-extension dependency
respectively - full detail in `src/structure/dock.py`'s docstring).
Implemented a small custom CA-level rigid-body docking sampler using the
same Ambiguous-Interaction-Restraint mechanism HADDOCK itself is built on,
with A8 (unrestrained: random anchor, random orientation) and A9
(restrained: footprint-weighted anchor, CDR3-facing orientation) sharing
identical clash-rejection/refinement/scoring so a difference is
attributable to the restraint alone.

First run came back with n=1 evaluable clone - traced to a real bug: the
Task 2 held-out sampler drew a plain random sample from fold 0 and, by
chance, hit zero of the ~93/3,874 fold-0 clones with a usable competition
label. Fixed `src/structure/fold.py::load_heldout_validation_ids()` to
prioritize fold 0's unambiguous single-competitor clones first, which
surfaced a real corpus limitation in the process: only 6 such clones exist
in the entire frozen-test fold, and all 6 are Trastuzumab-only - zero
unambiguous Pertuzumab-only cases exist there. Re-ran with n=7 evaluable
clones (all Trastuzumab-only).

**Result, far-bucket-first per the Phase 6 carry-forward:** FAR bucket
(n=3) is a near-tie, mean PR-AUC 0.197 (A8) vs. 0.198 (A9). NEAR bucket
(n=4) shows a real gap, 0.132 vs. 0.322. Overall A9 wins 5/7 clones but
the sign test does not clear significance at this n (p=0.45). **The
thesis is not confirmed** - restraint guidance helps in the bucket that
matters least and is statistically a wash in the bucket that matters most
(where the actual blind targets live). Reported as a real, hedged finding,
not forced into either a clean win or a clean loss. No real VHH-HER2
co-structure was found to validate against (RCSB search endpoint
unreachable this session, documented as a limitation of available access).

**Task 4 (consolidate):** `reports/phase7/README.md` written with the
full verdict and a plain statement of which of the three Track A routes
(prior-only, bin-to-footprint, docking) is currently best:
**bin-to-footprint (Task 1)**, on the strength of its 4/4 held-out
validation - docking's far-bucket signal is not yet distinguishable from
noise, so it is not recommended to replace or fuse into the submission
this round. README.md status board updated (Phase 3 and Phase 8A marked
done/partial, out of table order, with the honest thesis result stated
plainly rather than summarized favorably). G2b (residue numbering) is
still the submission-blocking gate - unchanged this session, confirmed by
diff.

**Status:** COMPLETE. Compute mode was GPU (RTX 4060 Laptop, CUDA 12.8).
All four tasks landed real artifacts: a prior built from real contacts, a
checkpointed and validated bin classifier, 15 real structure ensembles,
and a methodologically clean (if statistically inconclusive at this n)
thesis test. Verified: `her2_numbering.py` no diff from phase start; every
new module routes residue indexing through `get_residue_ids()`; frozen
`splits.parquet`/`labels.parquet` only read; `pytest -q` 43/43 throughout;
no giant files, checkpoints, or structure caches staged (all correctly
gitignored). Requirements.txt regenerated to pin the new dependencies
(ImmuneBuilder, openmm, pdbfixer, anarci, igfold, torch+cu128 and their
transitive deps).
