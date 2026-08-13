# Phase 7/8A: the Structural Pipeline and the Competition-Assay Thesis Test

Consolidates this phase's four pieces: the real composite HER2 prior, the
bin-to-footprint projection (the structural floor and first real Track A
submission), the VHH structure ensembles, and the thesis test -
restraint-guided vs. unrestrained docking. Detail is in each linked file
and module; this page is the bottom line, including the headline result:
**does the competition-assay bridge (A9 vs. A8) actually hold up?**

## Task 0: the composite prior, from real contacts

`src/priors.py` -> `data/reference/her2_residue_prior.parquet` (gitignored,
regenerate with `python -m src.priors --build`; inputs
`data/reference/pdb/{1N8Z,1S78}.pdb` are committed).

Real heavy-atom (<=4.5 A) contacts computed from the actual PDB
coordinates, not trusted from a literature table, land almost exactly
where the literature places these two epitopes without having been told
to: **Trastuzumab** direct contacts span residues 557-605 (domain IV,
juxtamembrane - textbook), **Pertuzumab** direct contacts span 128-315
(domain II, dimerization-arm region). After 6-8 A KD-tree spatial
dilation, the two footprints (47 and 118 residues respectively) do not
overlap at all - consistent with the two antibodies binding structurally
distinct, non-competing epitopes. SASA (Bio.PDB's Shrake-Rupley, no
`freesasa` C-extension needed) masks 296/630 provisional residues as
buried; 588/630 have coverage from at least one of the two structures.
**RabMAb gets no footprint term** - no co-structure exists, and it scored
~chance in every sequence-only phase run to date (Phase 4), so nothing
here would have anything real to fit against - documented as
UNLOCALIZABLE, not silently dropped.

## Task 1: bin-to-footprint, the structural floor, and a real submission

`src/bin_classifier.py` + `src/submit.py --from-prior`.

No Phase 4 checkpoint had ever been persisted (`models/registry.yaml` was
empty). This retrains Phase 4's winning config (`random_forest`,
`whole_sequence_plus_cdr`) as a deployable artifact - with the 5 blind
targets excluded from training (leave-target-out), which turned out to
matter more than expected: **4 of the 5 published blind IDs already carry
real competition labels in the training release.** Scoring them
out-of-sample gives a genuine, if small-n, validation:

| Target | truth Tras | pred p(Tras) | truth Pert | pred p(Pert) | truth Rab | pred p(Rab) |
|---|---|---|---|---|---|---|
| ONU13 | competes | 0.80 | no-compete | 0.00 | competes | 0.16 |
| ONU23 | no-compete | 0.20 | no-compete | 0.22 | competes | 0.15 |
| ONU24 | competes | 0.98 | competes | 0.96 | no-compete | 0.02 |
| ONU429 | competes | 0.99 | competes | 0.92 | competes | 0.24 |

**Trastuzumab and Pertuzumab: 4/4 correct compete/no-compete direction at
a 0.5 threshold, on genuinely held-out targets.** RabMAb: 1/4 - consistent
with Phase 4's finding that RabMAb carries a real but much weaker signal
with no structural anchor (Task 0). This is the strongest single piece of
evidence in this phase that the competition-assay signal is real and
learnable, not just correlational within the training fold.

`src/submit.py --from-prior` combines these predictions with Task 0's
footprints: `score(r,v) = 0.4*P(tras|v)*tras_footprint(r) +
0.4*P(pert|v)*pert_footprint(r) + 0.2*background_prior(r)`, hard-masked by
exposure, clipped to `[0.01, 0.95]` for exposed residues. Weights are
reasoned, not fit (too few held-out structures for a real fit, per the
roadmap's own Phase 9 rule). **Produces a real, `submit.py
--validate`-passing submission (3,150 rows, 5 targets x 630 residues) from
zero docking** - the structural floor and the A-side of the A9-vs-A8
ablation below.

## Task 2: VHH structure ensembles

`src/structure/fold.py` -> `data/processed/structures/<clone_id>/`
(gitignored).

NanoBodyBuilder2 (ImmuneBuilder) installed cleanly on this Python
3.14/CUDA 12.8 environment - the one real wall was its numbering step,
which imports the pip `anarci` package (the genuine ANARCI, needing the
HMMER binary with no native Windows build - the same constraint Phase 4
already solved). Rather than a second WSL toolchain, `fold.py` monkeypatches
NanoBodyBuilder2's numbering call to reuse the already-validated WSL
bridge (`src/numbering.py`). **All 15/15 target clones folded
successfully** (the 5 blind targets + 10 held-out validation clones from
the frozen_test fold), each as the required **4-member ensemble** (not a
single structure) with real per-residue error estimates (mean CA spread
0.5-1.0 A across the ensemble), ~4-6 seconds per clone on GPU.

IgFold ("cross-check if it installs" per the task) does pip-install and
import cleanly, but its pretrained checkpoint fails to load under this
torch build's stricter `weights_only=True` default (a PyTorch >=2.6
security change) - forcing `weights_only=False` would execute arbitrary
code from a third-party pickle, so this is a documented clean-skip, not a
patched-around workaround.

## Task 3: THE THESIS TEST - does restraint-guided docking beat unrestrained?

`src/structure/dock.py` -> `reports/phase7/docking_contact_frequencies.csv`,
`docking_thesis_test.csv`.

**Tooling reality check, each attempted and each documented in the module
docstring:** HADDOCK needs either a license-gated CNS binary or a
non-automatable webserver account; ClusPro is webserver-only; LightDock
(the task's own named "lightweight option") depends on `prody`, which has
no Windows/Python-3.14 wheel and fails to build without several GB of
MSVC Build Tools. None fit. Instead: a small custom CA-level rigid-body
docking sampler implementing the same **Ambiguous Interaction Restraint**
(AIR) mechanism HADDOCK itself is built on - "these residues should be
near those residues," not an exact pose. A8 places the ligand with a
uniformly random receptor anchor and a uniformly random orientation; A9
biases the anchor toward the Task 0/1 footprint-weighted score and faces
the ligand's CDR3 (IMGT 105-117) toward it. Everything else - clash
rejection, greedy approach-distance refinement, contact-count scoring - is
identical between arms, so any difference is attributable to the
restraint alone. The A9 restraint classifier is a SEPARATE retrain
excluding **all 15** docking-evaluation clones (not just the 5 blind
targets), since Task 1's deployed checkpoint trains on fold 0 and would
otherwise leak the held-out clones' own labels into the very restraint
being tested.

**A real bug the first run caught:** the held-out validation sampler
(Task 2) originally drew a plain random sample from fold 0 and, by chance,
hit zero of the ~93/3,874 fold-0 clones carrying a usable competition
label - the thesis-test evaluation came back n=1. Fixed by prioritizing
fold 0's unambiguous single-competitor clones first. This surfaced a real
corpus limitation: **fold 0 contains only 6 such clones, and all 6 are
Trastuzumab-only - zero unambiguous Pertuzumab-only cases exist in the
frozen-test fold.** This phase's thesis-test result is therefore
Trastuzumab-only; it says nothing yet about the Pertuzumab-restraint case.

There is also **no known real VHH-HER2 co-structure** to validate
against - checked against the two structures on file (both conventional
Fabs) and this project's own literature pass; an RCSB full-text search
was attempted but the endpoint was unreachable from this environment this
session (documented as "not found given available access," not a
confirmed absence - worth re-checking with a working network path).

### The result, far-bucket-first (Phase 6 carry-forward)

n=7 evaluable clones (all Trastuzumab-only, see above). Base rate (true
footprint size / receptor size) = 47/581 = 8.1%, so both arms clear chance.

| Bucket | n | mean PR-AUC A8 (unrestrained) | mean PR-AUC A9 (restrained) | A9 wins | sign-test p |
|---|---|---|---|---|---|
| **FAR** (lower training-set similarity) | 3 | 0.197 | 0.198 | 2/3 | 1.00 |
| NEAR | 4 | 0.132 | 0.322 | 3/4 | 0.63 |
| ALL | 7 | 0.160 | 0.269 | 5/7 | 0.45 |

<p align="center">
  <img src="figures/thesis_test_pr_auc.png" alt="Per-clone PR-AUC bar chart, A8 unrestrained vs A9 restrained, sorted by training-set similarity with the FAR bucket shaded" width="620">
</p>

Per-clone, the shaded region above is the FAR bucket: A9 (orange) is not
consistently above A8 (blue) there the way it is in the unshaded NEAR
region on the right - the same near-tie the table reports, visible clone
by clone rather than only as an average.

`ONU13` (the rightmost bar, NEAR bucket) is this run's largest single A9
win (PR-AUC 0.086 -> 0.586) and shows the mechanism plainly at the
per-residue level:

<p align="center">
  <img src="figures/contact_frequency_profile.png" alt="Per-residue docked-ensemble contact frequency along HER2 for ONU13, A8 vs A9, with the true Trastuzumab footprint region shaded" width="700">
</p>

A9's contact frequency (orange) concentrates almost entirely inside the
true footprint band (residues ~530-608, shaded); A8's (blue) is smeared
in small, noisy peaks across the entire 630-residue receptor with no
enrichment in that band at all - exactly what "restraint-guided" should
look like when it works, on the clones where it does work.

<p align="center">
  <img src="figures/docking_structural_render.png" alt="3D scatter of the real 1N8Z HER2 receptor CA coordinates for ONU13, colored by docked-ensemble contact frequency, A8 left vs A9 right, shared color scale" width="720">
</p>

The same result in 3-D, on the real 1N8Z coordinates (shared color scale
across both panels): A9's hot spot sits on the domain IV tip: the
juxtamembrane region docking is supposed to find; A8's signal is
diffuse across the whole receptor surface with no single preferred site.

**Verdict: the thesis is not confirmed, and that is the honest result to
report.** Restraint guidance shows a real mean improvement in the NEAR
bucket, but in the FAR bucket - the regime this project's own Phase 6
carry-forward flags as the one that actually matters, because it is where
the 5 genuinely blind targets live - A9 is a statistical tie with A8
(0.197 vs. 0.198, n=3, direction 2/3 but the gap is noise-sized). Overall
A9 wins the majority of clones (5/7) but the sign test does not clear
significance at this sample size (p=0.45). This is consistent with, not
contradictory to, Task 1's much stronger bin-classifier validation above:
the competition-assay signal is real and learnable (Task 1), but this
session's lightweight docking implementation does not yet demonstrably
convert that signal into better spatial epitope recovery once a VHH is
far from anything the classifier trained on. A cleaner test - more
far-bucket clones, both competitors represented, a real docking engine -
is the natural next step, not a claim this session can make with n=3 far
and n=7 total.

## Which Track A route is currently best?

Three routes now exist. **Bin-to-footprint (Task 1) is the current best
choice for an actual submission:** it has the strongest evidence behind
it (4/4 direction-correct on genuinely held-out targets, for both
competitors that Task 0 could localize), it is fast and deterministic,
and it is what `submissions/latest.csv` is built from. The composite
prior alone (Task 0, VHH-agnostic) is the honest floor beneath it - no
per-target discrimination at all. Restraint-guided docking (Task 3) is
the most scientifically interesting result of the phase - a real,
methodologically clean thesis test - but its far-bucket signal is not yet
distinguishable from noise, so it is not recommended to replace or fuse
into the submission this round. Revisit if a future session can grow the
far-bucket, Pertuzumab-labeled evaluation set (this corpus's fold 0
cannot currently supply one) or swap in a real docking engine.

## Still blocking a real submission

**G2b (residue numbering) remains BLOCKED** - `her2_numbering.py` is
unchanged, `NUMBERING_SCHEME = "PROVISIONAL"`, and every module in this
phase routed through `get_residue_ids()` rather than any hardcoded range,
so resolving G2b is still a one-function swap, not a rewrite. The
`submissions/latest.csv` this phase produces is format-valid and
structurally grounded but not a real, submittable answer until G2b
resolves.

## Invariants confirmed intact

- `src/her2_numbering.py`: byte-identical, no diff since Phase 0 (checked
  via `git log`/`git diff` against the last commits that touched it).
- All HER2 residue indexing in every new module (`priors.py`,
  `submit.py`, `bin_classifier.py`, `structure/fold.py`,
  `structure/dock.py`) goes through `her2_numbering.get_residue_ids()` -
  no hardcoded residue range anywhere else.
- Frozen artifacts (`data/processed/splits.parquet`, `labels.parquet`)
  untouched - only read.
- `import src.priors`, `import src.bin_classifier`,
  `import src.structure.fold`, `import src.structure.dock` all succeed.
- `pytest -q`: 43/43 passed (35 pre-existing + 8 new geometry tests for
  `src/structure/dock.py`; `src/priors.py`'s own geometry tests were added
  in Task 0 and are included in the pre-existing count).
- No giant files, model weights, or structure caches staged: `models/
  checkpoints/` and `data/processed/structures/` are gitignored; the two
  reference PDB files committed in Task 0 (688 KB, 1.4 MB) are the largest
  new binary-ish artifacts, both real reference structures, not generated
  weights.
