# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-07-30 — Phase 2: competition-assay label construction (Tasks 0-4, complete)

**What happened.** Turned the 10 antibody-blocked `Marin-*` IE-score
columns decoded in Phase 0D (`docs/assay_dictionary.md`) into Phase 3
training labels: effective per-competitor sample size against the frozen
split, the baseline-differencing transform, the threshold decision
(BINARY/CONTINUOUS/HURDLE compared empirically, with plots), and
`data/processed/labels.parquet`. No model training, per scope. Full
reports: `reports/phase2/` (indexed in `reports/phase2/README.md`).
Source: `src/labels.py`, `src/labels_figures.py`.

**Task 0 — the honesty caveat, stated once.** Before any Phase 2 number
was produced, `reports/phase2/README.md` restates the frozen split's
90%-identity CV-optimism caveat from Phase 1.5: CV estimates generalization
to close relatives of the training pool, not to the more diverse blind
targets, and every Phase 2 label-quality metric inherits this. The split
decision itself was not re-opened.

**Task 1 — effective per-competitor sample size, per fold.** Extended
`reports/clustering/redundancy.md`'s aggregated-across-folds table to a
genuine per-fold breakdown, joining the frozen `splits.parquet`
cluster/fold assignment against the per-competitor usable-positive flags.
Every fold, every competitor, lands in a narrow 86-102 independent-cluster
band (overall: Trastuzumab 481, Pertuzumab 457, RabMAb 488 - reproducing
`redundancy.md` exactly, confirming the join). No competitor is
meaningfully better- or worse-powered than the others at the per-fold
level; this gates Task 3 toward one shared modeling recipe, not
competitor-specific complexity.

**Task 2 — baseline differencing, and an unplanned finding.** Implemented
`diff_c = IE(c) - IE(Marin-Her2_37C-1st-B)` for all 10 competition columns
- `Marin-Her2_37C-1st-B` is the only Her2 baseline column measured in the
same experimental phase as every competition column, so it is used for all
10, including the four 4C sub-conditions for which no phase-1st, 4C-specific
baseline exists at all (a disclosed data gap, not a shortcut). Sign
convention restated explicitly: a rise in IE-score from baseline to the
blocked arm is the competition signal. The formula structurally never reads
`background_IE_score`/`target_IE_score` (their documented 52.3%/28.7%
0.0-as-missing sentinel, `reports/eda/ie_scores.md`), enforced by an
`assert`, not just a comment. **Finding:** the matched baseline column is
itself the scarcest phase-1st column in the dataset, so baseline-
differencing costs a further ~40% attrition beyond G3's raw "has
competition data" count - 2,874/2,768/3,024 usable binders shrinks to
1,709/1,647/1,819 that actually produce a non-missing differenced score.

**Task 3 — the threshold decision, resolved empirically.** Showed the
differenced signal is discrete at low read depth (top-4 exact-value mass:
98.5% at 1-9 total reads, collapsing to 5.4% at 300+ reads - a clean,
monotonic depth-driven quantization curve) but remains unimodal at every
depth, confirming no natural valley exists to threshold at. Reused the
dataset's own established significance magnitude (+-1.3) as the BINARY
cutoff, with the caveat stated explicitly that this repurposes a threshold
calibrated for single-condition IE-scores, not a difference of two.
Compared three formulations on the labeled data: BINARY discards 51-68% of
the usable population to an ambiguous middle band (worst for RabMAb, which
also has the largest CONTINUOUS-usable population - BINARY specifically
squanders its data advantage); CONTINUOUS and HURDLE share the same usable
count by construction (hurdle is an architecture choice, not an additional
masking choice). A `depth >= 10` filter (chi-square expected-cell-count
rule of thumb) removes under 1% of the already-differenced population,
because differencing already acts as an implicit depth filter (median
depth of the differenced-usable population is 143-159 reads, versus 56 for
the raw "has competition data" population). **Ranked recommendation:**
CONTINUOUS regression on the differenced score, primary for all three
competitors; HURDLE as the natural downstream architecture (motivated by
depth-driven ascertainment missingness, not a random mechanism); BINARY
derived downstream for reporting only, never the training target. No
competitor-specific formulation deviation is justified by the evidence.

**Task 4 — the label table, assertion-gated.** `data/processed/labels.parquet`
- 19,367 rows, exactly matching `splits.parquet`. Per competitor:
`diff_<competitor>` (continuous), `missing_<competitor>` (mask),
`label_<competitor>` (primary - CONTINUOUS, gated to binder + non-missing +
depth-ok: 1,698/1,641/1,810 usable), `binary_<competitor>` (downstream-
derived, reporting only: 767/808/589 usable). Four build-time assertions
enforced (no aggregate-zero columns, every label traces to a non-missing
measurement, primary labels are binder-only, row IDs align exactly with the
frozen split) - the build raises rather than silently writing a bad table.
Provenance header (`reports/phase2/labels_provenance.json`) records the
formula, sign convention, cutoff, depth filter, and the raw-CSV SHA-256
reused from `data/reference/raw_manifest.yaml`. `labels.parquet` itself is
gitignored, consistent with `splits.parquet`'s existing convention - not
committed to git.

**Session summary.** The real, effective per-competitor sample size for
Phase 3 supervision is 1,647-1,819 baseline-differenced, depth-filtered
labeled binders (not the 2,768-3,024 raw G3 headline count, and not the
19K+ "has any competition data" corpus-wide figure) - all three competitors
within ~10% of each other, so a shared modeling recipe applies equally.
The primary Phase 3 target is CONTINUOUS regression on the baseline-
differenced score; a binary call is available downstream for reporting but
was never fit as a training target, consistent with `docs/supervision_strategy.md`'s
Hybrid-D ranking, now confirmed empirically rather than only argued
theoretically. Every number in this session inherits the 90%-identity
CV-optimism caveat restated in Task 0 - CV performance on these labels
should be read as generalization to close relatives of the training pool,
not to the blind targets.

**Next:** Phase 3 (composite HER2 residue prior) can proceed independently
of this phase's gate (it does not depend on competition labels). Phase 4
(classical ML baseline) and any competition-head modeling should build on
`data/processed/labels.parquet`'s `label_<competitor>` columns directly,
respecting the gating already applied (binder + non-missing + depth-ok)
rather than re-deriving it from the raw CSV.

---

## 2026-07-30 — PR #4 review: Phase 3 feature/numbering infra, merged after a structural fix

**What happened.** Reviewed and merged a teammate PR opening Phase 3
(`src/features.py`, handcrafted sequence descriptors; ANARCI/VHH numbering
infrastructure). Found a structural blocker before anything else could be
evaluated: the PR's version of `src/her2_numbering.py` had entirely
overwritten that file's actual content — the HER2 **antigen** residue-
indexing single source of truth (the G2a decision, `PROVISIONAL_RESIDUE_IDS`,
`get_residue_ids()`, `n_residues()`, all imported by `src/submit.py` and
`tests/test_submit.py`) — with unrelated ANARCI logic for numbering the VHH
**antibody** variable domain, a different molecule entirely. This broke the
test suite outright (`ImportError: cannot import name 'get_residue_ids'`)
on the PR branch. Fixed by reverting `her2_numbering.py` to be byte-
identical to `main` and relocating all ANARCI/VHH logic into a new
`src/numbering.py`, matching the separate module the Phase 0B design had
already planned for exactly this split (antigen vs. antibody numbering).

**Second finding, also blocking:** `src/features.py` assumed a `sequence`
column existed directly in `data/processed/labels.parquet` — it doesn't
(Phase 2's label table is deliberately sequence-free, keyed on clone ID
only) — so the module would have crashed on first real use, and had it not
crashed, its physicochemical descriptors (MW, pI, GRAVY, aromaticity,
instability index) would have run on raw sequences still carrying the
universal C-terminal 6xHis vector tag Phase 1.5 established and stripped
before clustering — a constant artifact that would have silently
contaminated every descriptor. Fixed by adding a shared helper,
`src.clustering.load_labeled_sequences_stripped()` (reuses the existing
`strip_vector_tail()`, single call site, verified byte-identical output
for `prep_labeled_fasta()` before/after the refactor), used by both
`features.py` and `numbering.py` to join real, tail-stripped sequences
back from `data/raw/` by clone ID.

**ANARCI status: UNVERIFIED-PENDING-ANARCI.** ANARCI and its HMMER
dependency are not installed in this environment; installing them was
judged disruptive enough to skip rather than force for a merge. The
graceful-degradation path (prints a clear "not installed" message rather
than crashing) was verified directly, and the ANARCI-independent
IMGT-region-splitting logic was exercised against synthetic numbered-
residue input and behaves correctly (128 positions split cleanly across
the 7 IMGT regions, no gaps/overlap) — but the module has never produced
real numbering and is labeled as such in its own docstring and stdout
report header.

**Verification before merge:** `pytest -q` 8/8 pass, `python -m src.submit
--null`/`--validate` pass, `git diff main -- src/her2_numbering.py` empty,
no new pip dependencies, no writes anywhere in either module (confirmed by
grep), `data/raw/` untouched. A useful ancillary finding surfaced by
properly stripping the tag: the *original* Phase 1 EDA amino-acid
composition report (`reports/eda/sequence_composition.md`) did not strip
the tag before counting, so its reported histidine frequency is inflated
by the constant His-tag contribution (~5.06% reported vs. ~0.4% real,
estimated from the properly-stripped labeled-subset run) — cysteine's
"rarest residue" ranking is unaffected and still holds. Not fixed here
(Phase 1 is closed/frozen); flagged for a future EDA erratum, not urgent.

**Merged:** PR #4, squash-merged to `main` (commit `5f609db`), branch
deleted. PR description updated to describe the relocation and the
verified/untested split. VHH numbering status: **unverified-pending-
ANARCI**.

---

## 2026-07-30 — PR #3 review: closed as stale/superseded, nothing merged

**What happened.** Reviewed the long-open EDA PR (`H-branch`, sequence
quality audit + sequence statistics + label analysis + Phase 3
features/numbering). Diagnosed before touching anything: the branch
diverged from `main` 25 commits ago (before Phase 1.5 clustering even
started) and was never rebased, so its `her2_numbering.py` and
`src/features.py` are literally the pre-fix, contaminated/tail-unaware
versions PR #4 fixed last session — merging either would have silently
reverted that fix (`her2_numbering.py` would overwrite the antigen
numbering module with VHH/ANARCI logic again; `features.py` would drop the
`load_labeled_sequences_stripped()` join and run descriptors on raw,
tagged sequences). Verified this concretely, not just by inspection: ran
`git diff origin/main origin/H-branch -- <file>` per file and confirmed
both regressions directly.

The two genuinely-new files (`label_analysis.py`, `sequence_statistics.py`,
neither exists on `main`) were run for real, not just read: both execute
cleanly but are stdout-only with no persisted output, and substantially
duplicate — at lower rigor — the already-merged `reports/eda/` reports
(label balance, IE-score modality/sentinel-zero handling, sequence
composition). `sequence_statistics.py` specifically doesn't account for
the 6xHis vector-tail artifact; running it reproduces the same
histidine-inflation issue already found and documented in this project.
`sequence_quality.py`'s "review follow-up" commit bundles one real fix
(duplicate-percentage denominator) with a regression — switching
`load_dataset()` to `usecols=["sequence"]` breaks `inspect_dataset()`,
confirmed by running it directly (`shape (1843875, 1)`, `columns
['sequence']` instead of the full 36-column overview). `.gitignore`
likewise bundles one good line (`*.pyc`) with one bad one (un-ignoring
`tools/`, ~100+ MB of mmseqs binaries). No hunk in the PR was both
genuinely new and cleanly mergeable on its own.

**Verdict: Case (A), fully stale/superseded.** Closed without merging
(`gh pr close 3`), with a comment itemizing every file's disposition and
evidence so the closure is legible, not just asserted. `main` was not
written to — nothing required it. Re-verified after closing: `git diff
origin/main -- src/her2_numbering.py` empty, `pytest -q` 8/8, `python -m
src.submit --validate` passes, `git status` clean.
