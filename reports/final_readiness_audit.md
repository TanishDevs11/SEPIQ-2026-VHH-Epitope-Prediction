# SEPIQ 2026 endgame readiness audit

Read-only audit against the organizers' now-released Track A materials
(guideline at `sepiq.uk/guideline`, `sepiq.uk/detail`, the HF Space
`sepiq-2026/SEPIQ-2026-Challenge`, and the gated
`sepiq-2026/SEPIQ-2026-training-data` repo). No deployed artifact
(`src/her2_numbering.py`, `data/reference/her2_residue_prior.parquet`,
`submissions/latest.csv`, frozen `splits.parquet`/`labels.parquet`) is
touched by this document or by anything run while writing it.

Track A: 1 September – 31 October 2026 (open). Blind set is now **3**
clones — ONU11, ONU13, ONU23 (ONU24 and ONU429 withdrawn, "problems with
the wet experiment").

---

## 1. 5F7L worked-example reproduction (the gate)

**Bottom line: mechanically reproduced exactly; conceptually it is a
generic tool demonstration, not a HER2 example — and a direct empirical
comparison on our own two HER2 co-structures finds the discrepancy already
absorbed by the deployed pipeline, with one weak exception.**

### 1.1 What 5F7L actually is

PDB 5F7L is **not a HER2 structure**. RCSB: *"Blood group antigen binding
adhesin BabA of Helicobacter pylori strain 17875 in complex with Nanobody
Nb-ER14."* The organizers' "5F7L worked example" is a generic illustration
of the ground-truth-construction *mechanics* (any antigen-chain-A /
VHH-chain-B complex), not a HER2-specific check. This narrows what Task 0
can gate: it verifies **tool correctness and procedure understanding**, not
whether our HER2-specific footprints match the official definition on HER2
itself — for that, section 1.3 runs the real comparison on 1N8Z/1S78.

### 1.2 Exact reproduction

Installed Voronota-LT (prebuilt Cosmopolitan binary,
`kliment-olechnovic/voronota` release v1.29.4816 /
`cosmopolitan_voronota-lt_v1.1.497.exe`, runs natively on Windows — no WSL
needed for this tool). Downloaded `5F7L-assembly1.cif` from RCSB. Ran the
organizers' exact published command:

```
voronota-lt --input ./5F7L-assembly1.cif \
  --restrict-contacts '[-a1 [-chain A] -a2 [-chain B]]' \
  --write-sites-residue-level-to-file ./sites-residue-level.tsv
```

Output matches the guideline's stated example **exactly**: residue A102
(TYR) area = `26.2887` (guideline: `26.2887`); residue B1 (GLN) area =
`97.4462` (guideline: `97.4462`). Full table: 29 chain-A residues + 28
chain-B residues = 57 residue-level sites, `log_total_contacts_area =
929.651`. Confirms: (a) the tool installs and runs correctly, (b) our
reading of `--restrict-contacts` syntax, chain assignment, and the
`--write-sites-residue-level-to-file` output schema (`ID_chain, ID_rnum,
ID_rname, area, arc_length, distance, count`) is correct, (c) **the ground
truth explicitly includes both chains** — chain A (antigen/epitope) *and*
chain B (VHH/paratope) both get real nonzero-area rows. This is the
resolution of the previously-open G7 question ("is scored output
epitope-only or epitope+paratope") — **it is both**, at least in the
worked-example procedure. See section 4 (format) for what this means for
our submission.

Residue numbering in the worked example is **whatever the input structure
file's native chain numbering is** (5F7L's own PDB numbering) — this is
just how Voronota-LT reports its input, not a numbering *policy*. The
actual numbering policy for our submission (P04626 full-length for chain
A, sequential for chain B) is stated separately on `sepiq.uk/detail` and
is unaffected by which numbering happens to appear in this illustrative
example. No conflict between the two.

### 1.3 Real comparison: our contact definition vs. Voronota-LT, on 1N8Z/1S78

Ran the same Voronota-LT binary against our own cached HER2 co-structures
(`data/reference/pdb/1N8Z.pdb`, `1S78.pdb`), with the exact chain groupings
`src/priors.py` uses (1N8Z: HER2 chain C vs. Fab A+B; 1S78: HER2 chain A vs.
Fab C+D, second copy chain B vs. Fab E+F), then diffed the resulting
HER2-side residue sets against `src.priors.compute_contact_residues()`
(our binary ≤4.5 Å heavy-atom cutoff), both in the PDB's native
mature/author numbering so they're directly comparable.

| Structure | Voronota-LT residues | Ours (4.5 Å cutoff) | Ours ⊆ theirs? | Recall |
|---|---|---|---|---|
| 1N8Z chain C | 23 | 19 | Yes, exactly | 82.6% |
| 1S78 chain A∪B | 35 | 27 | Yes, exactly | 77.1% |

**Ours is a strict subset in both structures — zero false positives, only
false negatives.** This is the expected direction: a fixed-radius
point-distance cutoff is a cruder, more conservative interface definition
than an area-based Voronoi tessellation, which can register a nonzero
contact facet between residues whose closest heavy atoms sit slightly
beyond 4.5 Å (curvature of the tessellation cells at the solvent-exposed
fringe of an interface). The missed residues in both cases are exactly
this: fringe residues immediately adjacent (in 3-D) to core contacts, not
scattered false negatives elsewhere on the surface.

<p align="center">
  <img src="final_readiness/figures/contact_definition_structural_render.png" alt="1N8Z HER2 receptor colored by our binary 4.5A contact cutoff (left) vs. the official Voronota-LT area-weighted contact definition (right), Trastuzumab arm" width="720">
</p>

Visualized directly on the real 1N8Z structure (`src/readiness_
structural_figure.py`, same dark-theme dual-panel style as the existing
Phase 7/10/12 structural renders): the blue (ours) and orange (official)
patches occupy the same location, and the orange patch is visibly a
slightly larger footprint around the same core — exactly the subset
relationship the table above states numerically, not scattered elsewhere
on the receptor.

**Does this affect any conclusion already drawn?** Checked whether the
missed residues are already covered by the pipeline's actual deployed
feature — the 6-8 Å spatially-dilated footprint (`dilate_footprint()`),
not the raw binary contact flag:

- 1N8Z voronota-only residues {532, 540, 575, 601}: dilated weights
  `0.097, 0.775, 1.0, 1.0`.
- 1S78 voronota-only residues {235, 244, 247, 249, 266, 284, 312, 316}:
  dilated weights all `≥ 0.98` (seven exactly `1.0`, one `0.98`).

**11 of the 12 total missed residues across both structures already carry
dilated-footprint weight ≥ 0.77 in the deployed pipeline; 10 of 12 are
exactly 1.0.** Only residue 532 (1N8Z, weight 0.097) is a near-total miss.
The raw `trastuzumab_contact`/`pertuzumab_contact` boolean columns
undercount the true interface by ~17–23%, but the **continuous footprint
that actually feeds the composite prior, Phase 7 docking restraints, and
every downstream conclusion is not meaningfully affected** — it already
recovers the official interface almost completely by construction (the
dilation was designed as a safety margin against exactly this kind of
cutoff-definition sensitivity, and empirically it does the job).

**One real, unaddressed gap:** the official ground truth is *area-weighted*
(residue weight = tessellation contact area, used in the "weighted PR-AUC"
scoring variant to reward correctly ranking large-interface residues over
small fringe ones). Our dilated footprint is a *proximity*-weighted
feature (uniform 1.0 inside 6 Å, linear taper to 8 Å) — it has no signal
that distinguishes a large-true-area core residue from a small-true-area
one once both are within the inner radius. This doesn't invalidate any
past internal comparison (all of Phase 7/8B/9's validation used the same
proximity-weighted feature consistently across every method compared), but
it is a real, uncorrected mismatch with the *area-weighted* half of the
official metric specifically. Flagged as a known limitation, not fixed
here (no-training-or-fitting constraint on this audit).

### 1.4 Which internal conclusions are affected

**None materially.** Phase 7's docking-vs-blind thesis test, Prior v1's
selection over the ablation variants, and the ONU domain-inference
groundwork (Phase 8B) all built on the dilated footprint, which section
1.3 shows tracks the official Voronota-LT interface closely. The
area-weighting gap (section 1.3, final paragraph) is a genuine, novel
finding — not previously known, since Voronota-LT had never been used in
this project before this audit — but it is a *forward-looking* modeling
nuance (relevant to squeezing out the weighted-PR-AUC variant specifically)
rather than a correction to anything already concluded.

---

## 2. IE-score log-base correction: impact audit

**Bottom line: confirmed real correction, but the numeric values were
never regenerated and nothing downstream needs to change — the
description text was simply wrong, not the numbers.**

### 2.1 The correction is real

Our hash-pinned local snapshot of the organizers' dataset card
(`data/raw/README.md`, sha256 recorded in
`data/reference/raw_manifest.yaml`, downloaded 2026-07-24 at dataset
commit `9ab83abe...`) states, verbatim: *"a chi-square test is performed on
the change in abundance ratio before and after panning for each VHH
clone. **The natural logarithm of the p-value is then calculated.**"*
`docs/data_inventory.md` correctly transcribed this — it is not a
misreading on our end.

The current, live dataset card (fetched today) instead states: *"The
common logarithm of the p-value is then calculated"* — i.e. log10. This is
a real, confirmed change in the organizers' description between our
snapshot and now.

### 2.2 But the numbers were not regenerated — only the description was fixed

Fetched the current dataset card's full label-assignment threshold table
and compared it word-for-word against our cached copy. **Identical**:
positive threshold `1.3`, negative threshold `-1.3`, adjusted negative
threshold `-3`, difference threshold `2` — unchanged in every digit.

This is the decisive evidence. If the organizers had actually regenerated
the IE-score *values* under a new log base, every one of these
significance thresholds would have needed rescaling by the ~2.303
(`ln(10)`) factor to keep the same label semantics — a threshold
calibrated for natural-log p-values does not mean the same thing once the
values it's compared against are suddenly ~2.3x smaller in magnitude. They
left the thresholds untouched. The only defensible reading: **the CSV's
numeric IE-score columns were always log10; "natural logarithm" was a
wording error in the original dataset card, now corrected — the numbers
underneath never moved.**

Corroborating arithmetic: `1.3 ≈ -log10(0.05)` (the standard p<0.05
significance level expressed in -log10 units) — not `-ln(0.05) ≈ 2.996`.
The dataset's own primary threshold has always been dimensionally
consistent with log10, even while the surrounding prose called it natural
log.

### 2.3 What our pipeline actually does with these numbers

`src/labels.py` **never recomputes the p-value-to-IE-score transform
itself** — it only reads the organizers' already-computed `Marin-*`
columns and subtracts two of them: `diff_c = IE(c) - IE(HER2_BASELINE_COL)`
(`compute_baseline_differenced()`). A difference of two values on any
fixed, consistent scale preserves both rank order and sign regardless of
what log base produced them, so this operation was never exposed to the
log-base question in the first place — confirmed, not merely assumed, by
reading the code (it contains no `log()`/`ln()`/`log10()` call anywhere).

The one place an **absolute, non-rank-based magnitude** is used:
`PRINCIPLED_CUTOFF = 1.3` (`src/labels.py:318`), reused verbatim from the
dataset's own stated significance threshold (see 2.1's docstring: *"Reused
from the dataset's own established label-assignment significance
thresholds... not a rigorously re-derived threshold"*). Since section 2.2
established that threshold's numeric value and scale never changed, this
constant needs no adjustment.

### 2.4 Where the binary cutoff is actually consumed (a related, separate finding)

Traced every consumer of `binary_<competitor>` (the cutoff-derived label)
to gauge how much would ride on this if the threshold *had* been wrong:

- **`src/bin_classifier.py:172-176` trains directly on `binary_<competitor>`**
  as its target `y` — this is the classifier that produces the deployed
  Track A submission. This directly **contradicts** `src/labels.py`'s own
  docstring claim that the binary label is "never trained on directly, per
  the ranked recommendation... carried for reporting only." That comment
  is stale relative to what `bin_classifier.py` actually does. Not a
  log-base issue, but a real documentation/code mismatch surfaced while
  tracing this audit — worth a follow-up correction to the comment (not
  done here, per the no-modification constraint on this audit).
- `src/structure/fold.py:102-103` and `src/structure/dock.py:506-507` use
  `binary_Trastuzumab`/`binary_Pertuzumab` to select which held-out clones
  are "confidently Trastuzumab-only" vs "confidently Pertuzumab-only" for
  Phase 7's structural docking validation cohort.

Both of these matter in principle — if the +/-1.3 cutoff had been
miscalibrated by a factor of ~2.303, the actual training labels feeding
the deployed classifier and the Phase 7 validation-clone selection would
both have been drawn from the wrong population near the boundary. Section
2.2's finding (the cutoff was never wrong) means neither is actually
affected — but this is exactly the kind of thing the task asked to
*confirm, not assume*, and it would not have been safe to assume without
tracing it.

### 2.5 Residual unknown

This conclusion rests on the organizers not having made a *silent,
inconsistent* update — regenerating the CSV's values while, by oversight,
leaving the threshold table stale. I cannot fully rule this out without
re-downloading the current gated CSV (no `HF_TOKEN` available in this
session/environment — see section 4 for the same blocker affecting the
official submission templates). If/when token access is available, the
cheap confirming check is: pull one clone's `Marin-*` columns (e.g. ONU11)
fresh and diff against the cached 2026-07-24 snapshot; identical values
closes this out completely. Recommended as a fast follow-up, not treated
as blocking here given how strong the indirect evidence already is.

---

## 3. ONU11/13/23 evidence-based domain inference

**Headline: ONU23 shows the clearest evidence of being a Domain I/III
binder (fails to compete with both structurally-covered competitors);
ONU11 is genuinely low-confidence for an independent, non-speculative
reason (flagged `noise` by the organizers' own labeling algorithm, not
just by our internal uncertainty heuristic); ONU13 has an unusually clean
Domain IV signal.**

Blind set confirmed current per the live HF Space: **ONU11, ONU13, ONU23**
only (`ONU24`, `ONU429` withdrawn — *"problems with the wet experiment"*).
All three are present in the cached raw corpus
(`data/raw/AVIDa-hHER2.csv`, sha256-pinned).

### 3.1 Base rate: VHHs skew toward Domain I/III more than therapeutic mAbs do

Before looking at any per-clone evidence: this project's own Phase 7
external validation already established, on 3 *real, solved* anti-HER2
VHH structures (independent of the training corpus), that **2 of 3
(27A05, 29E09) bind Domain I/III** — the domains our composite prior has
no structural coverage for, because it was built from two *therapeutic
antibody* co-structures (1N8Z/Trastuzumab -> Domain IV, 1S78/Pertuzumab ->
Domain II) whose epitope choice reflects antibody-discovery history, not
VHH epitope preference (`reports/phase7_external/README.md`). So the
uninformed prior for any blind VHH clone already leans towards Domain
I/III, before any assay evidence is considered — ONU13's clean Domain IV
signal (3.3, below) is the case that goes *against* the base rate, not the
other two.

### 3.2 Per-clone competition-assay evidence

Pulled the frozen `binary_<competitor>`/`diff_<competitor>` columns from
`data/processed/labels.parquet` for ONU13/ONU23, and (since ONU11 has no
row there — see 3.3) computed the same baseline-differencing formula
(`src/labels.py: diff_c = IE(c) - IE(HER2_BASELINE_COL)`) by hand from
ONU11's raw per-condition columns, read-only, no file written.

| target | vs. Trastuzumab (Domain IV) | vs. Pertuzumab (Domain II) | vs. RabMAb (domain unknown) |
|---|---|---|---|
| ONU13 | **Competes** (diff = +17.9, `binary=1`) | Does not compete (diff = -121.5, `binary=0`) | Competes (diff = +6.5, `binary=1`) |
| ONU23 | Does not compete (diff = -7.8, `binary=0`) | Does not compete (diff = -54.0, `binary=0`) | Competes (diff = +6.5, `binary=1`) |
| ONU11 | Does not compete (mean diff over 6 sub-conditions = -36.1, **all 6 individually negative**, range -9.4 to -112.9) | Does not compete (mean diff over 2 sub-conditions = -63.0, **both individually strongly negative**) | Weak/inconsistent (37 C sub-condition -0.9; 4 C sub-condition +10.8 — disagree in direction) |

(Sign convention: `diff > 0` = arm scored higher than baseline = less
enrichment under the block = plausibly competes/blocked;
`src/labels.py`'s documented convention.)

**ONU13**: an unusually clean signal. Competes strongly and consistently
with Trastuzumab, clearly does not compete with Pertuzumab. This is a
textbook Domain IV profile matching 1N8Z's known epitope — high
confidence, and (per 3.1) the one clone going *against* the VHH base rate.

**ONU23**: does not compete with *either* structurally-localized
competitor, but does compete with RabMAb — whose epitope is completely
unlocalized in this project (no co-structure exists;
`reports/phase4/rabmab_verdict.md` explicitly notes RabMAb's mechanism
"may be more diffuse... rather than a tight epitope"). This is the
evidence-based answer to the question the task asked: **a real signal that
ONU23 sits outside Domain II/IV**, consistent with (not proof of, since
RabMAb's mechanism itself is undetermined) Domain I or III — exactly where
3.1's base rate already points and exactly where the composite prior has
no real structural information.

**ONU11**: same qualitative pattern as ONU23 (rules out both covered
domains) but the individual replicate values are far larger in magnitude
than ONU13/ONU23's (tens to over a hundred, vs. single/low-double digits)
and the RabMAb signal *disagrees in sign* between its two replicate
conditions — a red flag for a noisy or non-specific measurement, not a
clean domain call. See 3.3 for the more fundamental reason to discount
this clone's assay evidence specifically.

### 3.3 ONU11 is flagged `noise` by the organizers' own algorithm — independent of any uncertainty heuristic

ONU11's row in the raw corpus carries `label = noise`, `binary_label =
NaN` — the organizers' own label-assignment algorithm (section 2.1's
table, condition 2: background IE-score <= -3) excludes it, because its
`background_IE_score = -11.38` is itself extreme. **This is why ONU11 has
no row at all in `data/processed/labels.parquet` or `data/processed/
splits.parquet`** (confirmed by direct lookup) — it never passed this
project's own G3 usable-label filter either, consistent with
`docs/gates.md`'s G6 finding (already on record) that ONU11 is "labeled
`noise`, not a binder."

The likely mechanism: ONU11's *unblocked* Her2 baseline arm
(`Marin-Her2_37C-1st-B = -9.32`) is already deeply negative — i.e. this
clone shows strong enrichment even with no competitor present, and its
negative-control background shows the same pattern. That is more
consistent with a highly-abundant, non-specifically-"sticky"/promiscuous
clone (`total = 7,058` reads, among the higher read counts in this
3-clone set) than with a clean, specifically-localized epitope signal —
exactly the failure mode the organizers' own noise flag exists to catch.
This does not mean ONU11 doesn't bind HER2 (it may well; "noise" describes
assay-signal quality, not binding status), but it does mean **any
domain-inference read on its competition pattern deserves less weight than
ONU13/ONU23's**, independent of and in addition to Phase 8B's uncertainty
finding below.

### 3.4 Cross-reference: Phase 8B's route-disagreement confidence ranking

`reports/phase8b/README.md`'s per-target ranking (n=8 cohort at the time,
including the now-withdrawn ONU24/429 — the per-target scores themselves
don't depend on which other targets are in the cohort, only the
HEDGE/TRUST median-split cutoff would shift slightly if recomputed on the
current 3-clone set, not done here per the no-retraining constraint):

| rank (of 8) | target | route_disagreement_score | decision |
|---:|---|---:|---|
| 2 | ONU23 | 0.2682 | TRUST |
| 4 | ONU13 | 0.2849 (borderline — within 0.0007 of the two known out-of-coverage cases) | TRUST |
| 7 | ONU11 | 0.2878 | **HEDGE** |

**ONU11 was indeed among the least confident** (rank 7/8), corroborating
3.3 from a completely independent signal (structural-route disagreement,
not assay-label quality) — two unrelated lines of evidence converge on
the same clone.

**A genuine tension worth stating plainly, not smoothing over:** Phase 8B
ranks ONU23 as *confident/TRUST* (low route disagreement — the three
structural routes agree), which superficially reads as "well-covered,"
while 3.2's direct assay evidence points the other way (fails to compete
with both covered-domain competitors). These are not actually
contradictory once Phase 8B's own documented honest limit is applied: its
README states plainly that low disagreement is equally consistent with
"routes agree because they're both genuinely informed" *or* "routes agree
because they degenerate to the same uninformative background prior when
none of them has real signal" — and its own hedge-counterfactual section
found composite_prior and bin_to_footprint were "already nearly identical"
on both known out-of-coverage real cases. Route disagreement is a
structural-*route*-agreement signal, not a domain-identity signal; the
assay evidence in 3.2 is closer to ground truth (it is actual competition
data on the actual clone) and should be weighted more heavily for the
specific question this task asks. ONU13's case shows the same pattern in
reverse: Phase 8B ranked it as a borderline/weak TRUST (essentially tied
with the two known out-of-coverage real cases), while the direct assay
evidence in 3.2 is unambiguous — this is a place where the direct
biological evidence resolves an otherwise-marginal structural-uncertainty
call.

### 3.5 Bottom line for hedging

- **ONU23**: real evidence for Domain I/III. This is the target where a
  broader-spread / hedged submission variant (section 5) protects the
  macro-average most.
- **ONU11**: doubly low-confidence (organizer noise flag + Phase 8B route
  disagreement) — hedge here too, but for data-quality reasons more than a
  specific domain call; the assay pattern is directionally similar to
  ONU23's but should not be trusted to the same degree.
- **ONU13**: the one target with a clean, high-confidence, covered-domain
  (IV) signal — the composite prior's actual structural strength applies
  here without reservation.

---

## 4. Submission-format validation against the official ONU templates

**Headline: this is a live, structural format blocker — not a numbering
nuance.** Our current deployed submission (`submissions/latest.csv`) uses
a different column schema entirely, is a single combined file rather than
per-clone files, and covers only one of (very possibly) two required
chains. One item — the exact row set/ordering inside the real template
files — could not be verified: `sepiq-2026/SEPIQ-2026-training-data` is a
gated HF dataset and no `HF_TOKEN` is available in this environment (the
dataset-server public preview API also returns "not accessible without
authentication" for this repo — confirmed, not assumed). Everything else
below is verified against the organizers' own public pages
(`sepiq.uk/detail`, `sepiq.uk/guideline`, the HF Space's `app.py`), not
guessed.

### 4.1 Checklist

| Item | Required (organizer) | Ours | Status |
|---|---|---|---|
| File naming | Per-clone: `prediction_template_ONU11/13/23.csv` | One combined `submissions/latest.csv` | **BLOCKED — needs a split-per-clone rewrite** |
| Columns | `chain, seqNum, resName, prediction` | `vhh_id, residue_index, epitope_prob` | **BLOCKED — schema mismatch, needs a rename/restructure**, not just a values change |
| HER2 (chain A) numbering | P04626 full-length, signal peptide included, His-tag excluded | `src/her2_numbering.py`: `P04626_full_length`, range 1-624 (His-tag excluded) | **PASSES**, no change needed (G2b was already closed correctly against this exact rule) |
| VHH (chain B) numbering | Sequential (organizer, verbatim: *"we are not adopting the Kabat, Chothia, or IMGT schemes"*) | `src/numbering.py` is IMGT-only; no VHH-side predictions exist in the current submission at all | **LIVE BLOCKER** — see 4.2 |
| Is chain B scored at all? | Section 1.2's 5F7L worked example gives chain B (VHH, "paratope") real nonzero-area ground-truth rows alongside chain A — strong evidence both chains are scored | Not produced | **Very likely yes — needs building, not just remapping** (see 4.2) |
| Row set / ordering | "submit using the row set exactly as given" (organizer email, per task brief) — presumably the template enumerates the exact rows to fill in | Unknown whether our residue range covers the same set | **UNVERIFIED — gated file, no token** (see 4.3) |
| Omitted rows | Assumed prediction = 0 | N/A (we currently emit a value for every HER2 residue) | Compatible in principle; moot until the row set is confirmed |
| Prediction range | `[0, 1]` | `epitope_prob` already validated in `[0, 1]` (`python -m src.submit --validate`) | **PASSES** on values; just needs the column renamed |
| dtype/schema | CSV, presumably string chain / int seqNum / string resName / float prediction | Matches informally (string/int/float) | Likely fine once columns are renamed |

### 4.2 The VHH-numbering / chain-B-scope blocker, concretely

Two separable problems, not one:

1. **Numbering convention.** `src/numbering.py` is IMGT-only by design (its
   own module docstring: this is the VHH-side numbering module, ANARCI/
   IMGT, and — correctly — never touches `her2_numbering.py`). The
   organizers want **sequential** numbering for chain B this season,
   explicitly *not* IMGT. This is a new, disjoint numbering scheme this
   project has never produced; IMGT numbering is not a superset or
   trivial remap of sequential numbering (IMGT has gaps at every framework/
   CDR boundary — see `src/numbering.py`'s own `REGIONS` table — so
   `imgt_number != sequence_position`). A sequential-numbering emitter
   would be simple to write (it's just 1-indexed position in whichever
   sequence is authoritative — see the open question below) but does not
   exist yet and touches no currently-deployed file.
2. **Scope.** The deployed submission (`submissions/latest.csv`,
   `src/submit.py`) only ever predicts HER2 (chain A) residues — there is
   no VHH-side (paratope, chain B) prediction anywhere in this pipeline.
   Section 1.2's exact reproduction of the organizers' own worked example
   shows their ground truth explicitly scores both chains (a real,
   nonzero-area chain-B row, `B1 GLN`, right alongside the chain-A rows).
   If the real ONU11/13/23 templates likewise carry chain-B rows (very
   likely, but only the actual template file — gated, see 4.3 — can
   confirm this with certainty), **omitting chain B entirely does not
   default to "0 for every omitted row" being a harmless conservative
   choice — it forfeits the entire paratope side of the PR-AUC score**,
   which this project's per-target macro-average weighting (section 5)
   would then average in as a near-zero score for that whole half of each
   target. This is a bigger risk than a numbering remap: it is a missing
   capability, not a wrong convention.

**Open question a template would resolve and code alone cannot:**
sequential numbering over *which* sequence — the raw AVIDa-hHER2 sequence
as stored (includes a leading Met and a C-terminal `HHHHHH` His-tag; e.g.
ONU11 raw length 127, ending `...GQGTQVTVSSHHHHHH`) or this project's own
tail-stripped VHH sequence (`src.clustering.load_labeled_sequences_
stripped()`, the convention this pipeline already uses everywhere else,
including for ANARCI numbering)? Getting this wrong by even the His-tag's
6 residues would misalign every chain-B row. Not guessed at here —
flagged as needing the real template (or an explicit organizer statement)
to resolve.

### 4.3 What remains blocked, and why

The one item this audit could not close: whether our (currently
nonexistent) chain-A/chain-B row sets would match the template's exact row
set and ordering, because `sepiq-2026/SEPIQ-2026-training-data` requires
an approved, authenticated HF account and no `HF_TOKEN` is configured in
this session/environment. Confirmed genuinely blocked, not just
unattempted: direct `raw/main/README.md` fetch returns HTTP 401, and the
public `datasets-server.huggingface.co` preview API returns "not
accessible without authentication" for this specific repo. This audit did
not attempt to locate or use any locally-cached credential for this (out
of scope for a read-only audit); if the user has HF access to this
dataset, providing a token (or downloading the three
`prediction_template_ONU*.csv` files directly) would let a follow-up
session close out 4.1's one remaining "UNVERIFIED" row and resolve 4.2's
open sequence-basis question definitively.

---

## 5. Multiple-submission strategy (5 slots, validated methods only)

No training or fitting below — every variant is an already-built,
already-checked route (`src/priors.py` composite prior, `src/bin_
classifier.py`, `src/structure/dock.py`'s two docking arms, `src/
uncertainty.py`'s hedge routing, `src/fusion.py`'s reasoned fusion,
`src/submit.py`'s spread-discipline clip/flatten), reused as-is or
re-routed with a different already-computed input. The camelid-enhanced
prior is excluded per instruction (Phase 11 underpowered, Phase 13 NO-GO
on Prior v2 — spending a slot on a method this project's own validation
rejected would be wrong).

### 5.1 A finding that reshapes the plan: the deployed hedge routing looks backwards on real evidence

Before proposing variants, a discrepancy this audit surfaced needs to be
on the table, because it changes which targets *should* be hedged.
`submissions/latest.csv` was built by `reports/phase9/task2_routing.md`'s
rule (0%/10.5% top-19-residue-overlap between `docking_A8_unrestrained`
and the prior/classifier routes): **ONU13 = HEDGE, ONU11 = TRUST, ONU23 =
TRUST** ("Among the blind targets, ONU13 and ONU429 also hedge; ONU24,
ONU11, and ONU23 trust" — that file's own words). A separate, later
analysis in `reports/phase8b/README.md` (the continuous
`route_disagreement_score`, median-split) gives a *different* call: ONU13
= TRUST (rank 4, borderline), ONU11 = **HEDGE** (rank 7), ONU23 = TRUST
(rank 2). The two already-built hedge triggers disagree with each other on
ONU11, and this audit's own section 3 (direct competition-assay evidence,
gathered fresh, not reused from either prior document) points a third way:
**ONU13 has the cleanest evidence of being in-coverage (Domain IV) and
arguably deserves the least hedging of the three, while ONU11 and ONU23
both show direct evidence of failing to compete with either covered-domain
antibody** — the opposite of what's currently deployed for ONU13. Flagged
here as a real, previously-undocumented inconsistency between two of this
project's own prior analyses, not resolved by picking a winner
unilaterally — it becomes variant 3 below rather than a silent fix to the
deployed file (this audit does not modify `submissions/latest.csv`).

### 5.2 The five variants

| # | Variant | Construction (all already-built pieces) | What it protects against |
|---|---|---|---|
| 1 | **Deployed Composite Prior v1 (as-is)** | `composite_prior`, routed through Phase 9's top-19-overlap hedge (flattens ONU13 only) + `[0.01,0.95]` clip | The empirically strongest single route on every real HER2 case tested (Phase 9 Task 0: mean PR-AUC 0.0686, never beaten on any of 27A05/47D05/29E09 individually) — the safe default if none of this audit's new findings should move anything |
| 2 | **Uncertainty-hedged v1 (Phase 8B route-disagreement routing)** | Same `composite_prior`, same flattening mechanism, but hedge trigger = the continuous `route_disagreement_score` median split instead of the top-19-overlap binary — flattens **ONU11** instead of ONU13 | The possibility that the *later*, more refined continuous signal (used in the Phase 8B README, not yet fed back into the deployed submission) is the more trustworthy trigger than the cruder binary one Phase 9 actually shipped with |
| 3 | **Evidence-corrected hedge (this audit's section 3 finding)** | Same prior, same flattening mechanism, hedge trigger = section 3's direct competition-assay evidence — flattens **ONU11 and ONU23** (both fail to compete with either covered-domain antibody), leaves **ONU13 fully sharp** (clean Domain IV signal) | The specific, evidence-based finding in this audit that neither existing structural-route heuristic agrees with the direct assay data — this is the variant most tailored to what is actually known about these 3 specific clones, not a generic structural-coverage proxy |
| 4 | **Fully sharp, no hedging (Phase 9's "A2" config)** | `composite_prior` alone, `[0.01,0.95]` clip, **no** flattening pass on any target | The possibility that all three hedge triggers (top-19-overlap, route-disagreement, and this audit's assay-based one) are each too noisy at n=3 to trust, and the single most robust move is the route that "is never beaten on any single [real] case," left at its natural shape everywhere |
| 5 | **Phase 9 reasoned fusion** | `src/fusion.py`: `0.20*bin_to_footprint + 0.30*docking_A9 + 0.50*composite_prior`, weights set by reasoning before checking (not fit) | The chance that this project's n=3 internal check (which found fusion loses on all 3 real cases, mean 0.0496 vs 0.0686) was itself an unrepresentative sample — the task's own framing (scores don't release until after ranking) means a documented internal loss at n=3 is evidence, not proof, and fusion is the only variant that brings independent docking-derived structural evidence into the score at all |

### 5.3 Why this set, not a plain "sharp vs. broad" pair

The requested "sharper vs. broader spread pair" is really two different
axes of uncertainty once section 5.1's finding is on the table: *which
targets* should be hedged (variants 1 vs. 2 vs. 3 disagree on this, using
three different already-computed signals) and *whether hedging helps at
all* (variant 4 removes it entirely; Phase 8B's own hedge-counterfactual
already found ~0 net PR-AUC change from hedging on the 3 known real
cases). Variant 5 is the one genuinely orthogonal axis (does bringing in
independent docking evidence help, regardless of hedging). Five slots
spanning "which trigger," "no trigger," and "different evidence source
entirely" covers more real approach-uncertainty than a single
sharp/broad intensity dial on one fixed target-hedge choice would.

### 5.4 Weighted-PR-AUC exposure (uniform across all 5)

Section 1.3's finding — the deployed footprint is proximity-weighted, not
true-area-weighted — applies identically to every variant above (they all
build on the same `composite_prior` or a linear combination of routes that
each share this limitation). No variant differentially benefits or
suffers on the area-weighted half of the metric relative to the others;
this is a shared limitation across the whole slate, not a reason to
prefer one variant over another this round.

---

## 6. Remaining unknowns awaiting organizer clarification (or gated access)

1. **Exact template row set/ordering** (section 4.3) — blocked on
   `HF_TOKEN` access to the gated `sepiq-2026/SEPIQ-2026-training-data`
   repo. Everything else about the format was confirmed from public pages;
   this one item needs the actual `prediction_template_ONU*.csv` files.
2. **Sequence basis for VHH sequential numbering** (section 4.2) — raw
   AVIDa-hHER2 sequence (with leading Met and C-terminal `HHHHHH`) or this
   project's tail-stripped sequence? A 6-residue misalignment either way
   would silently corrupt every chain-B row. Resolvable from the same
   template files as item 1, or a direct organizer confirmation.
3. **Whether chain B (VHH/paratope) is actually scored for Track A**
   — section 1.2's worked example strongly suggests yes (real nonzero
   chain-B ground-truth rows), but this was demonstrated on a non-HER2
   toy example, not confirmed against the real ONU11/13/23 templates
   directly. High-confidence inference, not a confirmed fact.
4. **Whether the raw CSV's actual IE-score values were ever regenerated**
   alongside the log-base description fix (section 2.5) — indirect
   evidence (unchanged significance thresholds) says no; a direct
   before/after value diff on one clone would close this with certainty,
   and needs the same gated access as items 1-2.
5. **Which hedge-routing signal is right for ONU11/13/23** (section 5.1)
   — this project now has three different, mutually disagreeing answers
   (Phase 9's deployed top-19-overlap trigger, Phase 8B's later
   route-disagreement median split, and this audit's direct assay
   evidence). Not an organizer question — an internal one this audit
   surfaced but deliberately did not resolve unilaterally (see 5.2's
   variant 3 for the assay-evidence-driven option; the deployed file is
   unchanged).
6. **Exact ranking/statistical-testing procedure** — the guideline states
   this explicitly: *"Exact ranking rules and tie-breaking/statistical
   testing procedures are still being finalized."* Nothing to audit yet;
   flagged so it isn't mistaken for an oversight.
7. **`src/labels.py`'s stale docstring** (section 2.4) — claims the binary
   competition label is "never trained on directly," which
   `src/bin_classifier.py` contradicts. A documentation fix, not a
   behavior change; not applied here per this audit's read-only scope.

## Invariants confirmed

- `git diff` against the pre-audit commit for every named deployed
  artifact (`src/her2_numbering.py`, `src/priors.py`,
  `submissions/latest.csv`, `data/processed/splits.parquet`,
  `data/processed/labels.parquet`,
  `data/reference/her2_residue_prior.parquet`) is **empty** — nothing
  deployed was modified, trained, fit, or regenerated by this audit.
- `pytest -q`: **43/43 passed**.
- All external tool use (Voronota-LT, RCSB/HF/sepiq.uk fetches) was
  read-only, run against scratch copies outside the repository, and did
  not require or use any repository or account credential beyond public
  HTTP access.
