# Gates

Answered 2026-07-25 against: the SEPIQ 2026 training data release
(`sepiq-2026/SEPIQ-2026-training-data`, commit `9ab83abe...`), its
`README.md` dataset card, and the public SEPIQ 2026 Challenge HuggingFace
Space (`sepiq-2026/SEPIQ-2026-Challenge`, `app.py` as of the same date). See
`docs/data_inventory.md` for the underlying column-level evidence and
`docs/g3_verdict.md` for the G3 headline count. **G4 updated 2026-07-26**
(Phase 0D: assay decoding, sign convention, redundancy analysis) — see
`docs/assay_dictionary.md` and `docs/supervision_strategy.md`. **G2b
CLOSED 2026-08-16** (organizer email: official HER2 construct and
numbering) — see `reports/g2b_closure.md`. **G10 strengthened 2026-08-17**
(Phase 10, Task 10.4: read the AVIDa-hIL6 paper directly for immunogen
construct precedent) — see `reports/phase10_domain_coverage/README.md`.

The challenge platform itself states repeatedly that submission formats,
rules, and timeline are still being finalized ("Platform status: The SEPIQ
2026 challenge page is being prepared for launch... Submissions are not
open yet."). Several gates are genuinely BLOCKED for that reason, not
because I failed to find the answer — there is no answer published yet.

---

## G1 — Is the HER2 antigen structure provided or predicted?

**CLOSED (not provided as training data).**

The training release is tabular sequence data only (`AVIDa-hHER2.csv`) —
no PDB, mmCIF, or Cryo-EM file ships with it. The Space's "Data" tab lists
planned resources explicitly: HER2 VHH sequences (uploaded), binder/non-binder
labels (uploaded), read-level NGS data (under discussion), **Cryo-EM ground
truth (private during challenge)**, submission templates (to be added).
There is no line for "HER2 antigen structure" at all.

**Consequence:** the roadmap's Phase 0A plan to pull public HER2 ECD
structures (1N8Z, 1S78) and compute contact sets ourselves stands as
originally planned — nothing is provided, nothing changes. The blind
evaluation Cryo-EM structures are confirmed private/held-out, as expected.

---

## G2 — Exact residue numbering for the submission (signal peptide / mature / construct)

## G2b — Submission spec / example file, and its numbering convention

**CLOSED 2026-08-16.** The organizers emailed the exact HER2 antigen
construct used for the challenge: full-length UniProt P04626 numbering
(signal peptide INCLUDED), the ECD plus a C-terminal 6xHis purification
tag. The same email moved the submission deadline out 1-2 months.

**Answer:** the scored residue set is P04626 full-length residues 1-624
(624 residues; the His tag is excluded — it is a purification handle, not
HER2 sequence, and replaces rather than extends the native chain, so there
is no non-arbitrary P04626 index for it). `src/her2_numbering.py`:
`NUMBERING_SCHEME = "P04626_full_length"`, `get_residue_ids() ==
range(1, 625)`.

**The offset audit (the catastrophic-bug check this gate exists to
prevent).** 1N8Z and 1S78 — the two co-crystal structures the composite
HER2 prior is built from — both use MATURE (signal-peptide-removed) author
numbering, a verified uniform **+22 offset** from P04626 full-length (zero
mismatches across 1704 checked residue identities against a live UniProt
fetch; independently cross-validated by the pre-existing
`her2_alignment.py` finding of the same +22 for the external structure
9MTE). Before this closure, `src/priors.py` used those PDB author numbers
directly as the scored index — a silent -22 identity shift on every
structural artifact this project had built. Recomputed footprints land
correctly in Domain IV (trastuzumab, full-length 579-624) and
predominantly Domain II (pertuzumab, full-length 150-337), as required.

Full evidence trail, before/after footprint tables, the downstream
ripple through the docking/uncertainty/fusion pipeline, and a
re-verification that no Phase 7/8B/9 ground-truth conclusion changed
(one exception found and reported: a non-deployed Phase 8B routing
research finding softened from 3/3 to 2/3 correct, driven by rerunning
the stochastic docking sampler, not by the numbering fix — the actually
*deployed* routing rule is unaffected): **`reports/g2b_closure.md`**.

**What this closes:** both the "is a numbering convention published" and
the "what does it mean, exactly" halves of G2/G2b. The submission file
*format* itself (columns, delimiter, file naming beyond `residue_index`)
remains separately unpublished — see the note in `src/submit.py`'s module
docstring — but that is no longer the catastrophic-risk item; the residue
identity question is resolved.

---

## G3 — Fraction of binders carrying competition results

**CLOSED.** This is the headline gate; full counts, bias analysis, and the
go/no-go verdict are in **`docs/g3_verdict.md`**. Short version: 7,316
labeled binders total; 3,746 (51.2%) carry at least one competition-assay
value → **PROCEED SIMPLIFIED**, not the full three-tier pipeline and not a
pivot.

---

## G4 — Competitor antibodies; what "competition" means numerically

**PARTIAL, narrower now — competitors, data type, per-column mapping, AND
the sign convention are fully resolved (Phase 0D, 2026-07-26); only the
numeric compete/doesn't-compete threshold remains open, and that is
explicitly Phase 2 work.**

**Update (Phase 0D):** every one of the 26 `Marin-*` sublibrary columns now
has a DOCUMENTED competitor/target-background mapping, grounded directly in
`data/raw/README.md`'s control-group table and aggregation-rule section, and
cross-checked against a fresh unauthenticated re-fetch of the dataset card
this session (`data/reference/raw_api/dataset_card_refetch_2026-07-25.md`,
commit sha confirmed unchanged: `9ab83abe...`). Zero columns fell into an
UNVERIFIED bucket. Full table: `docs/assay_dictionary.md` §2.

**Sign convention resolved (STATED + INFERRED, `docs/assay_dictionary.md`
§2a):** the global rule — lower IE-score = more likely to bind — is STATED
verbatim in the README. The competition-arm-specific direction (a VHH that
competes with/is blocked by antibody X shows a **higher** IE-score in the
X-blocked arm relative to its matched same-phase `Her2` baseline) is
INFERRED by chaining that global rule with the README's qualitative
statement that blocked-library signals "may be reduced" for competing
binders — the README does not state this direction for the competition
arms explicitly, so it is marked INFERRED, not STATED, per this phase's own
anti-fabrication rule.

**New structural finding this phase, not previously known:** the 26 columns
split into two disjoint experimental **phases** ("1st" vs "2nd") that never
co-occur for a given condition, and this phase/cycle/temperature batch
structure explains a large share of the correlation between columns —
in some cases more than antibody identity does (e.g., `Her2_Trastuzumab_C3`
correlates more strongly with Pertuzumab, rho=0.87–0.89, than with its own
`Trastuzumab_C1`/`C2` replicates, rho≈0.51–0.54). Full correlation/PCA
analysis: `docs/assay_dictionary.md` §4; redundancy verdict: ~8–11
effective independent signals across the 26 raw columns, not 26 and not
simply 3. **Consequence for the still-open threshold decision:** Phase 2
must difference each competition column against its *matched, same-phase*
`Her2` baseline before thresholding — a naive raw-value or cross-phase
comparison would conflate batch effects with antibody-competition signal.
See `docs/supervision_strategy.md` for how this bears on the learning-target
choice.

**What was true before this phase (for context, not superseded):**

**Competitors (three, not two):**
1. **Trastuzumab** (Absolute Antibody, clone 4D5-8) — domain IV, per the
   roadmap's existing literature (PDB 1N8Z).
2. **Pertuzumab** (Selleck Chemicals, #A2008) — domain II (PDB 1S78).
3. **Anti-HER2 rabbit monoclonal antibody, "RabMAb"** (Cell Signaling,
   clone D8F12) — **not anticipated by the roadmap.** Its epitope is not
   in the existing literature list and would need a separate structural
   lookup (D8F12 co-structure or vendor epitope-mapping data) before it can
   localize a bin the way Trastuzumab/Pertuzumab do.

**Numeric type: continuous, not binary/multi-class.** Each competitor has
2–6 sublibrary IE-score columns (temperature × cycle replicates). There is
no precomputed "competes: yes/no" field. The README states competition
"may" reduce the antibody-blocked signal relative to the unblocked `Her2*`
baseline — determining an actual bin (`TRAS`/`PERT`/`RAB`/`BOTH`/`NEITHER`)
requires differencing blocked vs. baseline IE-scores per clone, which is
Phase 2 label-construction work, not this session's scope.

**Distribution shape (as requested):** plotted in
`reports/figures/g4_competition_ie_score_distribution.png` — pooled
non-null IE-scores per antibody, both corpus-wide and restricted to labeled
binders. **All three are strongly unimodal** (sharp single peak near 0,
long left tail toward the −500 clamp), not bimodal. There is **no natural
distribution-derived threshold** the way the roadmap hoped ("threshold from
the distribution's modality, not a default 0.5") — any binarization
decision in Phase 2 will have to be justified by domain reasoning (e.g., a
fixed IE-score cutoff or matched-baseline differencing), not by finding a
valley between two modes, because there isn't one.

---

## G5 — Track A scoring metric

**CLOSED (with one caveat: the Space says "planned").** *"Track A is
treated as a residue-level / contact prediction task... the primary metric
is planned to be area under the precision–recall curve (PR AUC)."*
Rank-based, not threshold-based. Per the roadmap's own framing: **AUC-family
metrics reward rank order only, so calibration is not worth investing days
in for Track A** — spend that effort on discrimination (feature/model
quality) instead. Track B (secondary) is CAPRI-style: DockQ, L-RMSD,
i-RMSDbb, fnat.

The word "planned" appears in the source; treat this as very likely but not
contractually final until the Evaluation tab drops its "still being
finalized" caveat.

---

## G6 — Are the blind targets guaranteed binders?

**CLOSED — no, empirically.** The Space's Tracks tab lists **five** named
"challenge clone sequences" (`ONU11`, `ONU13`, `ONU23`, `ONU24`, `ONU429`)
— **not seven**, contradicting the roadmap's "7 scored targets" assumption
throughout. All five exist in the training CSV (looked up directly, not
guessed). Their labels:

| Clone | `label` | `binary_label` |
|---|---|---|
| ONU11 | **noise** | null |
| ONU13 | Yes | 1.0 |
| ONU23 | Yes | 1.0 |
| ONU24 | Yes | 1.0 |
| ONU429 | Yes | 1.0 |

**One of the five published targets is not a confirmed binder by the
dataset's own labeling algorithm.** That directly answers G6: the blind
targets are **not** guaranteed binders, so a binder head matters at
inference exactly as the roadmap flags. (All five also carry full
competition data across all ten Trastuzumab/Pertuzumab/RabMAb columns —
useful context, not part of the G6 answer itself.)

**Caveat:** this list is on a page that itself says submission details are
still being finalized, and it has five entries against a roadmap
expectation of seven — treat it as provisional and re-verify before final
submission that this is still the actual scored target set.

---

## G7 — Paratope scored too, or epitope only?

**PARTIAL, leaning yes-both.** The Space's Overview explicitly frames the
scientific goal as predicting *"HER2 epitopes, paratopes, and
antibody–antigen interfaces"* — paratope is named as an explicit object of
the challenge, not just epitope. But the Track A "Expected output" line
("per-residue probabilities or binary interface/contact maps... from VHH
and antigen sequence inputs") does not confirm whether scored output covers
both chains or just HER2.

**Mitigation:** design the output path so it can emit both an epitope
(HER2-side) and paratope (VHH-side) probability vector without a schema
rewrite — cheap now, expensive to retrofit later. Do not commit to
epitope-only until the (still unpublished) submission template says so.

---

## G8 — Submission cadence and attempt limits

**BLOCKED.** FAQ: *"Are submissions open? Not yet. Submission formats,
file templates, and upload instructions are still being finalized."*
Timeline gives only coarse windows (submission phase "June–September
2026 / TBD"). No attempt-limit language anywhere in the Space.

**Mitigation:** assume the conservative case (few or single-attempt) when
Phase 1 reserves calibration/held-out data later, per the roadmap's own
G8 rationale ("governs reserved calibration data"). Re-check before
finalizing the split design.

---

## G9 — COGNANO data licensing and redistribution terms

**CLOSED.** Full terms are in `data/raw/README.md`'s YAML frontmatter +
"Data use terms" section (the dataset's own `LICENSE` file ships **empty** —
there is no separate legal text). Verbatim terms, by requesting access
users agree to:

- use the dataset **only** for SEPIQ Challenge participation and approved,
  non-commercial related research;
- **not** redistribute, rehost, sell, publish, or share the dataset **or
  substantial subsets of it**;
- **not** attempt to access, infer, reconstruct, or redistribute hidden
  evaluation labels or Cryo-EM ground truth;
- **not** use the dataset for commercial purposes without written
  organizer permission;
- cite/acknowledge SEPIQ/COGNANO in reports, publications, or challenge
  submissions.

**What this means for this repository, explicitly:**

| Artifact | Publishable? |
|---|---|
| This repo's own code | **Yes** — the data terms restrict the *data*, not code written against it. License is the author's free choice (previously "to be determined pending G9"; G9 does not actually constrain it). |
| Aggregate statistics (row counts, class balances, distribution summaries — everything in `docs/data_inventory.md` and `docs/g3_verdict.md`) | **Yes** — not the dataset or a substantial subset of it. |
| Figures derived from aggregate stats (e.g. `reports/figures/g4_*.png`) | **Yes**, same reasoning. |
| Trained checkpoints / embedding caches | **Judgment call, not a clean yes.** These are derived from the dataset but are not the dataset in redistributable form. Treat as **do not publish without organizer confirmation** until this is explicitly asked and answered — a checkpoint trained on gated data is a foreseeable gray area under a "no substantial subsets" clause, and the cost of asking is far lower than the cost of a licensing dispute. |
| Raw sequences, labels, the CSV itself, or any near-complete row-level export | **No, never.** Explicitly prohibited. |
| Hidden evaluation labels / Cryo-EM ground truth, or any attempt to reconstruct them | **No, never, even if inferred rather than downloaded.** |

**Separate note:** the HuggingFace **Space** (`sepiq-2026/SEPIQ-2026-Challenge`,
the platform code / app.py) itself carries an **Apache License 2.0**
(Copyright 2025, Open Molecular Software Foundation). That license covers
the challenge platform's own code, not the dataset — don't conflate the
two when citing "the license" in a report.

---

## G10 — Immunisation host species and immunogen construct

**PARTIAL, strengthened 2026-08-17 (Phase 10, Task 10.4) — still not CLOSED.**
Host species: **CLOSED.** Every VHH in this release comes from a **single
named alpaca, "Marin"** (the `Marin-*` column prefix is stated in the
README to be the source animal's name) — not a multi-animal cohort. This is
more specific than the roadmap assumed and worth remembering: any
camelid-divergence prior (Phase 11E of the post-Phase-9 extension) only
needs to model one animal's immune background, which simplifies that
analysis if it's ever built.

Immunogen construct: **still BLOCKED as a stated fact**, but with a new,
more specific supporting inference. The README's "Materials" section names
vendors/clones for the three antibody reagents but **not** for the HER2
antigen itself — no construct, no domain boundaries, no vendor/catalog
number for the protein used to coat panning beads. That has not changed.

**New this session:** read the actual AVIDa-hIL6 paper (Tsuruta et al.,
NeurIPS 2023, `arxiv.org/abs/2306.03329`) and its COGNANO blog
introduction directly, rather than citing it by title only. Neither
mentions HER2, ERBB2, or SEPIQ at all — confirming the BLOCKED status
cannot be upgraded to CLOSED from this source. But the paper does describe
its own immunogen construct precisely: **a single alpaca immunized with
full-length, codon-optimized recombinant human IL-6, C-terminal-tagged and
expressed from a standard mammalian vector** (not a truncated domain or
epitope-focused construct), applied "at intervals of three to six amino
acids" for the paper's separate alanine-scanning mutants but with the
*base* immunogen being the whole protein. This is a real methodological
parallel worth recording: **the now-known official SEPIQ HER2 construct
(`docs/gates.md` G2b, `reports/g2b_closure.md`) has exactly this same
shape** — full ECD (P04626 residues 1-624, signal peptide included) plus a
C-terminal 6xHis purification tag, not a domain-specific truncation. That
the challenge's own revealed scoring construct matches COGNANO's general
immunogen-design pattern from their one other published dataset is
evidence *for* (not proof of) the working assumption that the same
full-ECD-plus-His-tag protein was also the immunogen presented to alpaca
Marin, since organizations publishing one method paper typically reuse
their own construct-design conventions across datasets. Still explicitly
**INFERRED, not STATED** — the organizer email that closed G2b described
the construct as "used for the challenge" (i.e. for scoring), not
explicitly as "used for immunization," and the two need not be identical
antigen preps even though they usually would be in a panning-based
discovery campaign.

**Verdict for Phase 11E (camelid-divergence prior) gating, per the
post-Phase-9 extension's plan:** **CONDITIONAL GO**, not a clean CLOSE and
not a cut. The mitigation below (already on record before this session) is
now corroborated rather than merely assumed, so Phase 11E may proceed under
the explicit, labelled assumption that the immunogen was the full HER2 ECD
(matching the official P04626 1-624 construct) — cite this gate entry, do
not treat it as confirmed fact, and cut cleanly if any future organizer
communication contradicts it.

**Mitigation (retained, now corroborated by the AVIDa-hIL6 methodology
parallel above):** if the camelid-divergence prior (Phase 11E) is ever
built, default to assuming full HER2 ECD as the immunogen (the panning
description says "HER2 proteins," not a named domain construct) but label
that assumption explicitly in `reports/` rather than treating it as
confirmed.

---

## Summary table

| Gate | Status | One-line answer |
|---|---|---|
| G1 | CLOSED | Not provided; use public PDB structures as planned, Cryo-EM ground truth is hidden |
| G2 / G2b | **CLOSED** (2026-08-16) | Organizer email: P04626 full-length numbering (signal peptide included), residues 1-624, His tag excluded; offset audit confirmed footprints land in the right domains — see `reports/g2b_closure.md` |
| G3 | CLOSED | 3,746 / 7,316 labeled binders (51.2%) usable → PROCEED SIMPLIFIED (see `g3_verdict.md`) |
| G4 | PARTIAL (narrower) | 3 competitors, per-column mapping + sign convention resolved (Phase 0D); only the numeric threshold remains open |
| G5 | CLOSED | Track A = PR AUC (rank-based); Track B = DockQ/CAPRI-style |
| G6 | CLOSED | No — 1 of 5 published target clones (ONU11) is labeled `noise`, not a binder |
| G7 | PARTIAL | Paratope explicitly named as a goal; scored-output scope unconfirmed |
| G8 | BLOCKED | Not finalized; assume conservative single/few-attempt case |
| G9 | CLOSED | Non-commercial, no redistribution of data/substantial subsets; code and aggregate stats are publishable, checkpoints are a judgment call |
| G10 | PARTIAL (strengthened 2026-08-17) | Species = alpaca, single animal ("Marin", CLOSED); immunogen construct not stated but now INFERRED full-ECD-plus-His-tag by analogy to AVIDa-hIL6's own construct design — CONDITIONAL GO for Phase 11E (camelid-divergence) under that labelled assumption |
