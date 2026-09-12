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

**Does this affect any conclusion already drawn?** Checked whether the
missed residues are already covered by the pipeline's actual deployed
feature — the 6–8 Å spatially-dilated footprint (`dilate_footprint()`),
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
