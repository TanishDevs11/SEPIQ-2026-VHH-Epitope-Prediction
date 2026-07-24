# G3 verdict — go/no-go for the Tier-1 (competition-assay) thesis

**Date:** 2026-07-25. **Source:** `AVIDa-hHER2.csv`, 1,843,875 rows, analyzed
in full via `polars.scan_csv` streaming aggregation (never loaded whole into
memory — see `docs/data_inventory.md` §1 for the size/chunking note).
Reproducible from the counts below; no sampling was used anywhere in this
document.

## Verdict

> **PROCEED SIMPLIFIED.**
>
> 3,746 usable Tier-1 clones (competition-labelled binders) — inside the
> roadmap's own 1,000–5,000 bracket, not the >5,000 "full pipeline" bracket
> and nowhere near the <1,000 "pivot" bracket.

Per the roadmap's Phase 2 decision table: binary competition head(s) with
heavy regularization, lean harder on Tier 2 (binder/non-binder, ~19K labels)
and Tier 3 (full 1.84M unlabeled corpus) for representation learning, and
drop the second half of the deep-sequence-model comparison (Phase 6). This
is not a hedge — the number is what it is, and it sits cleanly inside one
bracket, not at a boundary.

---

## The counts

| Quantity | Count | % of corpus |
|---|---|---|
| Total sequences in the corpus | 1,843,875 | 100% |
| Carry a `label` value at all | 1,843,875 | 100% (every row gets `non-sig.`/`noise`/`Yes`/`Not`) |
| Carry a resolved binder/non-binder call (`binary_label` non-null) | 19,367 | 1.05% |
| — of which binders (`Yes` / `binary_label`=1) | 7,316 | 0.40% |
| — of which non-binders (`Not` / `binary_label`=0) | 12,051 | 0.65% |
| Carry ANY competition-assay value (≥1 of the 10 Trastuzumab/Pertuzumab/RabMAb columns non-null), across the **whole corpus** | 371,978 | 20.2% |
| Carry ANY competition-assay value, restricted to **labeled** clones (`Yes` or `Not`) | 5,751 | — |
| **Carry a usable competition result among labeled binders — the Tier-1 headline number** | **3,746 / 7,316** | **51.2% of binders** |

**Why 3,746, and not 371,978 or 5,751, is the operative number:** Tier 1 is
defined by the roadmap itself as "competition-labelled **binders**" — the
whole thesis is converting a binder into "binder at approximately this
location." A competition measurement on a `non-sig.` or `noise` row (the
overwhelming majority of the 371,978) doesn't have a binder to localize; a
competition measurement on a confirmed `Not` (non-binder) is a real data
point but not part of Tier 1's supervision target. Binders with competition
data are the number the roadmap's own go/no-go table is asking for.

**Important scope caveat:** "usable" here means *non-null and available for
a bin to be derived*, per the label-construction methodology `README.md`
documents (comparing an antibody-blocked IE-score against the matched
unblocked `Her2*` baseline). It does **not** mean 3,746 clones already have
a resolved `TRAS`/`PERT`/`RAB`/`BOTH`/`NEITHER` call — deriving that call is
explicitly Phase 2 work and out of scope this session (see `docs/gates.md`,
G4). The 3,746 is a data-availability count: enough measurements exist to
attempt that derivation for 51.2% of labeled binders.

### Breakdown by competitor (data availability, not yet resolved bins)

Among the 7,316 binders, non-null coverage per antibody (overlapping —
a clone can have data for more than one antibody):

| Antibody | Binders with data | % of all binders |
|---|---|---|
| Trastuzumab | 2,874 | 39.3% |
| Pertuzumab | 2,768 | 37.8% |
| RabMAb | 3,024 | 41.3% |

Full overlap structure (mutually exclusive categories, sums to 3,746):

| Has data for | Binders |
|---|---|
| None | 3,570 |
| Trastuzumab + Pertuzumab + RabMAb (all three) | 2,000 |
| Trastuzumab + Pertuzumab only | 400 |
| Trastuzumab + RabMAb only | 274 |
| Pertuzumab + RabMAb only | 246 |
| Trastuzumab only | 200 |
| Pertuzumab only | 122 |
| RabMAb only | 504 |

Coverage is reasonably even across the three antibodies (39–41% each) —
none is so starved relative to the others that a per-antibody binary head
is obviously infeasible for any one of them. 2,000 binders (27.3%) have all
three, which is useful for any later route-disagreement/uncertainty
analysis (Phase 8B) since it lets multiple competitor calls be
cross-checked on the same clone.

---

## Bias check: are competition-assayed binders a representative sample of all binders?

**No — there is a real, quantifiable, and mechanistically explicable bias.**
Comparing the 3,746 binders with competition data against the 3,570
without, on every covariate available in this file:

| Covariate | With competition data | Without competition data |
|---|---|---|
| NGS `total` reads — mean (median) | 192.1 (56) | 92.8 (26) |
| Sequence length, aa — mean (median) | 129.14 (129) | 130.49 (131) |
| `background_IE_score` — mean (median) | −0.273 (−0.344) | −0.114 (0.0) |
| `target_IE_score` — mean (median) | −10.18 (−3.58) | −6.95 (−2.75) |
| Cluster size — mean (median) | 785.4 (255.5) | 629.6 (214.0) |

The dominant, clearly real effect: **competition-assayed binders have
roughly 2× the total NGS read count** of non-assayed binders (median 56 vs.
26 reads), and correspondingly stronger (more negative) `target_IE_score`
— i.e., a more confident enrichment signal. This has an obvious mechanistic
explanation rather than being a mysterious artifact: a clone needs enough
sequencing depth to register a non-null read count in the *additional*,
lower-representation antibody-blocked sublibraries at all. Low-abundance
clones simply don't show up there, independent of anything biological about
whether they compete. Sequence length differs only trivially (~1.3 aa,
well within one standard deviation) and is not a meaningful effect.

**Consequence, stated plainly (per the task's own instruction — a biased
subset does not invalidate the thesis but must be documented):** the
Tier-1 training set is skewed toward **higher-abundance, more strongly
enriched clones**. A classifier trained on it may generalize worse to
lower-abundance binders that never got a competition read — which,
unhelpfully, includes 3,570 of the 7,316 binders (48.8%), essentially by
construction. This is a real limitation to carry into the final report's
limitations section (Phase 10), not a reason to distrust the 3,746 number
itself.

---

## Distribution shape (G4 cross-reference)

`reports/figures/g4_competition_ie_score_distribution.png` plots pooled
non-null IE-scores for each antibody-blocked condition, corpus-wide (top
row) and restricted to labeled binders (bottom row). **All six panels are
unimodal** — a sharp single peak just below 0 with a long left tail toward
the −500 clamp. No bimodal split exists in this raw signal. This means
Phase 2's eventual compete/non-compete threshold cannot be read off the
distribution's shape (there is no natural valley to cut at) and will have
to be set by a documented, reasoned rule (e.g., differencing against the
matched `Her2*` baseline and thresholding the difference) — exactly the
kind of decision the roadmap warned not to default to 0.5 on, and now we
also know it can't lean on modality either.

---

## What this changes about the plan

- **Tier 1 exists**, contrary to the pivot risk the roadmap flagged as
  "Medium likelihood, Severe impact." No pivot to structure-first-only.
- It exists at **simplified scale** (3,746, not >5,000): per the roadmap's
  own cut order, this means binary competition head(s) with heavy
  regularization, not the full multi-label bin classifier with deep
  sequence models. Given three competitors are actually usable at
  comparable coverage (not just Trastuzumab as the roadmap's fallback
  language assumed — "binary trastuzumab-competition head only"), the
  simplified version can reasonably be three parallel binary heads
  (Trastuzumab/Pertuzumab/RabMAb) rather than one, since the data supports
  it about equally well for each.
- The **RabMAb competitor has no known structural epitope** in the
  project's current literature set (only 1N8Z/1S78 exist for
  Trastuzumab/Pertuzumab) — using it for spatial localization requires
  either sourcing a D8F12 co-structure/epitope-mapping reference or
  treating RabMAb-competition as an unlocalized signal (contributes to
  "does it compete with something" but not "where").
- The **read-depth bias** above should be logged as a named limitation
  (Phase 10) and is worth a quick robustness check later: does the
  eventual bin classifier's performance hold up on the lower-abundance
  half of binders, or does it collapse? That's a Phase 4/6 question, not
  this session's.

This does not start Phase 1 EDA, clustering, or splits — those come next,
now that the branch (SIMPLIFIED, not full or pivot) is known.
