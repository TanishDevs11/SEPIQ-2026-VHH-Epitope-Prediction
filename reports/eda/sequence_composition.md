# Sequence composition

**Phase 1 EDA, Task 1.** Source: `src/eda/phase1_distributions.py::task1_sequence_composition`,
run against `data/raw/AVIDa-hHER2.csv` (read-only, `sequence` + `binary_label`
columns only). Full numeric output: `reports/eda/task1_sequence_composition.json`.
Figure: `reports/eda/figures/aa_composition_by_group.png`.

**Scope caveat, stated up front per the task instructions:** VHH sequences
are dominated by ~100 near-invariant framework residues, with the
hypervariable signal concentrated in three short CDR loops (CDR3 especially,
per `README.md` §2.3). Whole-sequence amino-acid composition is therefore a
**sanity/contamination check**, not a biological finding about binding or
epitope location. Confirming or refuting a hypothesis about CDR-driven
binding requires ANARCI/IMGT numbering to isolate the CDRs first — explicitly
deferred to the clustering session, not run here.

---

## 1. Corpus size and validity check

- **1,843,875 sequences**, 100% non-missing (reconciles exactly with
  `docs/data_inventory.md` §2 and `docs/g3_verdict.md`).
- **0 invalid sequences.** Every one of the 1,843,875 sequences fullmatches
  the 20-canonical-amino-acid alphabet (`^[ACDEFGHIKLMNPQRSTVWY]+$`). No `X`,
  no gaps, no non-standard residues anywhere in the corpus. This reconfirms
  (via an independent implementation) the zero-invalid finding from the
  merged sequence-quality audit (`src/eda/sequence_quality.py`,
  `docs/research_log.md` 2026-07-27 entry).
- Because zero non-canonical residues exist, there is nothing to report in
  an "uncommon residues" table — the alphabet is exactly the 20 canonical
  amino acids, corpus-wide.

## 2. Overall amino-acid frequencies

| AA | Frequency | AA | Frequency | AA | Frequency | AA | Frequency |
|---|---|---|---|---|---|---|---|
| G | 0.1096 | S | 0.1059 | A | 0.0821 | V | 0.0712 |
| T | 0.0671 | Q | 0.0647 | L | 0.0601 | R | 0.0546 |
| Y | 0.0530 | H | 0.0506 | D | 0.0394 | N | 0.0360 |
| K | 0.0330 | E | 0.0331 | P | 0.0253 | M | 0.0253 |
| I | 0.0239 | F | 0.0267 | W | 0.0217 | C | 0.0169 |

Glycine and serine dominate (11.0% and 10.6% of all residues respectively) —
consistent with a framework-heavy corpus (Gly/Ser are enriched in
antibody-framework loops and common linker regions) rather than a random
protein-sequence background.

**Overall Shannon entropy of composition: 4.1295 bits** (max possible for 20
symbols: log2(20) = 4.3219 bits — corpus entropy is 95.5% of the theoretical
maximum). A near-maximal entropy is expected for a large, framework-dominated
antibody repertoire and is **not** itself informative about binding; it is
reported here as the requested whole-sequence composition summary, per the
alignment-free scope note above.

## 3. Composition by label group: binder vs. non-binder vs. unlabeled

| Group | n sequences | Total residues | Entropy (bits) |
|---|---|---|---|
| Binder (`Yes`) | 7,316 | 949,618 | 4.1191 |
| Non-binder (`Not`) | 12,051 | 1,556,023 | 4.1326 |
| Unlabeled (`noise`/`non-sig.`) | 1,824,508 | 235,535,272 | 4.1295 |
| **Overall** | **1,843,875** | **238,040,913** | **4.1295** |

Entropy is nearly identical across all three groups (spread of 0.0135 bits,
0.3% of the max), confirming that **whole-sequence entropy alone cannot
separate binders from non-binders** — expected, since entropy is dominated
by ~100 conserved framework positions common to every VHH regardless of
binding status.

**But individual amino-acid frequencies do differ, modestly and consistently**
(binder vs. non-binder, ranked by relative difference; full precision in the
JSON):

| AA | Binder freq. | Non-binder freq. | Relative diff. |
|---|---|---|---|
| R (Arg) | 0.0602 | 0.0539 | **+11.7%** |
| A (Ala) | 0.0871 | 0.0808 | **+7.8%** |
| Y (Tyr) | 0.0485 | 0.0548 | **−11.4%** |
| I (Ile) | 0.0223 | 0.0252 | **−11.7%** |
| T (Thr) | 0.0694 | 0.0666 | +4.3% |
| F (Phe) | 0.0291 | 0.0266 | +9.5% |
| P (Pro) | 0.0227 | 0.0251 | −9.5% |
| C (Cys) | 0.0156 | 0.0171 | −8.8% |
| K (Lys) | 0.0318 | 0.0333 | −4.4% |

All other residues differ by <5% relative and several (E, S, W, G) are
essentially identical between groups (<0.5% relative). The unlabeled group
tracks the overall corpus closely on every residue (as expected, since it is
98.9% of the corpus).

**Reading this correctly:** an up-shift in Arg/Ala and down-shift in
Tyr/Ile in binders is a real, code-generated signal, but per the framework
caveat above it cannot yet be attributed to CDR3 paratope chemistry versus
a framework-level correlate of binding (e.g., a stability/expression
covariate that happens to correlate with which clones survived panning).
**This is exactly the kind of early signal the task asked to flag** — real
but pre-CDR-isolation, so it should be treated as a hypothesis for the
CDR-restricted composition analysis in Phase 4 (`README.md` feature list),
not a standalone finding. Figure:
`reports/eda/figures/aa_composition_by_group.png`.

## 4. Positional entropy proxy at fixed sequence termini (bonus, not full MSA)

Per-position entropy in the strict sense requires an alignment (ANARCI/IMGT),
which is out of scope this session. As a cheap, alignment-free proxy, entropy
was computed at fixed *offsets from each terminus* (position 0..14 from the
N-terminus, position −1..−15 from the C-terminus) — valid across
variable-length sequences only because VHH expression constructs share a
near-invariant leader/tag at both ends, confirmed directly by this analysis:

- **N-terminus, positions 0–5, are 100% invariant**: `M-A-Q-V-Q-L` in every
  one of 1,843,875 sequences (entropy = 0.0 bits at each of these 6
  positions). Position 6 is 99.9% `Q`. This is a vector-derived start
  (`M`, translation start; `A`, a common NcoI-cloning-site remnant in
  bacterial/phage-display expression vectors) followed by the native VHH
  framework-1 opening (`QVQL...`), not natural sequence diversity.
- **C-terminus, positions −13 through −1, are 100% (or 99.6%+) invariant**:
  the fixed tail `...Q-T-V-T-V-S-S-H-H-H-H-H-H` (framework-4 end
  `QTVTVSS` immediately followed by a **6×His purification tag**) appears in
  essentially every sequence. Only positions −14 and −15 show any real
  variability (98.8% and 86.3% modal frequency respectively).
- The only termini positions with substantial entropy are N-term offset 12
  (0.697 bits, 89.95% modal residue `L`) and offset 13–14, and C-term offset
  −15 (0.832 bits) — these sit right at the boundary where the fixed
  leader/tag ends and the true variable VHH sequence begins.

**Consequence:** these are not pure VHH domain sequences — every clone in
this release carries a fixed N-terminal vector remnant and a C-terminal
linker + 6×His tag as part of the sequenced construct. This is expected for
a display/expression library, not a data-quality problem, but it means (a)
the true VHH domain is a few residues shorter than the raw `sequence` field
on both ends, and (b) any downstream framework-conservation analysis should
exclude these fixed-tag positions or it will look artificially more
conserved than the actual antibody framework is. This finding also directly
informs the Task 2 (length) tail investigation: the 6×His tag is universal,
present in short and long sequences alike, so its presence in an outlier
sequence is not by itself evidence that sequence is anomalous.

## 5. Summary

- Corpus is 100% valid, 20-canonical-amino-acid sequences — no contamination
  signal at the whole-sequence level.
- Whole-sequence entropy is near-maximal and indistinguishable across
  binder/non-binder/unlabeled groups — expected, framework-dominated,
  confirms this is a sanity check rather than a discriminative feature by
  itself.
- A modest but consistent binder-vs-non-binder composition difference exists
  (Arg/Ala up, Tyr/Ile down in binders, ~8–12% relative) — real signal,
  flagged for CDR-restricted follow-up in Phase 4, not yet biologically
  interpreted.
- Every sequence carries a fixed, vector-derived N-terminal (`MAQVQL...`)
  and C-terminal (`...QTVTVSSHHHHHH`) tail — a new, previously undocumented
  structural fact about the `sequence` field, load-bearing for Task 2's
  length-tail interpretation below.
