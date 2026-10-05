# Phase 15E — Quantum Signal Feasibility Study

**Verdict: NO-GO.** Classical graph topology on the HER2 contact network
**anti**-correlates with real nanobody epitopes, on both ground-truth sets, with
a measured mechanism (centrality tracks burial; epitopes are exposed). The
Task 2 topology gate therefore failed, Tasks 3–6 were skipped by the
experiment's own early-exit rule, and **Qiskit was never installed**.

This closes the question with evidence. Nothing deployed changed.

Branch: `phase15e-qiskit-feasibility` (NOT merged to main). Base commit `e0f49fb`.
Artifacts: `experiments/qiskit_feasibility/`.

---

## 1. Graph construction (Task 1)

Built from **1N8Z chain C** — the same trastuzumab-co-crystal HER2 ECD that
Composite Prior v1 was built from, already cached in `data/reference/pdb/`.
Nothing re-fetched. Author (mature) numbering remapped **+22** to P04626
full-length via `src.priors.PDB_AUTHOR_TO_P04626_OFFSET` and intersected with
`src.her2_numbering.get_residue_ids()`; both modules read-only.

| graph | edge definition | nodes | edges | density | components | degree min/median/max | isolated |
|---|---|---:|---:|---:|---:|---|---:|
| `ca8` (primary) | CA–CA < 8 Å | 576 | 2974 | 0.0180 | 1 | 2 / 10 / 20 | 0 |
| `heavy5` (robustness) | any heavy atom < 5 Å | 576 | 2971 | 0.0179 | 1 | 2 / 10 / 21 | 0 |

576 nodes of 1N8Z chain C's 581 resolved residues; 5 map past full-length 624
and are dropped as out-of-construct. Both graphs are a single connected
component. Degree distribution (`ca8`, bin width 2): 2:5 4:41 6:74 8:117 10:114
12:126 14:65 16:28 18:5 20:1 — unimodal, no hub-and-spoke structure.

The two edge definitions agree closely and reproduce every downstream result to
two decimals, so the robustness variant changes no conclusion.

## 2. Classical baselines, **with sign** (Task 2 — the gate)

A mean epitope percentile **above 0.5** means epitope residues score high
(correct sign); **below 0.5** means the score is anti-correlated with the real
epitope. Enrichment is PR-AUC divided by that case's own epitope prevalence, so
**below 1.0 is worse than that case's uniform baseline**.

### 5 real HER2 poses (`ca8`)

| score | mean PR-AUC | mean enrichment | mean epitope pctile | mean PR-AUC *mirrored* |
|---|---:|---:|---:|---:|
| **composite_prior_v1** (reference) | **0.0734** | **2.51** | 0.609 | 0.0254 |
| eigenvector | 0.0448 | 1.48 | 0.614 | 0.0266 |
| pagerank | 0.0311 | 0.97 | **0.381** | 0.0498 |
| degree | 0.0278 | 0.87 | **0.410** | 0.0420 |
| betweenness | 0.0238 | 0.74 | **0.335** | 0.0534 |

For degree, PageRank and betweenness the **mirrored** score has a *higher*
PR-AUC than the forward score. The sign is wrong, not merely weak.

### n=235 external nanobody–antigen corpus (the properly-powered set)

One contact graph per antigen chain, same recipe. Per-case PR-AUC vs each
case's own uniform baseline, paired sign test across structures.

| centrality | n | mean PR-AUC | mean prevalence | mean enrichment | mean epitope pctile | beat uniform | lost | sign-test p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eigenvector | 235 | 0.0833 | 0.0756 | 1.17 | **0.416** | 86 | 145 | 1.3e-04 |
| betweenness | 235 | 0.0759 | 0.0756 | 0.96 | **0.377** | 54 | 181 | 3.3e-17 |
| pagerank | 235 | 0.0701 | 0.0756 | 0.93 | **0.392** | 52 | 183 | 2.7e-18 |
| degree | 235 | 0.0677 | 0.0756 | 0.87 | **0.371** | 37 | 198 | 8.7e-28 |

Every centrality has a mean epitope percentile below 0.5 and loses to its own
per-case uniform baseline on a large majority of structures. **Those p-values
are highly significant in the wrong direction** — this is a reproducible
*anti*-signal, not a null result. (Counts sum to 231, not 235; 4 cases tie.)

*Corpus note:* 235 structures scored, vs the n=234 Phase 12/13 corpus. The
difference is one structure (8GZ3, a non-standard-residue chain) that Phase 12
drops because its propensity term needs a residue-type lookup; graph centrality
does not. Conclusions are identical either way.

### Correlation with Composite Prior v1 and with exposure

| graph | centrality | Pearson vs v1 | Spearman vs v1 | Pearson vs rel. SASA | Spearman vs rel. SASA |
|---|---|---:|---:|---:|---:|
| ca8 | degree | -0.541 | -0.674 | -0.750 | -0.753 |
| ca8 | betweenness | -0.284 | -0.558 | -0.349 | -0.614 |
| ca8 | eigenvector | -0.335 | -0.477 | -0.415 | -0.531 |
| ca8 | pagerank | -0.464 | -0.611 | -0.702 | -0.687 |
| heavy5 | degree | -0.622 | -0.757 | -0.819 | -0.826 |
| heavy5 | betweenness | -0.259 | -0.588 | -0.288 | -0.602 |
| heavy5 | eigenvector | -0.407 | -0.512 | -0.503 | -0.567 |
| heavy5 | pagerank | -0.528 | -0.685 | -0.758 | -0.749 |

Every centrality is **negatively** correlated with Composite Prior v1, and more
strongly negatively correlated with relative SASA. Composite Prior v1 is itself
Spearman **+0.882** with relative SASA. **The mechanism, measured rather than
assumed: graph centrality measures burial; epitopes are exposed.** Direct
confirmation: the top eigenvector decile is **89.7% buried** (rASA < 0.20) vs
51.4% for all residues and 25.9% for the bottom decile.

The centralities are also largely redundant with each other (degree–PageRank
Spearman 0.951) — four views of one topology, not four signals.

### The single near-miss, and why it is an artefact

Eigenvector centrality is the only score with a correctly-signed mean epitope
percentile on the 5 HER2 poses (0.614, essentially v1's 0.609) while *also*
anti-correlating with v1 globally and failing n=235. Probed directly:

1. **It beats v1 on 0/5 poses** — lower PR-AUC on every single case.
2. **It does not discriminate residues at all.** Mean eigenvector value is
   0.1287 on the 65 union epitope residues vs 0.1250 on non-epitope — a 3% gap.
   Mean rASA over the same split is 0.348 vs 0.236.
3. **The percentile is a domain coincidence.** 100% of its top decile sits in
   Domain I (60%) and Domain III (40%) — the same domains the 5 epitopes occupy,
   because those are the structure's two densest leucine-rich cores. Ranking
   epitopes above Domain II/IV residues inflates the percentile with zero
   within-domain discrimination.

A per-domain mass coincidence on n=5, contradicted by n=235. Not epitope signal.

### Gate 2 decision

| centrality | HER2 sign | external sign | frac beating uniform (n=235) | verdict |
|---|---|---|---:|---|
| degree | wrong (0.410) | wrong (0.371) | 0.157 | FAIL |
| betweenness | wrong (0.335) | wrong (0.377) | 0.230 | FAIL |
| eigenvector | correct (0.614, artefact) | wrong (0.416) | 0.366 | FAIL |
| pagerank | wrong (0.381) | wrong (0.392) | 0.221 | FAIL |

**GATE 2 FAILED.**

## 3. Quantum methods: not run, and why (Tasks 3, 4)

**Skipped by Gate 2's early-exit rule. Qiskit, qiskit-algorithms and qiskit-aer
were never installed** (verified absent from the project venv).

The reasoning, stated explicitly rather than assumed: a continuous-time quantum
walk is `exp(-iHt)` for `H` the adjacency or Laplacian matrix of this graph, and
quantum PageRank is a quantum-stochastic process on the same transition matrix.
Both are **functions of the same operator** the classical centralities summarise
— eigenvector centrality is literally that operator's dominant eigenvector. A
different functional form applied to the same topology cannot invert the sign of
the underlying structure–function relationship. The residues a quantum walk
concentrates amplitude on are the densely connected core, which the measurements
above show is **buried**, and burial is the opposite of epitope-prone.

There is no epitope information in this graph for a quantum method to find.
Installing a quantum SDK to measure that again would spend the experiment's
remaining budget re-deriving a known negative. This is the outcome the
experiment's framing anticipated, and it is a legitimate result, not a shortcut.

## 4. Independent-signal and Domain I/III analysis (Task 5 questions, answered classically)

No quantum score exists, so Task 5's three questions are answered for the
classical centralities — which is the substantive answer, since any quantum
score on this graph is a function of the same operator.

**Q1 — does topology recover the SAME residues as v1?** No. Top-decile Jaccard
against v1 is **0.000–0.018** — the top deciles are essentially **disjoint**.

| centrality | Jaccard top-decile vs v1 | overlap | new vs v1 | frac of new that are real epitope | epitope base rate |
|---|---:|---:|---:|---:|---:|
| degree | 0.000 | 0 | 59 | 0.068 | 0.113 |
| betweenness | 0.009 | 1 | 57 | 0.018 | 0.113 |
| eigenvector | 0.009 | 1 | 57 | 0.070 | 0.113 |
| pagerank | 0.018 | 2 | 56 | 0.071 | 0.113 |

**Q2 — does it highlight genuinely NEW regions?** Yes — 56–59 residues per
centrality that v1's top decile misses. **But those new regions are
anti-enriched for real epitope**: 1.8–7.1% of them are true epitope residues
against a base rate of 11.3%. So topology is genuinely independent of v1 and
genuinely wrong. Independence without a correct sign is worth nothing; this is
a sharper negative than "it merely re-derives v1" would have been.

**Q3 — does it increase Domain I/III coverage, the project's real gap?** No —
it roughly halves it. Of the 52 real Domain I/III epitope residues on the graph
(from the 5-pose union):

| score | frac of top decile in Dom I/III | recall of all epitope @top-decile | **recall of Dom I/III epitope @top-decile** |
|---|---:|---:|---:|
| **composite_prior_v1** | 0.207 | **0.139** | **0.173** (9/52) |
| eigenvector | 1.000 | 0.077 | 0.096 (5/52) |
| degree | 0.627 | 0.062 | 0.038 (2/52) |
| pagerank | 0.500 | 0.062 | 0.038 (2/52) |
| betweenness | 0.672 | 0.015 | 0.019 (1/52) |

Topology puts 50–100% of its top decile inside Domain I/III yet recovers *fewer*
of the real Domain I/III epitope residues than v1 does with only 21% of its mass
there. It is aiming at the right domains and the wrong residues within them —
the buried cores rather than the exposed faces.

## 5. Fusion test (Task 6): not run

Gated on Task 5 showing an independent, correctly-signed Domain I/III signal.
The signal is independent but **incorrectly signed** and reduces Domain I/III
recall, so the precondition fails. Blending an anti-correlated score into v1 at
0.1 or 0.2 weight could only dilute it.

## 6. Go / No-Go gate (Task 7)

| criterion | result |
|---|---|
| 1. Improves the primary metric on the external set beyond fold noise | **FAIL** — best centrality (eigenvector) beat its own uniform baseline on 86/231 structures, sign test p=1.3e-04 *in the wrong direction* |
| 2. Improves Domain I/III coverage | **FAIL** — best Domain I/III epitope recall @top-decile 0.096 vs v1's 0.173 |
| 3. Beats Composite Prior v1 honestly, per-case | **FAIL** — best centrality mean per-case PR-AUC 0.0448 vs v1's 0.0734; beats v1 on 0/5 poses |

**VERDICT: NO-GO.** All three criteria fail, and the Task 2 topology gate failed
before them.

This is a **successful experiment**: it closes a real open question with
measured evidence rather than leaving it as an untested "maybe quantum helps."
The result is not promising, not partial and not worth revisiting on this graph.
The specific thing now known, which was a hypothesis before: protein contact-graph
topology is an *anti*-predictor of nanobody epitope location, because topological
centrality measures burial, and the deployed Composite Prior v1 already captures
the exposure signal that actually matters (Spearman +0.882 with relative SASA).

A future quantum attempt would need a graph whose topology encodes something
other than packing density — e.g. a surface-mesh or exposed-patch adjacency
graph rather than an all-residue contact graph. That is a different experiment
with a different premise, and nothing here recommends it.

## 7. Invariants

```
$ python experiments/qiskit_feasibility/check_invariants.py
OK - all 9 protected paths diff-empty vs e0f49fb

$ pytest -q
43 passed
```

Protected and unchanged: `submissions/latest.csv`, `submissions/track_a/**`
(15 files), `src/her2_numbering.py`, `src/priors.py`, both
`data/reference/her2_residue_prior*.parquet`, `data/processed/splits.parquet`,
`data/processed/labels.parquet`, `models/**`. This experiment only **reads**
them. Everything it produced lives in `experiments/qiskit_feasibility/` and
this report, on the unmerged `phase15e-qiskit-feasibility` branch.
