# Phase 15E Task 2 — classical topology gate: **FAILED**

Gate 2 is the real gate of this experiment. Quantum walks and quantum PageRank
are dynamics on the *same* contact graph classical centrality is computed on,
so if classical topology carries no correctly-signed epitope signal, a quantum
method on that graph cannot extract independent epitope information either.

**Result: all four centralities ANTI-correlate with real nanobody epitopes, on
both ground-truth sets. Gate 2 fails. Tasks 3-6 are moot and Qiskit was never
installed.**

## (A) 5 real HER2 poses — `ca8` graph (CA-CA < 8 Å, 576 nodes)

Mean epitope percentile > 0.5 means epitope residues score HIGH (correct sign).
Below 0.5 means the score is ANTI-correlated with the real epitope.

| score | mean PR-AUC | mean enrichment | mean epitope pctile | mean PR-AUC *mirrored* |
|---|---:|---:|---:|---:|
| **composite_prior_v1** (reference) | **0.0734** | **2.51** | 0.609 | 0.0254 |
| eigenvector | 0.0448 | 1.48 | 0.614 | 0.0266 |
| pagerank | 0.0311 | 0.97 | **0.381** | 0.0498 |
| degree | 0.0278 | 0.87 | **0.410** | 0.0420 |
| betweenness | 0.0238 | 0.74 | **0.335** | 0.0534 |

Degree, PageRank and betweenness all score the true epitope in the **bottom
half** of the distribution, and for all three the **mirrored** score has a
*higher* PR-AUC than the forward score — the sign is wrong, not merely weak.
Their enrichment is below 1.0, i.e. worse than that case's own uniform baseline.
The `heavy5` robustness graph (heavy-atom < 5 Å) reproduces this to 2 decimals.

## (B) n=235 external nanobody-antigen corpus — the properly-powered set

One contact graph per antigen chain, built by the Task 1 recipe.

| centrality | n | mean PR-AUC | mean prevalence | mean enrichment | mean epitope pctile | beat own uniform | lost to uniform | sign-test p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eigenvector | 235 | 0.0833 | 0.0756 | 1.17 | **0.416** | 86 | 145 | 1.3e-04 |
| betweenness | 235 | 0.0759 | 0.0756 | 0.96 | **0.377** | 54 | 181 | 3.3e-17 |
| pagerank | 235 | 0.0701 | 0.0756 | 0.93 | **0.392** | 52 | 183 | 2.7e-18 |
| degree | 235 | 0.0677 | 0.0756 | 0.87 | **0.371** | 37 | 198 | 8.7e-28 |

Every centrality has a mean epitope percentile below 0.5, and every one **loses**
to its own per-case uniform baseline on a large majority of structures. Those
p-values are highly significant **in the wrong direction** — this is not a null
result, it is a reproducible *anti*-signal (degree: 37 wins vs 198 losses).

*Corpus note:* 235 structures scored here, vs the n=234 Phase 12/13 corpus. The
difference is one structure (8GZ3, a non-standard-residue chain) that Phase 12
drops because it needs a residue-type lookup for its propensity term; graph
centrality does not, so it is scorable here. Conclusions are unchanged either way.

## Correlation with Composite Prior v1 and with exposure (HER2)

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

Every centrality is **negatively** correlated with Composite Prior v1 and more
strongly negatively correlated with relative SASA. Composite Prior v1 is itself
Spearman **+0.882** with relative SASA, so this is one mechanism stated three
ways: **graph centrality measures burial; epitopes are exposed.** This is
exactly the a-priori prediction, now measured rather than assumed.

The centralities are also largely redundant with each other (degree-PageRank
Spearman 0.951), so they are four views of one topology, not four signals.

## The single near-miss, and why it is an artefact (Task 2b)

Eigenvector centrality is the only score with a correctly-signed mean epitope
percentile on the 5 HER2 poses (0.614, essentially matching v1's 0.609) while
*also* anti-correlating with v1 globally and failing the n=235 set. Those three
facts cannot all describe a real epitope signal, so it was probed directly:

1. **Eigenvector beats v1 on 0/5 poses.** Its PR-AUC is lower on every single
   case (0.0448 mean vs 0.0734).
2. **The top eigenvector decile is 89.7% buried** (rASA < 0.20) vs 51.4% for all
   residues and 25.9% for the bottom decile — the "hubs are buried" mechanism,
   measured directly.
3. **It does not discriminate residues at all.** Mean eigenvector value is 0.1287
   for the 65 union epitope residues vs 0.1250 for non-epitope — a 3% difference.
   Meanwhile mean rASA is 0.348 for epitope vs 0.236 for non-epitope.
4. **The percentile is a domain coincidence.** 100% of the top eigenvector decile
   sits in Domain I (60%) and Domain III (40%) — the same domains the 5 real
   epitopes occupy, purely because those are the structure's two densest
   leucine-rich cores. Ranking epitopes above Domain II/IV residues inflates the
   percentile without any within-domain discrimination.

So the near-miss is a per-domain mass coincidence on n=5, contradicted by n=235.
It is **not** correctly-signed epitope signal and does not pass the gate.

## Gate decision

| centrality | HER2 sign | external sign | frac beating uniform (n=235) | verdict |
|---|---|---|---:|---|
| degree | wrong (0.410) | wrong (0.371) | 0.157 | FAIL |
| betweenness | wrong (0.335) | wrong (0.377) | 0.230 | FAIL |
| eigenvector | correct (0.614, artefact) | wrong (0.416) | 0.366 | FAIL |
| pagerank | wrong (0.381) | wrong (0.392) | 0.221 | FAIL |

**GATE 2 FAILED — classical topology carries no correctly-signed epitope signal.
Per the experiment's own early-exit rule: Tasks 3-6 are SKIPPED, Qiskit is NOT
installed, and the experiment proceeds directly to the Task 7 go/no-go gate.**

Reasoning, stated explicitly: a continuous-time quantum walk and quantum PageRank
are both functions of the same adjacency/Laplacian operator of this graph. Their
output is determined by the graph's topology — the identical input that produces
the anti-signal measured above. A different *functional form* on the same
topology cannot invert the sign of the underlying structure-function relationship:
the residues a quantum walk concentrates amplitude on are, like eigenvector
centrality (literally the dominant eigenvector of the same matrix), the densely
connected buried core. There is no epitope information in this graph for a
quantum method to find, so installing a quantum SDK to measure it again would
spend the experiment's remaining budget re-deriving a known negative.
