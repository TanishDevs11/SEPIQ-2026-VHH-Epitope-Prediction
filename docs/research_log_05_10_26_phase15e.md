# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-10-05: Phase 15E quantum signal feasibility study, NO-GO

**What happened.** Asked and closed a question that had been sitting open as
an untested "maybe quantum helps": is there a quantum-computable signal in
HER2's residue contact graph that this pipeline is leaving on the table? The
concrete version is that a continuous-time quantum walk or a quantum PageRank
over the residue adjacency structure would, if the topology carried epitope
information, rank surface residues in a way Composite Prior v1 does not already
contain. The experiment was gated from the start so that Qiskit would only be
installed after classical graph topology was shown to carry usable signal at
all (Gate 2, Task 2). It never got there.

**The graph (Task 1).** Built from 1N8Z chain C, the same trastuzumab
co-crystal HER2 ECD that Composite Prior v1 was built from and already cached
locally, so nothing was re-fetched. Author (mature) numbering remapped +22 to
P04626 full-length through `src.priors.PDB_AUTHOR_TO_P04626_OFFSET` and
intersected with `src.her2_numbering.get_residue_ids()`, both read-only. 576
nodes, 2974 edges, one connected component, unimodal degree distribution with
no hub-and-spoke structure. A second edge definition (any heavy atom under
5 A, vs the primary CA-CA under 8 A) reproduced every downstream number to two
decimals, so the robustness variant changes no conclusion.

**Gate 2 failed, all four centralities (Task 2).** Degree, PageRank,
betweenness and eigenvector were each scored with an explicit sign convention:
mean epitope percentile above 0.5 means epitope residues score high. Three of
the four are below 0.5 on the 5 real HER2 poses, and for those three the
*mirrored* score has a higher PR-AUC than the forward score. On the
properly-powered n=235 external nanobody-antigen corpus all four are below 0.5
(0.371 to 0.416), and all four lose to their own per-case uniform baseline on a
large majority of structures: degree 37 wins against 198 losses, sign test
p=8.7e-28. Those p-values are highly significant in the wrong direction. This
is a reproducible anti-signal, not a null result, which is a stronger and more
useful finding than "we could not tell."

**The mechanism, measured rather than assumed.** Every centrality is negatively
correlated with Composite Prior v1 (Spearman -0.48 to -0.76) and more strongly
negatively correlated with relative SASA (-0.53 to -0.83), while v1 is itself
Spearman +0.882 with relative SASA. Direct confirmation: the top eigenvector
decile is 89.7% buried (rASA under 0.20) against 51.4% for all residues and
25.9% for the bottom decile. Graph centrality measures how deep inside the fold
a residue sits. Epitopes are on the outside. The four centralities are also
largely redundant with each other (degree-PageRank Spearman 0.951), so this is
four views of one topology, not four independent chances.

**Why Qiskit was never installed (Tasks 3-6 skipped).** Stated explicitly
rather than waved at: a continuous-time quantum walk is `exp(-iHt)` for `H` the
adjacency or Laplacian of this graph, and quantum PageRank is a
quantum-stochastic process on the same transition matrix. Both are functions of
the same operator the classical centralities summarise, and eigenvector
centrality is literally that operator's dominant eigenvector. A different
functional form applied to the same topology cannot invert the sign of the
underlying structure-function relationship. The residues a quantum walk
concentrates amplitude on are the densely connected core, which the
measurements above show is buried. So the question is answered at the classical
level rather than deferred, and installing a quantum SDK would have spent the
remaining budget re-deriving a known negative. Qiskit, qiskit-algorithms and
qiskit-aer were verified absent from the project venv at the end of the run.

**Task 5's questions, answered classically.** Worth recording because the
answers are sharper than a plain null would have been. Does topology recover the
same residues as v1? No, top-decile Jaccard is 0.000 to 0.018, essentially
disjoint. Does it highlight genuinely new regions? Yes, 56 to 59 residues per
centrality that v1's top decile misses, but those new regions are anti-enriched
for real epitope (1.8% to 7.1% true epitope against an 11.3% base rate).
Topology is therefore genuinely independent of v1 and genuinely wrong, and
independence without a correct sign is worth nothing. Does it help the project's
actual gap, Domain I/III coverage? No, it roughly halves it: best Domain I/III
epitope recall at top decile is 0.096 against v1's 0.173, even though topology
puts 50 to 100% of its top decile inside those domains versus v1's 21%. It aims
at the right domains and the wrong residues within them, the buried cores
rather than the exposed faces. Task 6's fusion test was gated on an
independent, correctly-signed signal, so its precondition failed; blending an
anti-correlated score into v1 at 0.1 or 0.2 weight could only dilute it.

**The near-miss, and catching it.** Eigenvector centrality was the one score
that looked correctly signed on the 5 real HER2 poses (mean epitope percentile
0.614, essentially v1's 0.609), and 100% of its top decile sat in Domains I and
III, exactly the under-covered region the whole post-Phase-9 extension targets.
On a small-n-only reading that is a headline. Probed directly instead, it
dissolved: it beats v1 on 0/5 poses, it barely discriminates residues at all
(mean eigenvector 0.1287 on the 65 union epitope residues vs 0.1250 on
non-epitope, a 3% gap), and the flattering percentile is a per-domain mass
coincidence, because Domains I and III are the structure's two densest
leucine-rich cores, so ranking epitopes above Domain II/IV residues inflates
the percentile with zero within-domain discrimination. n=235 then contradicted
it outright. Logged in full because it is the clearest instance this project
has of the small-n validation risk its own extension success criterion was
written to guard against, and the rule paid for itself: the powered set is the
bar, the 5 HER2 poses are a qualitative check only.

**Verdict: NO-GO.** All three Task 7 GO criteria fail, and the Task 2 topology
gate failed before them. Not framed as a failed phase: the experiment closes a
real open question with measured evidence, and the specific thing now known,
which was only a hypothesis before, is that protein contact-graph topology is
an anti-predictor of nanobody epitope location because topological centrality
measures burial. A future quantum attempt would need a graph whose topology
encodes something other than packing density, for instance a surface-mesh or
exposed-patch adjacency graph rather than an all-residue contact graph. That is
a different experiment with a different premise, and nothing here recommends
it.

**The second thing kept.** Composite Prior v1's physics is now confirmed from
an independent direction. v1 runs Spearman +0.882 with relative SASA while
topology runs negative with it, so v1 already captures the exposure term that
centrality inverts. That check is worth more coming from outside the prior's
own construction than the same check from inside it.

**Disposition, and why nothing merged.** GO was the stated condition for
merging the experiment to main, and GO was never reached, so
`reports/qiskit_feasibility.md` and `experiments/qiskit_feasibility/` stay on
the unmerged `phase15e-qiskit-feasibility` branch. Only the documentation
record lands on main: a 15E status-board row and a Phase 15E subsection in the
post-Phase-9 extension section of the README, plus this log. Nothing deployed
changed. The experiment's own invariant checker reported all 9 protected paths
diff-empty against base commit `e0f49fb` (`submissions/latest.csv`,
`submissions/track_a/**`, `src/her2_numbering.py`, `src/priors.py`, both
`her2_residue_prior*.parquet`, the frozen splits and labels, `models/**`); this
experiment only reads them. `pytest -q` 43/43 green throughout.
