# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-17 — Phase 12 (E12): Composite Prior v2, the one primary improvement bet

**What happened.** Continuing the post-Phase-9 extension straight through
Phase 10 -> 11 -> 12 in one session. Phase 12 is the extension's single
primary improvement bet (SCOPE LIMIT) — build an improved whole-surface
HER2 prior that gives Domains I/III principled nonzero mass, using
generic, ablatable terms rather than assuming any of them help.

**Four candidate terms, ablated on the real Phase 7 external corpus (n=234,
all locally cached from the Phase 7 session — no new downloads needed):**
accessibility (relative SASA), protrusion (a CA neighbor-density proxy,
motivated by this project's own biological-grounding note that nanobody
paratopes are convex/protruding), nb_epitope_propensity (a leave-one-out
residue-type log-odds table learned from the corpus itself, with the HER2
cluster explicitly excluded from the table used to score HER2 — checked
for this leakage risk before building anything, not after), and
camelid_divergence (Phase 11's signal, reused not rebuilt). Method: paired
per-structure delta (PR-AUC minus that structure's own uniform-prevalence
baseline) plus a sign test, the same methodology as every other sign test
in this project.

**First result was a red flag, investigated rather than accepted.** The
very first pass appeared to show ALL FOUR terms failing badly — mean
PR-AUC below the "baseline." Before writing that up as a negative result,
checked the numbers: one structure (8GZ3) had zero standard-residue-
mappable antigen positions, so its prevalence was `n_epitope/0 = inf`, and
that single `inf` silently poisoned the mean-baseline computation used to
gate every term's weight. Fixed two ways: excluded the degenerate
structure before any aggregate touches it, and replaced the fragile
"pooled mean vs pooled mean" comparison with the paired per-structure
delta + sign test this project already trusts elsewhere. Corrected result:
**all four terms clear significance** (accessibility p=9.0e-63, protrusion
p=8.8e-49, nb_epitope_propensity p=1.1e-34, camelid_divergence p=4.5e-6 on
its n=94 subset). Worth remembering: a "clean negative result" that looks
too uniform across independently-computed terms is itself a signal to
check the harness before trusting the science.

**A genuinely interesting camelid-divergence wrinkle.** Phase 11's own
test (mean divergence rate, epitope region vs. whole-chain background) did
NOT reach significance (p=0.294). This session's PR-AUC-framed test — does
divergence work as a per-residue *ranking* signal — DOES, on the exact
same n=94 structures (p=4.5e-6). Not a contradiction to paper over: the two
tests measure different things (a raw rate contrast vs. full ranking
utility), and PR-AUC is the more decision-relevant of the two here because
it is this project's own scored metric (gate G5). Reported both results
plainly rather than picking the flattering one.

**A second real methodological catch, before the first Composite Prior v2
was accepted.** Built v2 by blending the four gated terms' raw PR-AUC
deltas (0.01-0.06) directly as weights against `composite_prior_static`'s
weight of 1.0. Before writing this up as "Domain I/III now covered,"
checked the actual practical effect: top-30/65/100-ranked-residue domain
distribution and real-epitope-catalog recall (Phase 10's 65-residue
catalog) were IDENTICAL between v1 and this first-pass v2 — the new terms'
weights were simply too small, two orders of magnitude below the base
term, to move a single residue's rank. A real design flaw, caught before
shipping rather than reported as a result. Fixed with a documented,
still-reasoned (not fit to HER2 ground truth) rule: `composite_prior_static`
keeps a fixed 0.5 weight; every gated term splits the remaining 0.5
proportional to its own mean delta relative to the other gated terms. This
produced a real, if modest, effect: Domain III appears in the top-65 for
the first time (0 -> 3 residues) and grows in the top-100 (6 -> 9);
real-epitope recall at top-100 rises 14 -> 16 of 65. At the tightest
cutoff (top-30) there is still no visible change — an honest limit of
keeping half the weight with the one term that has real HER2 ground-truth
backing (Phase 9), which was a deliberate DO-NO-HARM choice, not an
oversight.

**Net assessment.** The methodology is sound and the individual terms are
real, statistically significant signal on a properly-powered corpus — but
the practical uplift on HER2 itself, once blended conservatively, is
modest, not transformative, and this is reported as such rather than
oversold. Two separate design flaws were caught by checking the actual
downstream effect before writing up a result, not by assuming the
statistics implied the intended outcome — a discipline worth naming
explicitly since it's exactly the kind of thing that's easy to skip under
time pressure. Composite Prior v2 is written to a new file
(`her2_residue_prior_v2.parquet`) and does not touch the deployed v1 prior
or `submissions/latest.csv`; it is NOT yet validated for deployment — that
is Phase 13E's job, against the properly-powered n=232/235 set specifically,
per DO-NO-HARM.

Committed and pushed in two commits (Phase 12 deliverables, README status
sync). `her2_numbering.py` untouched, frozen splits/labels/v1-prior
read-only, `pytest -q` 43/43 green throughout.
