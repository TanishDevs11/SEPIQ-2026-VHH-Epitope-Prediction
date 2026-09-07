# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-17 — Phase 11 (E11): camelid-divergence prior tested, NOT confirmed

**What happened.** Continuing the post-Phase-9 extension immediately after
Phase 10 (E10), ran Phase 11 (E11) — the camelid-divergence prior test,
CONDITIONAL on G10 per the plan. G10's verdict from Phase 10 (CONDITIONAL
GO: immunogen assumed to be the full HER2 ECD, labelled as an assumption,
not confirmed) was enough to proceed rather than cut the phase.

**Scope correction found before writing any code.** The camelid-divergence
hypothesis — does a camelid's own immune system preferentially raise
paratopes against regions of an antigen that differ from the camelid's own
version of that protein — only means anything for antigens that ARE
human/mammalian proteins with a camelid ortholog to compare against. A
viral or bacterial antigen is already 100% foreign; there's no divergence
gradient to test. So the plan's own stated scoring population (the Phase 7
n=232/235 external cluster set, unrestricted) was wrong for this specific
test — checked before committing effort, not assumed. Filtering to
human-origin antigens gave 115 of 235 scorable clusters; further real
UniProt/ortholog resolution (RCSB SIFTS mapping for the antigen chain's
UniProt accession, gene name lookup, then a live Vicugna pacos [alpaca]
ortholog search in UniProt) narrowed this to **94 structures with an
actual resolvable ortholog** — a real, still well-powered n, comparable to
Phase 6's per-competitor sample sizes.

**General test (n=94, statistically powered).** Built
`src/phase11_camelid_divergence.py`, reusing `src.priors.compute_contact_residues`
for the true epitope (unmodified) and the same pairwise-alignment method
`her2_alignment.py` already established (BLOSUM62, affine gaps) generalized
to any antigen-vs-ortholog pair. Per structure: real heavy-atom epitope,
real pairwise alignment against the live-fetched camelid ortholog sequence,
per-residue divergent/conserved verdict, `delta` = epitope divergence rate
minus whole-chain background divergence rate. Sign test across all 94
structures (same methodology as every other sign test in this project):
**51 positive, 40 negative, 3 tied, mean delta +0.050, p=0.294.**
**NOT CONFIRMED** — directionally right, nowhere near significant. Reported
plainly, not rounded up, matching Phase 6 (embedding comparison) and Phase
7 (A8-vs-A9 docking thesis)'s precedent for a real trend that doesn't clear
the bar.

**HER2-specific check (qualitative, using Phase 10's 5-pose catalog).**
Fetched the one Vicugna pacos ERBB2 UniProt entry (`A0A6I9IK38`, unreviewed
TrEMBL — the alpaca genome's automated annotation, not manually curated,
worth remembering as a caveat on precision) and aligned it against the
official P04626 full-length ECD sequence directly (no offset needed — the
construct sequence up to residue 624 IS P04626[1:624] verbatim, per G2b).
92.3% identity. The real epitope catalog from Phase 10 sits at **15.4%
divergence vs. 7.7% background — roughly double.** Neither known mAb
footprint shows this (trastuzumab ~background, pertuzumab actually below
background). And a striking correlational pattern: **Domain I is both the
single most divergent ECD domain (10.8%, vs. 2.4-7.9% for the other three)
and the domain every one of Phase 10's 5 real VHH poses touches.** Genuinely
interesting, but explicitly flagged as not independent statistical
evidence — 65 pooled residues across 5 non-independent poses sharing one
antigen is exactly the qualitative-sanity-check role the plan assigned it.

**Net assessment / decision for Phase 12E.** Camelid-divergence is not a
validated feature and must not be reported as one. The properly-powered
general test failed to clear significance. The suggestive HER2-specific
pattern (2x enrichment, Domain I correlation) is worth carrying forward,
but only as one candidate ablation term in Phase 12E's improved prior —
exactly as the plan always intended ("each term is ablated individually...
report which help"), not as a pre-validated building block. This keeps
faith with the extension's DO-NO-HARM discipline: a term that hasn't
earned its place through ablation doesn't get folded into Composite Prior
v2 by assumption.

Both Phase 10 and Phase 11 outputs, plus the README status-board syncs,
are committed and pushed in separate, immediately-pushed commits.
`her2_numbering.py` untouched, frozen splits/labels/prior read-only,
`pytest -q` 43/43 green throughout.
