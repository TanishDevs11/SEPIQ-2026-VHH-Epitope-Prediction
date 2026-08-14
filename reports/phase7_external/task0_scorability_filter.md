# Task 0 -- scorability filter on the CLEAN set (2026-08-14, external-validation build)

The prior audit session's 231-distinct-antigen-cluster count
(`task1_clean_set_count.md`) only checked metadata: a protein antigen
chain was *present* in SAbDab-nano's summary table. It never opened a
structure file, so it could not know whether the actual interface was
resolved well enough to define a real epitope. This task downloads the
real coordinates for every one of the 907 sequenced CLEAN candidates and
checks that directly.

## Method

For each candidate (`src/external_validation/structures.py` +
`src/external_validation/scorability.py`):

1. Download real coordinates from RCSB (legacy PDB format first, mmCIF
   fallback for entries too large for the legacy format).
2. Parse the antigen chain and the VHH (`Hchain`) chain.
3. Compute the TRUE epitope: real heavy-atom <=4.5 A contacts between the
   antigen and VHH chains, reusing `src/priors.py::compute_contact_residues`
   unmodified (the same function that built the 1N8Z/1S78 HER2 footprints -
   antigen-agnostic by construction, so no reimplementation risk).
4. **Scorable** requires all three: VHH chain has >=80 resolved CA
   (a near-complete V-domain, not a fragment); antigen chain has >=30
   resolved CA; the resulting contact set has >=3 residues (a real,
   non-trivial epitope, not a single crystallographic-contact artifact).
5. Antigen chains longer than 2500 residues were skipped outright
   (`SKIPPED_TOO_LARGE`) rather than attempted - all 8 are the Ryanodine
   receptor/RNA-polymerase-L tail already flagged as an outlier in the
   original audit's Task 3 compute-feasibility note.

## Result

| filter step | n |
|---|---:|
| CLEAN candidates with a resolved antigen sequence (prior audit) | 907 |
| Scorable (real epitope definable) | **875** (96.5%) |
| Failed: too large to attempt | 8 |
| Failed: chain too fragmentary (VHH or antigen) | 13 |
| Failed: chain-letter mismatch between SAbDab metadata and the downloaded file (`KeyError`) | 8 |
| Failed: true epitope too small/undefined (<3 contact residues) | 7 |

Full manifest: `scorability_manifest.csv` (907 rows, one per candidate,
with failure reason where applicable).

## Re-clustering the survivors: the true statistical n

Reused the prior session's MMseqs2 antigen-cluster assignment (40%
identity threshold - cluster *membership* among a fixed sequence set does
not change by dropping some members, so this was not recomputed) and
counted how many of the original 244 clusters still have >=1 scorable
member, picking one scorable representative per surviving cluster.

**TRUE SCORABLE DISTINCT-ANTIGEN-CLUSTER N = 235** (of 244 original
clusters - only 9 clusters lost every single member to scorability
failure). Applying the same chaperone/fiducial-class exclusion the prior
audit used (GPCR cryo-EM stabilizer scaffolds like mini-Gs alpha subunit,
not genuine drug-discovery targets): **222 target-relevant scorable
clusters** (13 of the 235 are chaperone-class, matching the prior
session's finding that this confound clusters into very few groups despite
touching hundreds of raw structures).

Full representative list: `scorable_cluster_representatives.csv`.

**Honest read: this filter barely moved the number.** Going in, this task
was scoped expecting scorability to meaningfully shrink 231 toward a
smaller true n ("even ~half is fine" per the task brief). It didn't -
875/907 individual structures and 235/244 clusters survived. SAbDab-nano's
post-2022 nanobody co-complexes are, on the whole, well-resolved at the
interface; the metadata-level filter from the prior session was already a
good proxy for scorability, not an overestimate. The true statistical n
for the next stage (epitope-recovery scoring) is **235 distinct antigen
clusters (222 excluding the chaperone-class confound)** - still comfortably
above the >=15 threshold the STATISTICAL verdict was scoped against.

## Scope note

Per instruction, this session stops after Task 0. Tasks 1-4 (the
epitope-recovery harness, CLAIM A/B/C scoring, and consolidation) are
scaffolded in code (`src/external_validation/harness.py`,
`claim_a.py`, `claim_b.py`, `her2_alignment.py`) but **not run** this
session - that is the next session's job, starting from
`scorable_cluster_representatives.csv` as the frozen input list.
