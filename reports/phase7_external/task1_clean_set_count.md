# Task 1 — CLEAN-set count

Source: `data/external/sabdab_nano_summary.csv` (SAbDab2 `all-sd-h-summary`
export, fetched 2026-08-14, server-side snapshot 2026-08-06). See
`data/external/README.md` for provenance.

## Filter funnel

| filter step | chain instances | distinct PDB |
|---|---:|---:|
| all SD-H (nanobody) instances | 4508 | 2391 |
| protein co-complex (antigen_chain present, antigen_type contains PROTEIN) | 3926 | 2112 |
| + deposited after mid-2022 (`date` > 2022-06-30) | 1992 | 1083 |
| + resolution <= 3.5 A (**CLEAN raw**) | 1648 | 925 |

Full table: `reports/phase7_external/clean_filter_funnel.csv`.

Verified the `date` field's meaning directly against RCSB rather than
assuming: cross-checked 4 entries' SAbDab `date` against RCSB's
`rcsb_accession_info.deposit_date`/`initial_release_date` (Task 2's HER2
search surfaced these). SAbDab `date` matches RCSB **deposit_date** exactly
in every case (e.g. 8FFJ: SAbDab date `2022/12/08` = RCSB deposit_date
`2022-12-08`, while RCSB release_date is `2023-02-22`, ~2.5 months later;
9MTE/9MTX: SAbDab dates `2025/01/11`/`2025/01/12` match deposit_date
exactly, while release_date for both is `2025-11-19`, ~10 months later
under embargo). So the mid-2022 cutoff applied here is against true
deposition date, which is exactly what the task asked for — no correction
needed.

**Raw CLEAN co-complex count: 925 distinct PDB entries.**

## Antigen-cluster count (the real external n)

Antigen sequences for all 925 CLEAN candidates were pulled from RCSB's
GraphQL batch API (907/925 resolved — 18 failed chain-letter lookups,
almost certainly auth_asym_id vs SAbDab chain-label mismatches on
multi-entity entries, not missing structures). Clustered with the
project's existing MMseqs2 pipeline (`src/clustering.py::run_clustering_pipeline`,
the same atomic-module approach Phase 1 used to work around this Windows
mmseqs2 build's broken `easy-cluster` workflow script), coverage 0.8,
cov-mode 0, at three identity thresholds:

| identity threshold | distinct antigen clusters | of which chaperone/fiducial-class | target-relevant clusters |
|---:|---:|---:|---:|
| 0.50 | 249 | 16 | 233 |
| 0.40 | 244 | 13 | 231 |
| 0.30 | 232 | 13 | 219 |

Full table: `reports/phase7_external/clean_antigen_cluster_summary.csv`.
Stable across thresholds (~230-ish either way) — not a knife-edge result.

**"Chaperone/fiducial-class" is a real confound worth separating out.**
Inspecting cluster antigen names (`reports/phase7_external/clean_antigen_seq_map.csv`)
shows the two largest clusters at 40% identity are not distinct drug
targets at all: 149 structures share a "mini-Gs / G(s) alpha subunit"
antigen and 90 more share closely related G-protein alpha variants — these
are GPCR cryo-EM structures where a stabilizer nanobody (the Nb35-style
scaffold) binds the G-protein complex as a crystallization/cryo-EM
fiducial, not a drug-discovery target in the HER2 sense. A third large
cluster (59 structures) is "anti-BRIL Fab" chains, another fusion-tag
scaffold. These three plus 10 smaller chaperone-labeled clusters were
matched by keyword (`G(s) subunit alpha`, `BRIL`, `Fab `, `Soluble
cytochrome`, `T4 lysozyme`, etc.) and excluded from the target-relevant
count. Excluding them barely moves the cluster count (244 -> 231 at 40%)
because MMseqs2 had already correctly collapsed all ~330 chaperone
instances into just 13 clusters — the chaperone confound inflates raw
instance counts far more than it inflates cluster counts, which is exactly
why clustering (not raw structure counting) is the right unit here.

**Decisive number: ~231 distinct, post-2022, resolution-adequate,
target-relevant nanobody-antigen co-complex clusters exist in SAbDab-nano.**
This is far above the "single digits / low teens" outcome anticipated going
into this audit — see the Task 4 verdict for what this means for Phase 7's
scope.
