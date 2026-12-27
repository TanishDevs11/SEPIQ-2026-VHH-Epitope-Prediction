# SEPIQ 2026: VHH Epitope Prediction

Blind prediction of HER2 epitopes from VHH (nanobody) sequences, for the [SEPIQ VHH-Epitope-Prediction Challenge 2026](https://sepiq.uk/).

**Authors:** Tanish.N , Hemalakshmi.P

**Tracks:** A (residue-level epitope probabilities, primary) and B (atomic-level complex structures, secondary)

**Status:** Phase 1 complete — EDA, MMseqs2 clustering, and the frozen cluster-aware split are done (`data/processed/splits.parquet`). Phase 2 complete — baseline-differenced competition labels are done (`data/processed/labels.parquet`). Phase 4 (classical ML baseline) complete out of table order, ahead of Phase 3 (composite HER2 prior, still not started): handcrafted + ANARCI/IMGT CDR-region features, a 7-model classical sweep with cluster-grouped CV, SHAP, and a generalization probe are done (`reports/phase4/`) — see status board for the reasoning and the RabMAb go/no-go call. Phase 6 (embedding comparison) complete, also ahead of table order: ESM-2 150M embeddings generated and benchmarked against the Phase 4 baseline with a noise-aware sign test and a distance-decay probe (`reports/phase6/`) — no consistent mean-level win, a narrow real far-training-distance signal for two of three competitors with one model family, and a DEFER recommendation on Phase 5 (domain-adaptive pretraining) as a result. Phase 3 (composite HER2 prior) and Phase 8A (structural modelling, Route B only) now done, also out of table order, ahead of Phase 5/7/9: a real composite HER2 prior from 1N8Z/1S78 contacts, a retrained-and-checkpointed bin classifier producing the first real (non-null) Track A submission, NanoBodyBuilder2 structure ensembles for 15 clones, and the central competition-assay-bridge thesis test (restraint-guided vs. unrestrained docking, A9 vs. A8) are all done (`reports/phase7/`) — the thesis is **not confirmed** in the far-training-distance bucket that matters most (a real, reportable negative-leaning result, not a clean win); see status board and `reports/phase7/README.md` for the full verdict. Phase 7 external validation is now **done** (2026-08-14): a feasibility audit (verdict STATISTICAL, 235 scorable CLEAN antigen clusters) was followed same-day by actually building and running the scoring pipeline across three separated claims — CLAIM A (n=232 real external complexes, restraint-guided docking beats blind, sign-test p=0.007, the properly-powered generalization result Phase 8A's n=3-7 test couldn't give), CLAIM B (the real HER2 case study on 9MTE/9MTX's 3 VHHs, honest and mostly negative — 2 of 3 bind a domain this project's structural supervision has no information about), and CLAIM C (the competition-assay bridge itself, stated as untestable with any external data found, not silently assumed by A or B) — see `reports/phase7_external/README.md`. Phase 8B (uncertainty estimation) is now **done** (2026-08-15): route disagreement (Jensen-Shannon divergence between the composite prior, bin-to-footprint, and unrestrained-docking routes) is validated as a directional out-of-coverage detector against real ground truth for the first time — the one known covered real case (47D05) has the lowest disagreement of all 8 targets (5 blind + 3 real) and both known out-of-coverage cases sit above it — feeding a reasoned (median-split, not fit to n=3) HEDGE/TRUST routing rule that gets all 3 real cases right, though the hedge counterfactual shows ~zero net PR-AUC change on them for an informative reason (see status board) — see `reports/phase8b/README.md`. Phase 9 (fusion and calibration) is now **done** (2026-08-15): the plain `composite_prior` alone beats `bin_to_footprint`, both docking arms, and a reasoned (never fitted to the 3 real cases) fusion on every real HER2 ground-truth case available, so it is the sole deployed route in the regenerated `submissions/latest.csv` — the honest headline of the phase is that neither docking arm even clears a trivial SASA-exposure baseline on real ground truth, per the full ablation ladder — see `reports/phase9/README.md`. **G2b (HER2 residue numbering) is now CLOSED** (2026-08-16): the organizers emailed the exact HER2 antigen construct (UniProt P04626, full-length numbering including the signal peptide, ECD residues 1-624 plus an excluded C-terminal His tag) — the composite prior, docking, Phase 8B, and Phase 9 were all rebuilt/rerun on the corrected numbering after an offset audit found 1N8Z/1S78 use MATURE numbering (a verified uniform +22 offset), and every real-ground-truth conclusion above was re-checked and holds — see `reports/g2b_closure.md`. **The same organizer email moved the submission deadline out 1-2 months**, opening a post-Phase-9 extension: Phase 9's fusion is frozen as the validated fallback (do-no-harm), and the next work targets the Domain I/III coverage gap Phase 7 external validation exposed — 2 of the 3 real HER2-nanobody cases (CLAIM B) bind a region (Domain I/III) the structural prior has zero information about, since it is built only from trastuzumab (Domain IV) and pertuzumab (Domain II) footprints. **Phase 10E (external HER2 ground-truth expansion) is now done** (2026-08-17): no new HER2-nanobody PDB depositions exist, but the usable epitope catalog expanded from 3 to 5 real VHH-HER2 poses, quantifying the headline gap Phase 7 first spotted — 80% of pooled real epitope mass sits in Domain I/III, which the current footprint prior has ~zero coverage for — and gate G10 (immunogen construct) is strengthened to a CONDITIONAL GO for Phase 11E, though still not fully closed. **Phase 11E (camelid-divergence prior) is now also done** (2026-08-17): the general, statistically-powered test (n=94 human-origin external structures with a resolvable alpaca ortholog) does **not** confirm the hypothesis (sign test p=0.294, directionally positive but not significant); a HER2-specific qualitative check is more suggestive (real epitopes ~2x background divergence from camelid self, concentrated in Domain I, which is also the most divergent ECD domain) but is not independent statistical evidence. Camelid-divergence is therefore not a validated feature on its own — but it, alongside accessibility/protrusion/nb_epitope_propensity, all cleared significance as PR-AUC ranking terms in Phase 12E, which built Composite Prior v2 from them. **Phase 13E then re-evaluated v2 and returned NO-GO** (2026-08-17): on the primary n=234 external corpus, v2's blending recipe does not beat the single best solo term or a naive average; on the 5 real HER2 poses, scored with Phase 9's own per-case metric, v2 is actually *worse* than the deployed prior on average (2 real losses outweigh 3 small wins). **`submissions/latest.csv` and the deployed prior are unchanged** — DO-NO-HARM held, closing the E10-E13 improvement-bet arc with an honest negative result rather than a forced win. See [`reports/phase10_domain_coverage/README.md`](reports/phase10_domain_coverage/README.md), [`reports/phase11_camelid_divergence/README.md`](reports/phase11_camelid_divergence/README.md), [`reports/phase12_improved_prior/README.md`](reports/phase12_improved_prior/README.md), [`reports/phase13_reevaluation/README.md`](reports/phase13_reevaluation/README.md), and the Status board / Post-Phase-9 Extension subsection of §4. **Track A opened 2026-09-01** (closes 31 Oct 2026) and the official format is now released, so an endgame readiness audit was run (2026-09-12, read-only, nothing deployed touched): the organizers' 5F7L Voronota-LT worked example was reproduced exactly and, checked for real against 1N8Z/1S78, our simpler binary contact cutoff is a strict subset whose few misses are already absorbed by the deployed spatial-dilation footprint — no past conclusion changes. The IE-score log-base correction (ln to log10) is confirmed to be a wording fix only, not a value change. Direct evidence on the current 3-clone blind set (ONU11/13/23) points to ONU23 (and, less confidently, ONU11) binding the uncovered Domain I/III, opposite to what the deployed submission's own hedge routing assumes. **Phase 14E (final submission) remains blocked**, now for a concrete, non-numbering reason: the deployed submission's schema, file structure, and HER2-only scope do not match the official per-clone template, which also scores the VHH/paratope side — see `reports/final_readiness_audit.md`.

**Plan version:** 3.0

---

## Table of contents

- [What this is](#what-this-is)
- [Track B (`track_b/`)](#track-b-track_b)
- [The core idea](#the-core-idea)
- [Quickstart](#quickstart)
- [Repository layout](#repository-layout)
- [Status board](#status-board)
- [Hard gates](#1-hard-gates)
- [Biological grounding](#2-biological-grounding)
- [Standing principles](#3-standing-principles)
- [Phase plan](#4-phase-plan)
- [Ablation ladder](#5-ablation-ladder)
- [Model registry](#6-model-registry)
- [Research log](#7-research-log)
- [Timeline](#8-timeline)
- [Risk register](#9-risk-register)
- [Publication realism](#10-publication-realism)
- [Minimum viable path](#11-minimum-viable-path)
- [What good looks like](#12-what-good-looks-like)
- [Data and licensing](#data-and-licensing)

---

## What this is

The challenge asks: given a VHH sequence, which residues of the HER2 extracellular domain does it contact?

The available data is roughly **1.84 million VHH sequences**, a labelled binder / non-binder subset against HER2, and competition assay data against known antibodies such as trastuzumab and pertuzumab. Seven blind VHHs are scored.

Note that ratio. 1.84 million training sequences, 7 scored targets. Representation learning has abundant data; final scoring has almost none. Every design decision in this repository follows from that asymmetry, including the emphasis on uncertainty estimation and the deliberate preference for robustness over marginal validation gains.

This repository is structured as a research project rather than a competition entry. The intent is that it produces defensible findings whether or not it places well, since with n=7 the final rank is substantially luck.

---

## Track B (`track_b/`)

A second, self-contained pipeline lives in `track_b/`. It is separate from
everything above, which is Track A and frozen.

### What Track B officially is

Submit **predicted three-dimensional atomic structures** of antigen–VHH
complexes, assessed by CAPRI Round 66 using **DockQ** (d1 = 8.5 Å,
d2 = 1.5 Å), across three targets — **381, 382, 383**, "three targets
corresponding to three different nanobodies binding to the same protein",
up to 100 models per target.

Sources: [sepiq.uk/guideline](https://sepiq.uk/guideline),
[CAPRI Round 66](https://www.ebi.ac.uk/pdbe/complex-pred/capri/round/66/).

### What this folder is — and is not

A **sequence → binder / non-binder classifier** trained on the released SEPIQ
2026 Track B training table (AVIDa-hHER2).

**It is not an official Track B submission, and it cannot become one.** The
released table carries, per clone, one amino-acid sequence, NGS read counts,
two enrichment scores, a label and 93%-identity cluster metadata. It has **no
antigen coordinates, no antigen sequence column, and no residue-level
labels** — its finest resolution is one number per clone. So it cannot train
either official task, and no transformation of the table changes that. In the
[three-tier framing](#three-tiers-of-supervision) it is **Tier 2**: it learns
what makes a HER2 binder and feeds a representation.

Two further facts, recorded rather than worked around: **no Track B submission
deadline was ever published** by SEPIQ (CAPRI R66's own window closed
2026-11-20 and registration is closed), and **CAPRI registration for this
project is not confirmed**.

The G7 submission gate is **`BLOCKED`, not failed**, for two reasons outside
this repository. First, the submission contract in `track_b/SPEC.md` §10 still
has two `UNKNOWN` fields: the file-naming pattern and the exact `HEADER`
target token. Second, and decisively, the deliverable is 3D complex
coordinates while this pipeline produces per-sequence probabilities, so G7
**stays blocked even once the format is fully known**. `BLOCKED` never counts
as a pass, but unlike a `FAIL` it does not halt the gate run, so the hygiene
(G8) and reproducibility (G9) gates still run after it. The submission writer
(`track_b/src/sepiq_b/submit/writer.py`) refuses to emit any file that claims
to be a Track B entry.

Full write-up with a source URL per claim: **`track_b/reports/task_mismatch.md`**.
Sourced task specification, with `UNKNOWN` wherever a value was not found:
**`track_b/SPEC.md`**.

### Data

| | |
|---|---:|
| Clones in the released table | 1,843,875 |
| Labelled (used for supervision) | 19,367 |
| — binders (`Yes`) | 7,316 |
| — non-binders (`Not`) | 12,051 |
| Excluded as `non-sig.` / `noise` | 1,824,508 |

**The data is not in this repository and must not be added to it.** It is
gated, and the dataset licence forbids redistribution. `track_b/data/`,
`track_b/artifacts/` and `track_b/cache/` are gitignored, and that is
load-bearing: a pre-commit hook, the G8 gate and `tests/test_hygiene.py`, all
built on `sepiq_b/hygiene.py`, refuse any `.csv/.parquet/.tsv/.npy/.pt/.pkl`
under `track_b/`, any file over 5 MB, and any Hugging Face or OAuth
token-shaped string. G8 also checks every commit in git history for data
paths and keeps sequence-shaped text out of `track_b/reports/`.

To obtain it: request access to
[`sepiq-2026/SEPIQ-2026-training-data-Track-B`](https://huggingface.co/datasets/sepiq-2026/SEPIQ-2026-training-data-Track-B)
(manual approval), authenticate with `hf auth login` — never pass a token on a
command line — then `cd track_b && make data`. In CI only, supply the token as
a secret `HF_TOKEN` environment variable instead; an `export`ed token lands in
shell history (and in PowerShell's `ConsoleHost_history.txt` on Windows).

> **Data-use notice.** Use the dataset only for SEPIQ Challenge participation
> and related approved non-commercial research; do not redistribute, rehost,
> sell, publish, or share the dataset or substantial subsets of it; cite or
> acknowledge SEPIQ/COGNANO where applicable. Training data provided by
> **COGNANO, Inc.** through the **SEPIQ** consortium.

### Evaluation honesty: the split is the result

The corpus ships a `Cluster` column (greedy centroid clustering at 93%
identity). Grouping cross-validation folds by it is **not** sufficient, and
that was measured rather than assumed: greedy centroid assignment is not
transitive, so two sequences can each sit below 93% identity to their own
centroid while being well above 93% identical to *each other* — landing in
different clusters, and so in different folds.

The fix is to group by **single-linkage connected components at ≥93%
identity** (`track_b/src/sepiq_b/linkage.py`), the transitive closure of the
relation, which makes the near-duplicate rate **zero by construction**. On
this corpus it does not degenerate: 8,438 components, the largest holding 947
rows (4.89%), which fits inside a 1/5 fold.

Same models, same seed, same 8,651 sequence-only features — the fold grouping
is the only difference (AUPRC; full tables in
**`track_b/reports/split_comparison.md`**):

| | `released_cluster` | `linkage` |
|---|---:|---:|
| Validation rows with a ≥93%-identical training neighbour | **46.29%** | **0.00%** |
| `majority` (prevalence floor) | 0.3777 | 0.3777 |
| `length_only` | 0.3815 | 0.3869 |
| `logistic_aac` | 0.6366 | 0.5651 |
| `lightgbm` | 0.9661 | **0.8000** |
| *1-NN lookup, no fitting* | *0.9204* | ***0.5107*** |

The 1-NN lookup copies the label of the most similar training sequence and
fits nothing, so its score measures how much of the task is answerable by
recall. It collapses — MCC 0.8511 → 0.0000 — which is the leak being removed.
LightGBM falls much less, so **its margin over memorisation grows from +0.046
to +0.289**: on the leaky split it looked excellent and was mostly recalling;
on the clean split it looks worse and is mostly learning.

Headline, clean split: **AUPRC 0.8000, AUROC 0.8330, MCC 0.4800**, balanced
accuracy 0.7472, fold std 0.0330, against a 0.3777 prevalence floor and the
0.5107 lookup. Shuffled-label control sits at chance on both splits
(0.4993 ± 0.0061 and 0.4987 ± 0.0063), which is what licenses reading either.

### Gates

Gates run before models and write `track_b/reports/gates.{md,json}`. A
`FAIL` halts the run; a `BLOCKED` gate is reported but does not halt it (exit
codes: `track_b/README.md`).

<!-- TRACK_B_GATES_START -->
<!-- Generated by track_b/scripts/update_readme_gates.py from track_b/reports/gates.json and GATE_SEQUENCE. Do not edit by hand. -->

**Gates: 10 of 10 implemented · 4 PASS · 5 WARN · 1 BLOCKED · 0 FAIL · 0 not implemented**
(real-data run 2026-12-10 08:48:18 UTC, `data_tag: REAL`)

`█████████▒` 9/10 completed · 1 blocked

| Gate | Name | State | Status | What it measured / why |
|---|---|---|---|---|
| G0 | Spec & access | ✅ Completed | `WARN` | task mismatch (released corpus ≠ official deliverable); Track B window `CLOSED`; HF access OK — flagged: `spec.task_mismatch`, `spec.track_b_deadline`, `spec.track_a_deadline` |
| G1 | Schema & integrity | ✅ Completed | `WARN` | 1,843,875 × 36; 7 card columns renamed in the files; 104 `Cluster_size` mismatches — flagged: `n_cluster_size_mismatches` |
| G2 | Label consistency & leakage | ✅ Completed | `WARN` | `label` reproducible from the two IE-score columns at **100.0000%** (they stay forbidden as features); read-count-only AUROC 0.605 — flagged: `total_only_auroc` |
| G3 | Split integrity | ✅ Completed | `WARN` | 0 shared groups, 0 shared sequences, **0.0% near-duplicates**; MinHash proxy max 0.953 — flagged: `max_identity_proxy` |
| G4 | Sanity & null models | ✅ Completed | `PASS` | shuffled-label AUROC 0.4993; strongest baseline logistic_aac (AUPRC 0.5651) |
| G5 | Performance | ✅ Completed | `PASS` | AUPRC 0.8000, margin +0.2349 over the strongest baseline; fold std 0.0330 |
| G6 | Calibration & robustness | ✅ Completed | `WARN` | ECE 0.2344 → 0.0293 (isotonic); max subgroup lift drop 52% — flagged: `max_relative_auprc_lift_drop` |
| G7 | Submission format | ⛔ Blocked | `BLOCKED` | SPEC.md §10 contract has `UNKNOWN` `filename_pattern`, `pdb.header_target_pattern`; deliverable is `atomic_complex_structure` (3D coordinates, DockQ) and this pipeline makes per-sequence probabilities, so it stays blocked even once the format is known; writer refuses |
| G8 | Repo hygiene & licence | ✅ Completed | `PASS` | 381 tracked files: 0 data files, 0 over 5 MB, 0 token shapes; 0 data paths in history; `.gitignore` present and effective; 0 sequence runs in reports, 0 exact dataset-sequence matches; Track A files changed since pre-Track-B baseline: 0 |
| G9 | Reproducibility & provenance | ✅ Completed | `PASS` | OOF rerun max abs diff 0 (bit-for-bit); raw SHA-256 matches 3/3 records; 0 version-pin mismatches; seed 20261129, LightGBM deterministic; licence: provenance recorded, 0 held-out-target URLs in code |

- **✅ Completed**: implemented and run on real data with status `PASS` or `WARN`.
- **⛔ Blocked**: implemented and correct, but cannot pass for a reason outside this repository (status `BLOCKED`). Never counted as a pass, and it does not halt later gates.
- **❌ Failed**: implemented, status `FAIL`. A FAIL halts the gate run.
- **⏳ Remaining**: not implemented as a gate yet; the last column says why.

A `WARN` means the gate ran and found something worth knowing, not that it failed. A `BLOCKED` gate is not a failure either, but it is not a pass.

How to refresh (from `track_b/`): `python scripts/run_gates.py --data-source hf`, then `python scripts/update_readme_gates.py`.
<!-- TRACK_B_GATES_END -->

Commands, all from `track_b/`:

```bash
make data                                      # download the gated corpus
python scripts/make_mock_data.py               # synthetic corpus, no access needed
python scripts/run_gates.py --data-source hf   # or --data-source mock
python scripts/build_linkage_groups.py         # components + size distribution
python scripts/run_baseline.py --data-source hf
python scripts/compare_splits.py OLD.json NEW.json
python scripts/run_esm2_experiment.py --plan-only   # embedding cost, no download
pytest -q                                      # 481 tests
```

Every number produced from the mock corpus is labelled `MOCK` wherever it
appears and is a pipeline smoke test, never evidence about the task.

### Status and next steps

- **Done:** data verified byte-for-byte, schema mapped to the real headers,
  leakage enforcement, leak-free split, all ten gates G0–G9 on real data
  (G7 `BLOCKED` by design, see above), first honest baseline, and
  bit-for-bit reproduction of its out-of-fold predictions (G9).
- **Tried, not adopted:** **frozen, mean-pooled** embeddings from
  `facebook/esm2_t12_35M_UR50D` — the *smallest* ESM-2 checkpoint, 136 MB,
  pinned revision — as features for four variants pre-registered before any
  model ran (`track_b/reports/esm2_preregistration.md`). None met the
  registered criterion: the embeddings alone are *worse* than the handcrafted
  baseline (AUPRC 0.657 / 0.694 vs 0.800), and concatenating them with the
  handcrafted features or rank-averaging is *indistinguishable* from it
  (Δ −0.003 and −0.013, paired 98.75% intervals spanning 0). All four
  shuffled-label controls at chance. `features.plm` stays off; full table and
  the scoped claim in **`track_b/reports/esm2_results.md`**.

  The claim is exactly that wide: *this representation* does not help on this
  split. **Not tested:** larger checkpoints, fine-tuning, per-residue or
  CDR-restricted pooling, and attention- or contact-derived features. A
  recorded *hypothesis* (untested) for why mean-pooling fares badly here is
  that a VHH's near-constant framework dominates the sequence length, so one
  mean over all residues dilutes the CDR variation that decides binding; the
  framework-to-CDR length ratio was **not measured**. Those alternatives would
  each be a *different* experiment needing its own pre-registration, not a
  retry — none is planned. This points the same way as Track A's Phase 6
  without replicating it: Phase 6 used the 150M checkpoint with CDR3 ⊕
  whole-sequence pooling on the same rows under a different framing.
- **Not attempted:** true Track B — 3D complex structure prediction. It is not
  trainable from the released table, and the submission window is closed.

---

## The core idea

A binder / non-binder classifier answers "does it bind," not "where." The submission requires "where." One mechanism closes that gap:

> **Competition assays are the strongest epitope supervision in the dataset.**

A VHH that competes with trastuzumab occupies or occludes the trastuzumab footprint on HER2 domain IV. A VHH competing with pertuzumab implicates the pertuzumab footprint on domain II. Both footprints are known at atomic resolution from published co-crystal structures. Competition data therefore converts a subset of clones from "binder" into "binder at approximately this location."

<p align="center">
  <img src="reports/figures/her2_domain_schematic.png" alt="Schematic of the HER2 extracellular domain showing the Trastuzumab (domain IV), Pertuzumab (domain II), and unlocalized RabMAb competition footprints" width="480">
</p>

<p align="center"><sub>Schematic, not a structure render — domain boundaries and PDB footprints (1N8Z, 1S78) are illustrative, matching S2.2 below; RabMAb has no known co-structure. Generated by <code>src/her2_schematic_figure.py</code>.</sub></p>

**This thesis is conditional on gate [G3](#1-hard-gates).** Until the released data is inspected, every phase depending on competition labels is provisional. If G3 fails, the project pivots to the documented structure-first fallback rather than forcing the hypothesis.

### Three tiers of supervision

| Tier | Data | Volume | What it teaches |
|---|---|---|---|
| **1. Epitope supervision** | Competition-labelled binders | Smallest | Sequence-to-location mapping. The only tier directly supervising the scored task. |
| **2. Binding supervision** | All binder / non-binder labels | Large | What makes a HER2 binder: CDR usage, paratope physicochemistry, framework tolerance. |
| **3. Unlabelled sequence** | Full 1.84M corpus | Enormous | VHH sequence statistics, CDR3 grammar, framework covariation. Self-supervised. |

Tier 3 shapes the representation, Tier 2 shapes the encoder through an auxiliary head, Tier 1 supervises the output head.

### Pipeline

```
1.84M VHH corpus
    -> [Tier 3] domain-adapted protein LM
    -> [Tier 2] binder-aware encoder (auxiliary head)
    -> [Tier 1] epitope bin classifier
    -> HER2 composite structural prior
    -> restraint-guided structural refinement
    -> fusion + calibration + uncertainty routing
    -> per-residue probabilities   (Track A)
    -> ranked complex structures   (Track B)
```

One pipeline, two submissions.

### Design constraints

1. Seven scored VHHs. Variance dominates. Optimise for robustness.
2. Correct subdomain on 5 of 7 beats perfect calibration in the wrong region.
3. Nothing expensive is computed twice, and nothing expensive is computed on data that does not need it.
4. A format-valid submission exists from week 1 onward and never lapses.
5. Every claim in the final report is reproducible from a frozen artifact.

---

## Quickstart

### Requirements

- Python 3.11
- MMseqs2 (clustering)
- A CUDA GPU for embedding and adaptation phases (CPU is sufficient for Phases 0 to 4)
- Optional: local HADDOCK or ClusPro access for Phase 8A

### Install

```bash
git clone <repo-url> SEPIQ2026
cd SEPIQ2026

# environment
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt

# external binaries
conda install -c conda-forge -c bioconda mmseqs2
# ANARCI requires HMMER
conda install -c bioconda hmmer
```

**Windows without conda:** this is what Phase 1 actually used. Download the
static build from the [MMseqs2 releases page](https://github.com/soedinglab/MMseqs2/releases)
(`mmseqs-win64.zip`) and extract to `tools/mmseqs/` (gitignored). Its
`cluster`/`easy-cluster`/`linclust` workflow commands are broken on at least
this Windows build (they self-execute an embedded shell script whose
`$MMSEQS` self-reference hard-codes an unwritable `/usr/bin/mmseqs` path,
confirmed and documented in `src/clustering.py`'s `KNOWN_ISSUES`) — drive
the atomic modules (`createdb`/`prefilter`/`align`/`clust`/`createtsv`)
directly, as `src/clustering.py::run_clustering_pipeline()` does, rather
than the workflow commands.

**Windows without conda (ANARCI/HMMER):** `conda install -c bioconda hmmer`
above does not work on native Windows - bioconda only publishes
linux-64/osx-64/osx-arm64 builds, and this applies to `anarci` itself too.
What Phase 4 actually used: WSL Ubuntu (already available on this machine)
plus a user-space [Miniforge](https://github.com/conda-forge/miniforge)
install (no root/sudo needed):

```bash
# inside WSL Ubuntu
curl -sL -o miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash miniforge.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda create -n anarci -c conda-forge -c bioconda hmmer anarci python=3.10 -y
```

`src/numbering.py` then calls this WSL environment as a subprocess (via
`src/anarci_runner.py`, which runs *inside* the WSL `anarci` env) rather than
importing `anarci` in-process - the Windows-side interpreter running the
rest of this pipeline can never import it directly. See `src/numbering.py`'s
module docstring for the validation results.

### Verify the install

The first thing this repository should be able to do, before any model exists, is produce a submission file that is wrong in every respect except its format:

```bash
python -m src.submit --null --out submissions/latest.csv
python -m src.submit --validate submissions/latest.csv
```

If this passes, the residue numbering, the output schema, and the assertion suite are all wired correctly. This is the week-1 milestone and it is the single highest-value hour in the project, because [G2](#1-hard-gates) numbering errors are the most likely catastrophic failure and they are silent.

### Typical workflow

```bash
# Phase 1: clustering and frozen splits (already run once — do not rerun;
# splits.parquet is FROZEN. Shown here for reference/reproduction only.)
python -m src.clustering          # Task 0+1: tail-strip, MMseqs2 cluster @ 90/70/50%
python -m src.redundancy          # Task 2: effective sample size per threshold
python -m src.leakage             # Task 3: random- vs. cluster-grouped leakage
python -m src.splitting           # Task 4: design (preview only, does not freeze)
python -c "from src.splitting import freeze; freeze()"  # Task 5: verify + freeze

# Phase 3: composite HER2 prior
python -m src.priors --build --out data/reference/her2_residue_prior.parquet

# Phase 3 exit: a real submission with zero machine learning
python -m src.submit --from-prior --out submissions/latest.csv

# Phase 4: classical baseline
python -m src.bin_classifier --config configs/models/lgbm_baseline.yaml

# Phase 5: domain adaptation
python -m src.adaptation --config configs/adaptation.yaml

# Any phase: regenerate the report block for an experiment
python -m src.report --exp EXP-047
```

Every command writes a registry entry and an experiment row. Nothing is recorded by hand.

---

## Repository layout

```
SEPIQ2026/
├── README.md                     # this file
├── requirements.txt              # pinned
├── Dockerfile
├── dvc.yaml
├── docs/
│   ├── gates.md                  # G1-G10 answers
│   ├── biology_notes.md
│   ├── literature.md
│   └── research_log_DD_MM_YY.md  # one dated file per session, weekly narrative
├── configs/                      # snapshotted per experiment
├── data/
│   ├── raw/                      # immutable, gitignored
│   ├── reference/
│   │   ├── her2_epitope_bins.json
│   │   ├── her2_residue_prior.parquet
│   │   └── pdb/                  # 1N8Z, 1S78, etc.
│   ├── external/                 # AVIDa, SAbDab
│   ├── interim/
│   └── processed/
│       ├── splits.parquet        # FROZEN
│       ├── bin_labels.parquet
│       ├── clusters/
│       └── embeddings/           # hash-keyed + manifest
├── notebooks/
├── src/
│   ├── her2_numbering.py         # single source of truth for HER2 indexing
│   ├── numbering.py              # ANARCI / IMGT for VHHs
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── priors.py                 # composite prior terms
│   ├── features.py
│   ├── embeddings.py             # cache manager + provenance
│   ├── adaptation.py             # MLM domain adaptation
│   ├── bin_classifier.py
│   ├── structure/
│   │   ├── fold.py               # NanoBodyBuilder2 / IgFold / ESMFold
│   │   ├── dock.py               # HADDOCK / ClusPro drivers
│   │   └── contacts.py
│   ├── uncertainty.py
│   ├── fusion.py
│   ├── calibrate.py
│   ├── external_validation.py
│   ├── ablation.py
│   ├── evaluate.py
│   ├── report.py                 # automated report generation
│   └── submit.py                 # writer + assertion suite
├── models/
│   ├── registry.yaml
│   └── checkpoints/
├── reports/
│   ├── eda_report.md
│   ├── adaptation_study.md
│   ├── external_validation.md
│   ├── uncertainty.md
│   ├── ablation_results.md
│   ├── experiments.csv
│   └── figures/
└── submissions/
    └── latest.csv                # always format-valid
```

Two structural notes. `src/her2_numbering.py` exists as a separate module specifically so the numbering convention is defined exactly once; every other component imports from it. `src/submit.py` carries its own assertion suite so a malformed submission is impossible to produce silently.

---

## Status board

Update as phases complete.

| Phase | Description | Status | Exit criterion met |
|---|---|---|---|
| 0A | Biology grounding | partial | Gates G1-G10 answered against real data (`docs/gates.md`); PDB contact-set extraction (1N8Z/1S78) not yet done |
| 0B | Engineering setup | done | `python -m src.submit --null`/`--validate` and `pytest -q` (8/8) pass |
| 0C | Literature reconnaissance | not started | |
| 1 | EDA and validation design | **done** | Distributional EDA (composition, length, read depth, IE-scores, label balance) complete, `reports/eda/` (2026-07-28); reconciles exactly against the G3 verdict below. Cluster-aware split design complete, `reports/clustering/` (2026-07-29): MMseqs2 clustering of the 19,367 labeled clones at 90/70/50% identity (full 1.84M-corpus clustering found intractable on available hardware, documented rather than silently skipped), a 90%-identity `StratifiedGroupKFold` (5 folds, one frozen held-out test fold), and a passed verification gate. **`data/processed/splits.parquet` is FROZEN (P3).** |
| 2 | Competition labels, **G3 gate** | **done** | G3 verdict: PROCEED SIMPLIFIED (3,746/7,316 binders, `docs/g3_verdict.md`). Phase 0D (2026-07-26) decoded all 26 IE-score columns, resolved the sign convention, and ran a redundancy analysis (`docs/assay_dictionary.md`); ranked supervision-strategy recommendation in `docs/supervision_strategy.md`. **Phase 2 (2026-07-30)** resolved baseline-differencing and the numeric threshold (`reports/phase2/`): effective per-competitor sample size 457-488 clusters (Task 1), baseline-differencing formula costs ~40% further attrition to 1,647-1,819 usable binders per competitor (Task 2), CONTINUOUS regression on the differenced score chosen as the primary Phase 3 target over BINARY/HURDLE with empirical evidence (Task 3), `data/processed/labels.parquet` built and assertion-gated (Task 4). |
| 3 | Composite HER2 prior | **done** (out of table order, Phase 7 session) | Not consumed by Phase 4 (below) - that classical baseline ran directly on sequence-derived features without it, a scope decision logged in `reports/phase4/README.md`, not an oversight. Built here instead as Phase 7's Task 0: real heavy-atom (<=4.5 A) contacts from 1N8Z (trastuzumab, domain IV, residues 557-605) and 1S78 (pertuzumab, domain II, residues 128-315), Bio.PDB Shrake-Rupley SASA burial mask, 6-8 A KD-tree spatial footprint dilation. RabMAb gets no footprint (no co-structure, documented UNLOCALIZABLE). `src/priors.py`, `data/reference/her2_residue_prior.parquet` (regenerable, gitignored). Full detail: [`reports/phase7/README.md`](reports/phase7/README.md). |
| 4 | Classical ML baseline | **done** (out of table order, ahead of Phase 3) | ANARCI/HMMER installed and validated on real data (`src/numbering.py`, 19,365/19,367 sequences numbered, camelid hallmark tetrad reproduced). 86 CDR-region features added (`src/cdr_features.py`) alongside Phase 3's 36 handcrafted descriptors. 7-model sweep (logistic L1/L2, random forest, XGBoost, LightGBM, CatBoost) x 2 feature arms x 3 competitors x cluster-grouped CV (`src/model_sweep.py`): CDR features improve mean CV PR-AUC in 21/21 model x competitor comparisons (sign-test p=4.8e-7), SHAP confirms CDR3 dominance with no leakage signature. RabMAb go/no-go: labels sound, signal genuinely weaker (`reports/phase4/rabmab_verdict.md`) - kept as a secondary target. Generalization probe (`reports/phase4/generalization_probe.md`): the ~0.9 CV numbers are an upper bound, not a leaderboard forecast. Full writeup: `reports/phase4/README.md`. |
| 5 | Domain-adaptive pretraining | **deferred (gated no-go)** | Phase 6's adaptation gate (`reports/phase6/adaptation_gate.md`) found frozen ESM-2 mostly does not clear handcrafted+CDR through this project's own fold-noise band, so the smaller adapted-vs-frozen delta this phase would measure is unlikely to be detectable at this sample size. Deferred in favor of the structural pipeline; revisit only if a future session confirms the narrow logistic_l2 far-bucket signal (below) replicates under proper resampling. |
| 6 | Embedding comparison | **done** (ahead of table order, evaluated before Phase 5) | ESM-2 150M embedded on all 19,367 labeled sequences (CDR3+whole-seq pooled, GPU, hash-keyed float16 cache with provenance). Noise-aware comparison vs Phase 4's handcrafted+CDR baseline across 3 models x 3 competitors (`src.phase6_encoder_comparison`): no consistent mean-level win (3/9, sign-test p=0.51, unlike Phase 4's CDR result p=4.8e-7); the 3 individually-noise-clearing deltas are all losses; logistic_l2 wins 3/3 competitors in both embedding arms while random_forest/lightgbm lose 3/3 each. Distance-decay probe (`src.phase6_distance_decay`, reusing Phase 4's `nearest_neighbor_identity`): the embedding advantage grows sharply in the far-training-distance bucket for Trastuzumab/Pertuzumab with logistic_l2 (delta up to +0.245) but is absent for random_forest (0/6) and absent for RabMAb with either model (0/4). ProtT5 (OOM/allocator crash) and AntiBERTy (`transformers` 5.15.0 API incompatibility) could not be cached in this environment - documented with real errors, not faked. Full writeup: `reports/phase6/README.md`. |
| 7 | External validation | **done** | Feasibility audit (2026-08-14) found VERDICT=STATISTICAL, then the scoring pipeline (`src/external_validation/`) was actually built and run the same day, three separately-tracked claims. **Task 0**: opened real structures for all 907 CLEAN candidates (not just metadata) - 235/244 antigen clusters survive scorability filtering (barely fewer than the audit's count). **CLAIM A** (machinery generalization, n=232 real external complexes): restraint-guided docking beats unrestrained on mean PR-AUC and clears significance (sign-test p=0.007) - the properly-powered answer Phase 8A's n=3-7 HER2-only test structurally could not give; strongest in genuinely novel antigens, not the GPCR-chaperone confound. **CLAIM B** (the HER2 case study, n=3 real VHHs from 9MTE/9MTX): honest, mostly negative - 2 of 3 VHHs bind HER2 Domain I/III, a region this project's structural supervision (domain IV + domain II only) has zero information about, so every route sits at chance; the one VHH touching a covered domain is recovered only by the simplest VHH-agnostic prior, not by the bin-to-footprint route or docking. **CLAIM C** (the competition-assay bridge itself): explicitly stated as untestable with any external data found - neither A nor B stands in for it. Full detail: [`reports/phase7_external/README.md`](reports/phase7_external/README.md). |
| 8A | Structural modelling | **partial** (Route B only, out of table order) | Route A (AlphaFold-Multimer/co-folding) deliberately never attempted - does not fit the 8GB hard compute limit, documented as out of scope rather than silently skipped. Route B (restraint-guided docking, the route that tests the competition-assay thesis) run: NanoBodyBuilder2 (ImmuneBuilder) 4-member ensembles for all 15 target clones (`src/structure/fold.py`); a custom CA-level rigid-body docking sampler with AIR-style restraints (`src/structure/dock.py`, HADDOCK/ClusPro/LightDock all checked and none installed/ran in this environment - documented). **A9 (restraint-guided) vs. A8 (unrestrained) thesis test: not confirmed** - a near-tie in the far-training-distance bucket (n=3, PR-AUC 0.197 vs. 0.198) that this project's own Phase 6 carry-forward flags as the one that matters, despite a real gap in the near bucket (n=4, 0.132 vs. 0.322) and an overall 5/7-clone win rate that doesn't clear significance (sign-test p=0.45) at this sample size. IgFold cross-check installed but its checkpoint fails to load under this environment's PyTorch security default - clean-skipped, not forced. No real VHH-HER2 co-structure was validated against in this session's docking run (search endpoint read as unreachable at the time) - **superseded twice over**: the Phase 7 external-validation audit found the search endpoint was in fact reachable and located two, 9MTE and 9MTX (both Jan 2025, post-cutoff); the A8-vs-A9 thesis test was then actually re-run against them (row above, CLAIM B) - real, mostly negative: docking underperforms the two simpler routes on all 3 real VHHs, and A9 beats A8 in only 2 of 3. Also produced, ahead of Phase 9: a checkpointed bin classifier (`src/bin_classifier.py`) and a real bin-to-footprint Track A submission (`src/submit.py --from-prior`) validated 4/4-direction-correct on genuinely held-out blind targets for Trastuzumab/Pertuzumab - **currently the best of the three Track A routes**. Full detail: [`reports/phase7/README.md`](reports/phase7/README.md). |
| 8B | Uncertainty estimation | **done** | Route disagreement (Jensen-Shannon divergence between `composite_prior`, `bin_to_footprint`, `docking_A8_unrestrained`) validated against real ground truth for the first time: the one known covered real case (47D05) has the LOWEST disagreement of all 8 targets (5 blind + 3 real), both known out-of-coverage cases (27A05, 29E09) sit above it, and docking's top-19 residues overlap the classifier/prior routes' top-19 by 0% for both out-of-coverage cases vs. 10.5% for the covered case. A reasoned (unsupervised median-split, not fit to n=3) HEDGE/TRUST routing rule gets all 3 real cases right, but the hedge counterfactual shows ~zero net PR-AUC change on them, for an informative reason: the 2 correctly-hedged targets already have near-identical `composite_prior`/`bin_to_footprint` predictions (nothing to trade off when truly out-of-coverage), while the correctly-trusted covered case is exactly the one where `composite_prior` beats `bin_to_footprint` by 2x, a gain the TRUST branch misses because coverage-detection and best-route-selection are different questions. RandomForest per-tree variance (a free 300-model deep ensemble) does NOT corroborate - it tracks VHH-sequence novelty vs. SEPIQ training, not structural coverage, a genuine negative result. Full detail: [`reports/phase8b/README.md`](reports/phase8b/README.md). |
| 9 | Fusion and calibration | **done** | Ground truth tested FIRST, before any fusion was built: on the 3 real HER2 cases, `composite_prior` alone beats `bin_to_footprint`, both docking arms, and a reasoned (not fitted) 3-way fusion on mean PR-AUC (0.0686 vs 0.0467/0.0375/0.0342/0.0496) and is never beaten on any single case. Fusion weights were set once by reasoning (from 2 ground-truth-encounter patterns, Phase 7 CLAIM A's n=232 non-HER2 docking result, and the classifier's real leave-target-out accuracy — never fit to the 3 labels) and CHECKED, not tuned: the check failed on all 3 cases, so the deployed route is the prior alone, per Occam plus ground truth. Phase 8B's binary out-of-coverage signal (0% vs 10.5% top-19 overlap) routes HEDGE/TRUST 3/3 correct on real cases, now controlling only spread discipline since the prior is the sole route either way. Full ablation ladder (A0 uniform through A10 full fusion) shows BOTH docking arms fail to clear even the trivial SASA-exposure baseline (A1) on real ground truth — the sharpest honest finding of the phase. `submissions/latest.csv` regenerated and validated (5/5 checks pass); G2b (residue numbering) still BLOCKED, flagged prominently. Full detail: [`reports/phase9/README.md`](reports/phase9/README.md). **Update 2026-08-16 (G2b closure):** numbers above are from the pre-closure provisional scheme; regenerated on official P04626 full-length numbering (3,120 rows), all Phase 9 conclusions re-checked and hold (composite_prior mean PR-AUC 0.0711 on the 3 real cases, still best; neither docking arm clears the SASA baseline) — see `reports/g2b_closure.md`. |
| — | **G2b closure: official HER2 numbering** | **done** (2026-08-16) | Organizer email provided the exact HER2 construct (P04626 full-length, signal peptide included, ECD residues 1-624 + excluded His tag). Offset audit found 1N8Z/1S78 use MATURE numbering, a verified uniform +22 offset from full-length (0 mismatches/1704 checked residues) — composite prior, docking, Phase 8B, and Phase 9 all rebuilt/rerun on the corrected numbering; every real-ground-truth conclusion re-checked and holds, with one non-deployed research-level finding (Phase 8B's median-split routing rank) softening from 3/3 to 2/3 correct for a documented, inconsequential reason. Full detail: [`reports/g2b_closure.md`](reports/g2b_closure.md). |
| 10 (§4 original) | Submission and packaging | **superseded, now Phase 14E** (format released, blocked on a build item) | See the Post-Phase-9 Extension subsection of §4 — this original Phase 10 slot is renumbered 14E to avoid colliding with the new Phase 10E below. |
| 10E | Extension: external HER2 ground-truth expansion | **done** (2026-08-17) | No new HER2-nanobody PDB depositions found (fresh SAbDab re-fetch, unchanged since Phase 7; independent RCSB full-text search, 42 candidates individually checked, zero survivors) — but the usable epitope catalog expanded 3 -> 5 real VHH-HER2 poses (7QVK/NM-02, 5MY6/2Rs15d newly domain-mapped). Headline: **80% of pooled real epitope mass sits in Domain I/III**, which the current footprint prior has ~zero coverage for (Domain III: 0.0%; Domain I: 27.2%, incidental pertuzumab spillover only); 69.2% of all real epitope residues are uncovered by any current footprint. G10 strengthened (AVIDa-hIL6 paper read directly) but not closed — **CONDITIONAL GO** for 11E under a labelled full-ECD-immunogen assumption. Full detail: [`reports/phase10_domain_coverage/README.md`](reports/phase10_domain_coverage/README.md). |
| 11E | Extension: camelid-divergence prior (A2b) | **done** (2026-08-17) | Scope-corrected to human-origin antigens only (a camelid ortholog must exist for a divergence gradient to be meaningful): 235 scorable Phase 7 clusters -> 115 human-origin -> **94 with a resolvable Vicugna pacos ortholog**, real UniProt SIFTS + ortholog lookups. General test (sign test, n=94): **NOT CONFIRMED**, p=0.294 (directionally positive, mean delta +0.05, but not significant). HER2-specific qualitative check (E10's 5-pose catalog vs. Vicugna pacos ERBB2): real epitopes sit at ~2x background divergence (15.4% vs 7.7%); Domain I is both the most divergent ECD domain and the real-epitope hotspot — suggestive, not independently conclusive at n=65 pooled/non-independent. Verdict: not a validated feature: Phase 12E may still ablate it as one candidate term, per plan. Full detail: [`reports/phase11_camelid_divergence/README.md`](reports/phase11_camelid_divergence/README.md). |
| 12E | Extension: improved whole-surface prior for Domain I/III | **done** (2026-08-17) | 4 candidate terms (accessibility, protrusion, nb_epitope_propensity, camelid_divergence) ALL clear significance on the n=234/94 Phase 7 corpus (sign test, p from 4.5e-6 to 9.0e-63). Caught and fixed a real design flaw before shipping: a first-pass weighting scheme left new terms too small to move the ranking at all (checked directly, not assumed) — corrected to a reasoned 0.5/0.5 split. Composite Prior v2 gives a real, modest Domain I/III ranking uplift (top-100 Domain III count 0->9, real-epitope recall 14->16/65); qualitative n=5 PR-AUC check ~unchanged (0.154 vs 0.155). Hard `exposure_mask` gate removed (31% of real epitopes had exposure_mask==0). Written to a NEW file (`her2_residue_prior_v2.parquet`); v1 and the deployed submission untouched — **not yet validated for deployment**, that's 13E. Full detail: [`reports/phase12_improved_prior/README.md`](reports/phase12_improved_prior/README.md). |
| 13E | Extension: re-run full evaluation on Composite Prior v2 | **done — NO-GO** (2026-08-17) | Primary (n=234 corpus): v2's blending recipe does not clear significance over the single best solo term (p=0.266) or a naive average (p=0.647). Qualitative (5 real HER2 poses, scored with Phase 9's own per-case metric, not Phase 12's pooled-residue framing): v2 is WORSE than v1 on average (mean PR-AUC 0.0715 vs 0.0605) — 2 real losses outweigh 3 small wins. **`submissions/latest.csv` and the deployed prior are unchanged** — DO-NO-HARM held. Closes the E10-E13 improvement-bet arc with an honest null result. Full detail: [`reports/phase13_reevaluation/README.md`](reports/phase13_reevaluation/README.md). |
| 14E | Final submission package (was §4 Phase 10) | **blocked** (format released, real blocker found) | Track A opened 2026-09-01 and the official format is now public — but the endgame readiness audit (2026-09-12) found the deployed submission uses a different column schema entirely, one combined file instead of per-clone, and covers only the HER2 side: the organizers' own worked example scores VHH (paratope) residues too, which this pipeline has never produced. Not a numbering remap — a missing capability. G2b's numbering (P04626 full-length) is independently confirmed still correct. See the readiness-audit headline below and [`reports/final_readiness_audit.md`](reports/final_readiness_audit.md). |
| — | **Endgame readiness audit** | **done** (2026-09-12) | Reproduced the organizers' 5F7L Voronota-LT worked example exactly (installed the tool, matched published contact-area values bit-for-bit), then ran it for real against 1N8Z/1S78: our binary 4.5A contact cutoff is a strict subset of the official area-weighted definition, but 11/12 missed residues already carry >=0.77 weight in the deployed spatial-dilation footprint — no past conclusion is materially affected. Confirmed the IE-score log-base correction (ln -> log10) changed only the dataset-card wording, not the numeric values (unchanged significance thresholds prove it) — nothing downstream needed fixing. Direct competition-assay evidence on the current 3-clone blind set (ONU11/13/23) found ONU23 (and, with lower confidence, ONU11) show real evidence of binding HER2 Domain I/III, where the prior has no coverage, while ONU13 has an unusually clean Domain IV signal — the opposite of what the deployed submission's own hedge routing currently assumes. Full detail: [`reports/final_readiness_audit.md`](reports/final_readiness_audit.md). |
| 15E | Extension: quantum signal feasibility study | **done (NO-GO)** (2026-10-05) | Classical graph topology anti-correlates with nanobody epitopes (centrality = burial); no signal for a quantum method to extract; Qiskit never installed (Gate 2 early-exit). Branch-only, nothing deployed changed. All three GO criteria failed, including the properly-powered external one (n=235), which fired in the wrong direction. Full detail: [`reports/qiskit_feasibility.md`](https://github.com/TanishDevs11/SEPIQ-2026-VHH-Epitope-Prediction/blob/phase15e-qiskit-feasibility/reports/qiskit_feasibility.md) (on the unmerged `phase15e-qiskit-feasibility` branch). |

**Post-Phase-9 extension, two standing rules (stated here and in §4):** DO-NO-HARM — the current frozen validated submission (`submissions/latest.csv`, Phase 9) stays the fallback; no improvement replaces it unless it beats it on the 232-cluster Phase 7 set, not just on the 3 real HER2 cases. SCOPE LIMIT — one primary improvement bet (12E); 11E is conditional on G10; 10E/13E are bounded evaluation bookends, not open-ended threads run in parallel.

### Endgame readiness audit headline: our contact definition vs. the official one, on the real structure

Track A opened and the organizers released a worked example (PDB 5F7L)
showing exactly how the official ground truth is built: Voronota-LT
tessellation-based contact *area*, not a fixed distance cutoff. Installed
the tool and reproduced their published numbers exactly, then ran it for
real against 1N8Z (the same structure this project's own composite prior
is built from) to see how our simpler binary cutoff compares.

<p align="center">
  <img src="reports/final_readiness/figures/contact_definition_structural_render.png" alt="1N8Z HER2 receptor colored by our binary 4.5A contact cutoff (left) vs. the official Voronota-LT area-weighted contact definition (right), Trastuzumab arm" width="720">
</p>

Same location, larger footprint: our binary <=4.5 A heavy-atom cutoff
(left, blue) is a strict subset of the official area-weighted definition
(right, orange) — zero false positives, only a handful of missed fringe
residues immediately adjacent to the core contact patch. Checked directly
whether this matters: 11 of the 12 residues we miss already carry >=0.77
weight in the deployed 6-8 A spatial-dilation footprint, so the feature
that actually feeds the composite prior, Phase 7's docking, and every
downstream conclusion already recovers the official interface almost
completely. Full detail, plus the format blocker this same audit found
(the current submission has no VHH/paratope-side predictions at all — see
the status board above): [`reports/final_readiness_audit.md`](reports/final_readiness_audit.md).

### Post-Phase-9 extension headline: the Domain I/III gap, visualized on the real structure

Same visual language as the Phase 7 docking renders below (dark theme, dual
3D panel on the real 1N8Z HER2 coordinates, shared/labelled color scale) —
these two figures come from the extension's own evaluation code, not from
re-running docking, since Phase 13 deliberately did not re-dock anything.

<p align="center">
  <img src="reports/phase10_domain_coverage/figures/real_epitope_structural_render.png" alt="HER2 receptor colored by the current structural prior (left) vs. how many of Phase 10's 5 real VHH poses contact each residue (right)" width="720">
</p>

Left: the current footprint-based prior's signal (blue) concentrates in
two dense patches — trastuzumab's Domain IV tip and pertuzumab's Domain II
band. Right: the real epitope catalog's touch count (orange) — where
actual camelid nanobodies were observed binding, across all 5 known
real HER2-VHH poses — sits substantially to the left/upper region of the
same structure, in Domain I, largely outside where the current prior has
any signal at all. This is Phase 10's 80%-in-Domain-I/III finding, seen
directly on the molecule rather than as a table.

<p align="center">
  <img src="reports/phase12_improved_prior/figures/composite_prior_v1_vs_v2_structural_render.png" alt="HER2 receptor colored by Composite Prior v1 vs. v2, same shared color scale" width="720">
</p>

Composite Prior v2 (Phase 12) does add some diffuse signal across the rest
of the structure — the ablation-earned accessibility/protrusion/propensity
terms are not zero anywhere solvent-exposed, unlike v1's two sharp
footprint patches. But side by side at the same scale, the difference is
subtle, matching Phase 13's finding: v2's blending recipe did not clear
significance on the properly-powered corpus and lost on average on real
HER2 ground truth, so it was **not deployed** — this figure is shown for
illustration, not as evidence of an improvement.

### Phase 1 headline result: the split's identity threshold reverses the original plan

The plan below (§4, Phase 1) proposed 50% identity as "the honest estimate of
generalisation to novel VHHs." Running the clustering surfaced why that
doesn't hold for this corpus: every VHH here shares one alpaca's
framework-dominated scaffold, so below ~90% identity, "clustering" mostly
measures "is this a VHH domain" rather than true clonal relatedness.

![Labeled-clone clustering collapses below 90% identity](reports/clustering/figures/cluster_collapse.png)

At 70%/50% identity the 19,367 labeled clones collapse into 291/24
clusters, two of which absorb 61-62% of all labeled data — not splittable
into balanced folds. **90% identity is used as the primary threshold
instead**, giving 8,186 clusters and a 5x reduction in near-duplicate
train/test leakage versus a naive random split. Full reasoning and three
more figures: [`reports/clustering/`](reports/clustering/README.md).

### Phase 2 headline result: the competition signal is discrete at low depth, and it is depth, not biology, driving that

The IE-score is `ln(p-value)` from a chi-square test on tiny NGS counts, so
the question was whether a baseline-differenced competition score behaves
like a continuous quantity or a near-categorical one. It depends entirely on
read depth:

![Low-depth competition-arm diffs are nearly categorical, not continuous](reports/phase2/figures/discreteness_by_depth.png)

At 1–9 total reads, 98.5% of all differenced values collapse onto just 4
exact numbers; by 300+ reads the same top-4 values cover only 5.4% —
approaching genuinely continuous behavior. Baseline-differencing (Task 2)
already selects for higher-depth clones as a side effect (it requires the
scarcest column in the dataset), so this is a favorable but unplanned
consequence, not something engineered separately. **CONTINUOUS regression
on the baseline-differenced score is used as the primary Phase 3 target**
for all three competitors, not a binary compete/doesn't call — a hard
`|diff| >= 1.3` threshold was tested and found to discard 51–68% of the
usable population to an ambiguous middle band. Full reasoning and two more
figures: [`reports/phase2/`](reports/phase2/README.md).

### Phase 7 headline result: the competition-assay thesis works on the classifier, not (yet) on the docking

Phase 7 tested the central thesis two ways. The bin classifier side is
strong: scoring the 4 blind targets that happen to already carry real
competition labels (leave-target-out, genuinely out-of-sample) gets the
Trastuzumab/Pertuzumab compete-or-not direction right 4/4 times. The
docking side — does *biasing rigid-body placement toward that classifier's
footprint* actually find the true epitope better than blind placement? —
is a real, honest maybe:

<p align="center">
  <img src="reports/phase7/figures/thesis_test_pr_auc.png" alt="Per-clone PR-AUC bar chart, A8 unrestrained vs A9 restrained, sorted by training-set similarity with the FAR bucket shaded" width="620">
</p>

Per-clone, the shaded FAR-bucket region is not consistently a win for A9
(orange) over A8 (blue) the way the unshaded NEAR region on the right is —
mean PR-AUC 0.197 (A8) vs. 0.198 (A9) in that bucket, a statistical tie,
n=3. `ONU13` (rightmost bar, NEAR bucket) is this run's largest single A9
win (PR-AUC 0.086 → 0.586) and shows the mechanism plainly at the
per-residue level:

<p align="center">
  <img src="reports/phase7/figures/contact_frequency_profile.png" alt="Per-residue docking contact frequency for ONU13: restraint-guided (A9) concentrates inside the true Trastuzumab footprint, unrestrained (A8) does not" width="700">
</p>

On `ONU13`, restraint-guided docking's contact frequency (orange)
concentrates almost entirely inside the true footprint band; unrestrained
docking (blue) is smeared in small noisy peaks across the whole 630-residue
receptor:

<p align="center">
  <img src="reports/phase7/figures/docking_structural_render.png" alt="3D scatter of the real 1N8Z HER2 receptor CA coordinates for ONU13, colored by docked-ensemble contact frequency, A8 left vs A9 right, shared color scale" width="720">
</p>

The same result in 3-D, on the real 1N8Z coordinates (shared color scale
across both panels): A9's hot spot sits on the domain IV tip, the
juxtamembrane region docking is supposed to find; A8's signal is diffuse
across the whole receptor surface with no single preferred site. But
averaged **far-bucket-first** (the regime the 5 genuinely blind targets
live in), A9 is a statistical tie with A8 — the win above doesn't
generalize cleanly to the low-training-similarity clones that matter most.
**The thesis is not confirmed**, reported as a real finding rather than
rounded up to a win. Full result and the corpus limitation that caps this
evaluation at n=7 (all Trastuzumab-only): [`reports/phase7/`](reports/phase7/README.md).

---

## 1. Hard gates

Verify all of these before writing modelling code. Answers go in `docs/gates.md`.

| # | Question | Why it matters |
|---|---|---|
| G1 | Is the HER2 antigen structure provided or must it be predicted? | If provided, skip antigen modelling. |
| G2 | Exact residue numbering for submission: full-length with signal peptide, mature protein, or construct-specific? | **Highest-probability catastrophic bug.** A signal-peptide offset scores like noise and looks like a modelling failure. |
| G3 | What fraction of binders carry competition results? | **Primary go/no-go.** Determines whether Tier 1 exists at all. |
| G4 | Which competitor antibodies, and what does "competition" mean numerically? | Binary, multi-class, or multi-label label space. |
| G5 | Track A metric: AUC-ROC, AUC-PR, MCC, F1 at threshold? | AUC means rank order only. Threshold-based means calibration is worth days of work. |
| G6 | Are the 7 blind VHHs guaranteed binders? | If not, a binder head matters at inference. |
| G7 | Is paratope scored too, or epitope only? | Doubles the output head. |
| G8 | Single final submission or leaderboard with limited attempts? | Governs reserved calibration data. |
| G9 | COGNANO data licensing and redistribution terms. | Determines what can be published. Check week 1. |
| G10 | **Immunisation host species and immunogen construct** (llama, alpaca, dromedary; full ECD or domain construct). | Enables the camelid-divergence prior. Likely answerable from the AVIDa-hIL6 paper or COGNANO methods. |

**No modelling code until G2, G3, and G5 are answered.**

---

## 2. Biological grounding

### 2.1 HER2 / ERBB2 extracellular architecture

- **Domain I** (L1, leucine-rich): ligand-binding in other ErbB members; HER2 has no known ligand.
- **Domain II** (CR1, cysteine-rich): contains the **dimerisation arm**, constitutively extended in HER2.
- **Domain III** (L2): second leucine-rich domain.
- **Domain IV** (CR2, cysteine-rich): juxtamembrane, closest to the cell surface.

### 2.2 Known epitope anchors

| Antibody | Subdomain | Structural reference |
|---|---|---|
| Trastuzumab | Domain IV, juxtamembrane loop region | PDB 1N8Z (Fab + HER2 ECD) |
| Pertuzumab | Domain II, dimerisation arm | PDB 1S78 (Fab + HER2) |
| Additional competitors | From challenge docs or literature | Unlocalised bin if no co-structure exists |

Extract contacts yourself from the PDB files using an explicit criterion (heavy-atom distance <= 4.5 Å plus a FreeSASA burial check), rather than trusting a published table. Record the criterion in `docs/biology_notes.md`.

### 2.3 VHH structural specifics

- Single domain, ~120 aa, no light chain. The former VL interface is solvent-exposed and made hydrophilic by **hallmark residues** at Kabat framework-2 positions 37, 44, 45, 47 (typically F/Y37, E44, R45, G47 versus V37, G44, L45, W47 in conventional VH).
- **CDR3 is long**, frequently 16 to 24 residues, and often folds back over framework 2 to shield that exposed face. CDR3 dominates the paratope far more than in conventional antibodies.
- Long CDR3s form convex, protruding paratopes that reach into clefts and cryptic epitopes. **Nanobody epitopes are systematically different from mAb epitopes.** A prior built purely from Fab footprints is biased; correcting this is a specific task in Phase 9.
- Some VHHs carry an extra disulfide linking CDR1 or framework 2 to CDR3, rigidifying the long loop.

**Implication:** every pooling, attention, and feature-aggregation scheme is CDR3-weighted. Uniform mean-pooling dilutes the signal across roughly 100 near-invariant framework positions.

### 2.4 Numbering

Use ANARCI (or the `abnumber` wrapper) with the **IMGT** scheme for all VHH numbering and CDR extraction. No regex, no length heuristics. Record the scheme; mixing IMGT and Kabat halfway through a project is a classic silent failure.

---

## 3. Standing principles

### P1. Compute discipline

- **Cluster before embedding.** MMseqs2 over the full corpus at 90% identity; embed representatives, propagate to members.
- **Cache format:** float16, memory-mapped or HDF5, keyed by **sequence hash**, never by row index. Row-index keys break the moment a dataframe is re-sorted.
- **Model tiering:** ESM-2 150M for sweeps and ablations, 650M only for final configurations. Never run a hyperparameter search at 650M.
- **Provenance per cache entry:** model name, checkpoint hash, pooling scheme, date. An uncatalogued embedding cache becomes unusable within weeks.

### P2. Prioritised computation

Not every sequence deserves equal compute, and the selection criterion **differs by purpose**. Using one criterion everywhere introduces bias.

| Purpose | Criterion | Rationale |
|---|---|---|
| Tier 3 MLM adaptation | **Cluster-balanced**, inverse to cluster size | Prevents memorising dominant clone families. Do not select only novel sequences; that skews the learned distribution away from the real repertoire. |
| Tier 1 classifier training | All competition-labelled clones, no subsampling | Tier 1 is label-starved. Use everything. |
| Embedding cache | Cluster representatives at 90%, plus all Tier 1 clones at full resolution | Tier 1 clones are scarce and valuable; do not compress them. |
| Structural modelling | The 7 targets, their nearest sequence neighbours, and any clone with a known structure | Folding and docking are the most expensive operations. Spend them only where they inform the scored targets or provide ground truth. |

This is not active learning. There is no oracle to query and no new labels to acquire; it is allocation of finite compute over a fixed dataset.

### P3. Frozen splits

`data/processed/splits.parquet` is generated once in Phase 1 and never regenerated. Every experiment thereafter uses it. Changing it invalidates all prior results, and doing so accidentally is the most common way a research log becomes worthless.

### P4. A valid submission always exists

`submissions/latest.csv` is format-valid from week 1 to the deadline. Every improvement replaces it. There is never a moment where the answer to "could we submit today" is no.

### P5. Reproducibility as an exit criterion

Every phase's exit criterion includes: **can a clean clone reproduce this?** Each recorded experiment carries a deterministic seed (Python, NumPy, PyTorch, CUDA where achievable, with non-determinism noted where it is not), a committed config snapshot rather than a reference, a data version hash, a model checkpoint hash, and an environment lock hash.

An experiment missing any of these is marked `NON-REPRODUCIBLE` in the registry and **cannot be cited in the final report**.

### P6. Automated reporting

No number is ever copied by hand into a document. `src/report.py` takes an experiment ID and emits a markdown block with metrics tables and figures generated from stored artifacts. Manual transcription is how a research log becomes quietly wrong.

---

## 4. Phase plan

Each phase has an explicit exit criterion. Do not advance without it.

### Phase 0A: Biology grounding (5 days, parallel with 0B)

**Reading, in priority order:**

1. **The AVIDa-hIL6 paper.** COGNANO's prior public dataset, and the highest-value single document in the project. Likely shares schema, assay methodology, and data quirks with SEPIQ. Also the most likely source for gate G10.
2. Challenge guidelines. Answer G1 through G10.
3. HER2 ECD structural biology review.
4. Nanobody structure and function, with attention to epitope bias versus conventional antibodies.
5. Recent CAPRI assessment papers, for how interface prediction is actually evaluated.

**Structural work:** pull 1N8Z and 1S78, compute trastuzumab and pertuzumab contact sets, write `data/reference/her2_epitope_bins.json`, visualise both footprints on HER2 in PyMOL and confirm they sit where the literature says.

**Exit:** `docs/gates.md` complete, with explicit "unknown, mitigation is X" entries for anything unresolved. Epitope bins file derived from real coordinates.

---

### Phase 0B: Engineering setup (5 days, parallel with 0A)

- Environment pinned; external binaries installed.
- Repo scaffold with modules stubbed (signatures and docstrings only).
- `src/her2_numbering.py`, the single source of truth for HER2 indexing.
- `src/submit.py` with its assertion suite, **written before any model exists**.
- `src/report.py` for automated experiment reports.
- `models/registry.yaml` initialised.
- Experiment tracking live and confirmed logging.
- Pre-commit hook running the submission assertions.

**Exit:** `python -m src.submit --null` produces a format-valid submission. Nothing about it is correct except the format, which is precisely the point.

---

### Phase 0C: Literature reconnaissance (5 days, hard stop)

Orientation, not reproduction. Reproducing AVIDa, CAPRI, AntiBERTy, NanoBodyBuilder2, and co-folding benchmarks before the data arrives would consume months, and it is the exact failure mode this plan exists to avoid.

**Do:**

- Write `docs/literature.md`. For AVIDa-hIL6, recent CAPRI antibody rounds, HER2 epitope mapping papers, AntiBERTy/AbLang, NanoBodyBuilder2/IgFold, and current co-folding models: what was done, what metric was reported, what failed, and what it implies here.
- **Reproduce exactly one thing: the evaluation harness.** Take a known VHH-antigen complex from the PDB, run it through NanoBodyBuilder2, dock or co-fold it, extract contacts, score with DockQ and residue-level AUC. This validates the entire structural toolchain against ground truth and is the only reproduction with a direct payoff.
- Record where the literature has gaps. Those are the contribution opportunities.

**Do not:** retrain or benchmark published models from scratch.

**Exit:** notes written; harness produces a sane DockQ on a known complex. **Hard stop at day 5 regardless of completeness.**

---

### Phase 1: EDA and validation design (weeks 2 to 3)

**EDA tasks:**

- Corpus composition: how much of the 1.84M is labelled, and whether the labelled subset is a biased sample of the bulk. If only high-affinity clones were assayed, that biases everything downstream and must be documented now.
- Class balance: binder / non-binder / non-significant.
- Sequence and CDR1/2/3 length distributions after ANARCI numbering.
- Amino acid composition, overall and per-CDR.
- Hallmark residue conformity: do all clones look like real VHHs, or is there contamination?
- Cluster structure at 90%, 70%, 50% identity: counts, size distribution, label purity within clusters.
- IE score distribution and its relationship to the binder call.
- Missing data map, especially competition coverage (G3).
- Near-duplicate detection across any provided train/test boundary.

**Validation design.** Random k-fold produces a beautiful, meaningless number here. VHH libraries contain vast families of near-identical clones, and random splitting leaks effectively the same sequence into both sides.

Use **cluster-aware grouped CV**:

1. MMseqs2 clustering at 90%, 70%, and 50% identity.
2. `GroupKFold` on cluster ID, 5 folds, at each threshold.
3. Report every metric at all three. **The gap between 90% and 50% is the leakage diagnostic**, and the 50% number is the honest estimate of generalisation to novel VHHs, which is what the 7 blind targets are.

Plus **leave-one-bin-out**: hold out an entire epitope bin. If the model collapses, it learned bin frequency rather than sequence-to-epitope mapping.

**Exit:** splits frozen and committed (P3).

---

### Phase 2: Competition-assay label construction (week 4)

This phase decides the shape of the project.

1. Parse the competition columns. Establish exactly what "competes" means. If continuous, choose the threshold from the distribution's modality, not by defaulting to 0.5.
2. Define the label space: `TRAS` (domain IV), `PERT` (domain II), `BOTH` (spanning or allosteric, likely the II/III junction), `NEITHER` (domain I, III, or cryptic). Treat as **multi-label** if competition is independent across antibodies.
3. Count clones per bin. Record.
4. Biological sanity check: does bin membership correlate with CDR3 length and composition in a defensible way? Long-CDR3 clones should be enriched in cryptic and `NEITHER` bins if the structural biology holds. If bins correlate with nothing biological, suspect an assay artefact.
5. Test whether competition-assayed clones are a representative sample of binders.

**Go / no-go gate (G3):**

| Usable Tier 1 clones | Decision |
|---|---|
| > 5,000, reasonably balanced | Proceed with the full three-tier pipeline. |
| 1,000 to 5,000 | Simplified Tier 1: binary trastuzumab-competition head only, heavy regularisation, lean harder on Tiers 2 and 3. Drop the deep sequence models of Phase 6. |
| < 1,000 | **Tier 1 fails. Pivot immediately.** Structure-first: model all 7 targets, dock unrestrained against HER2, use confidence-weighted ensemble contact frequency as the prediction. Tier 2 becomes a docking rescoring signal; Tier 3 still supports representation learning and the adaptation study; the composite prior carries proportionally more weight. **This remains a viable and publishable project.** |

**Deliverable:** `data/processed/bin_labels.parquet` plus a written go/no-go decision citing the counts that justified it.

---

### Phase 3: Composite HER2 residue prior (weeks 4 to 5, parallel with Phase 2)

Deterministic, not learned, and independent of the G3 gate, so run it concurrently.

**Component terms, per HER2 residue:**

1. **Solvent accessibility** (FreeSASA). Buried residues cannot be epitope. A hard mask here removes a large fraction of the output space and is free accuracy.
2. **Structural flexibility.** Normalised crystallographic B-factors plus predicted flexibility. Epitopes are enriched in flexible, protruding regions.
3. **Protrusion / convexity.** A standard protrusion index, or distance from centre of mass along the surface normal. Nanobody paratopes are convex and favour concave or protruding partner surfaces.
4. **Known interface density.** Frequency across all HER2 co-structures obtainable from the PDB. Encodes empirical immunodominance.
5. **Camelid divergence** (contingent on G10). If these VHHs were raised by immunising camelids with human HER2, then HER2 regions identical to camelid ERBB2 are seen as self and are immunologically silent, while divergent regions are immunodominant. Align human HER2 ECD against llama, alpaca, and dromedary ERBB2, map per-residue divergence onto the structure, and include it as a term.

   This is a **hypothesis, not an assumption.** Test it directly: do the trastuzumab and pertuzumab footprints, and the observed Tier 1 bin distribution, sit preferentially in divergent regions? If yes, this is a strong prior that almost no competing team will compute. If no, drop the term and record the negative result. Cost to test is low; potential value is high.

   Caveat: if the immunogen was a HER2 domain construct rather than the full ECD, immunodominance is dominated by which domains were present, which is a stronger and simpler signal. Establish the construct from G10.
6. **Sequence conservation across ErbB paralogs.** Weak and ambiguous for antibody epitopes. Include for completeness but expect a low weight, and do not over-interpret it.

**Combination:** weighted sum with the exposure mask, weights fitted against known HER2 co-structure interfaces. Many more of these exist than nanobody complexes, so this fit is better-powered than the Phase 9 fusion.

**Exit (the week-5 milestone):** a complete submission generated from the composite prior alone, with no machine learning anywhere in it. Floor, integration test, and insurance policy.

---

### Phase 4: Classical ML baseline (weeks 6 to 8)

Strong, interpretable, fast. Establishes the number every later model must beat.

**Features:** CDR1/2/3 lengths; per-CDR amino acid composition and physicochemical aggregates (net charge at pH 7.4, GRAVY, aromaticity, fraction aromatic, fraction charged); whole-sequence molecular weight, pI, instability index, hydrophobic moment; hallmark residues at IMGT-mapped positions 37/44/45/47; extra-disulfide presence; **CDR3-restricted** 3-mers, top-N by frequency (framework k-mers are near-constant and would swamp the matrix with zero signal); cluster size as an artefact-detection covariate.

**Models:** logistic regression (L1 and L2), Random Forest, XGBoost, LightGBM, CatBoost. One-vs-rest for multi-label.

**Protocol:** grouped CV on frozen splits at all three thresholds. AUC-ROC, AUC-PR, MCC per bin. SHAP on the best tree model.

**Diagnostic:** CDR3 features must dominate the SHAP attribution. If framework or cluster-size features dominate, you have leakage or batch structure rather than biology. Stop and fix before proceeding.

**Exit:** beats the bin-frequency prior at 50% identity clustering, with biologically defensible attributions.

---

### Phase 5: Domain-adaptive pretraining (weeks 8 to 11)

**Hypothesis:** ESM-2 was trained on UniRef, where VHHs are a small minority and long-CDR3 nanobodies are underrepresented. Continued masked-language-model pretraining on the SEPIQ corpus should yield representations better matched to VHH sequence statistics, improving downstream epitope-bin prediction.

**Protocol.** The details matter; naive fine-tuning will fail.

1. **Deduplicate first.** Train on cluster representatives with cluster-size-inverse sampling. MLM on a thousand-fold-redundant corpus memorises dominant families.
2. **Cluster-drawn held-out perplexity split**, so perplexity measures generalisation rather than memorisation.
3. **Low learning rate**, roughly 1e-5 to 5e-5, with warmup. Catastrophic forgetting of general protein knowledge is the main risk.
4. **Three adaptation strategies compared:** full fine-tune (highest capacity, highest forgetting risk), LoRA or adapters (cheap, stable, easy to ablate), and a frozen control.
5. **Masking ablation:** uniform 15% versus CDR-biased masking. CDR-biased masking forces prediction of the variable regions from framework context, which is closer to the downstream task. This is a genuinely open question.
6. **Two evaluation axes:** held-out MLM perplexity and downstream bin AUC-PR. **Perplexity improvement without downstream improvement is a negative result and must be reported as such.** It is a common and instructive outcome.

**Compute:** at 150M scale on deduplicated representatives this is tractable on a single GPU over a few days. Do not attempt full fine-tuning of 650M on the full corpus; it is not affordable and the marginal return is unlikely to justify it.

**Deliverable:** `reports/adaptation_study.md`, with the three-way comparison and the masking ablation. Publishable-quality content independent of the leaderboard.

---

### Phase 6: Embedding comparison and sequence models (weeks 10 to 13)

**Caveat.** AntiBERTy and AbLang were trained predominantly on conventional paired VH/VL repertoires. VHH framework 2 differs systematically and VHH CDR3 length sits outside the conventional distribution. Test transfer; do not assume it.

| Model | Role |
|---|---|
| ESM-2 650M, frozen | General baseline |
| ESM-2, domain-adapted (Phase 5) | The hypothesis under test |
| ProtT5-XL | Different inductive bias, ensemble diversity |
| AbLang2 / AntiBERTy | Test and report honestly; a negative result here is information the field lacks |
| Nanobody-specific LM, if one exists | Search current literature at project start; if validated, likely the strongest single model |

**Pooling:** CDR3 mean-pool concatenated with whole-sequence mean-pool, optionally with learned attention pooling. Never uniform pooling alone.

**Multi-task head (Tier 2 exploitation):** train the encoder with an auxiliary binder / non-binder head alongside the bin head. The binder task has orders of magnitude more labels and regularises the shared representation. Ablate the auxiliary loss weight; if it does not help, drop it and record that.

**Deep sequence models** (CNN, BiLSTM, transformer over embeddings) only after the classical baseline and the embedding comparison are settled. With Tier 1 label counts likely in the thousands, deep models risk overfitting and may simply lose to gradient boosting on embeddings. That is a legitimate finding.

**Exit:** a head-to-head table across all encoders on identical folds, committed. If the Phase 4 hand features win, keep them and say so.

---

### Phase 7: External validation (weeks 12 to 14)

The strongest available scientific evidence. **Each dataset validates a different claim, and conflating them would produce a false result.**

| Dataset | What it validates | What it does NOT validate |
|---|---|---|
| **AVIDa-hIL6** | Whether domain-adapted VHH representations transfer to binding prediction on a **different antigen** (IL-6). Tests representation generality. | Anything about HER2 epitope location. Different antigen entirely. |
| **SAbDab / SAbDab-nano** | **The actual scored task.** Real nanobody-antigen complexes with solved structures. The only external test of epitope prediction as such. | HER2-specific tuning; these are diverse antigens. |
| **Held-out HER2 nanobody structures (PDB)** | Most direct: right task, right antigen. | Sample size will be very small. Report n explicitly and do not over-interpret. |

**Leakage trap.** SAbDab structures may appear in the training data of ESM-2, AlphaFold-Multimer, or any co-folding model used. **Check deposition dates against every model's training cutoff and report a date-filtered subset separately.** Validating on structures a model memorised is worse than not validating, because it produces a confident wrong conclusion. This check is mandatory.

**Deliverable:** `reports/external_validation.md`, with per-dataset claims stated separately and the date-filtered SAbDab-nano result as the headline number.

---

### Phase 8A: Structural modelling

**Infrastructure (from week 5, background priority).** Cheap and wall-clock bound, so building it early costs little and removes it from the critical path later.

- **NanoBodyBuilder2** (ImmuneBuilder) as primary: nanobody-specific and fast. **IgFold** as cross-check. **ESMFold** as a third opinion, though weaker on long CDR3 loops.
- Generate **ensembles, not single structures.** CDR3 conformational uncertainty is the dominant error source, and pretending otherwise produces overconfidence.
- Contact extraction at 4.5 Å heavy-atom cutoff.
- DockQ harness, validated in Phase 0C.

**Runs (from week 12, after the Phase 2 gate).** Two routes, both run.

*Route A: co-folding.* AlphaFold-Multimer or a current-generation co-folding model (Boltz-2, Chai-1, OpenFold3, whichever is state of the art at project start; the challenge is co-organised by OpenFold, so track their releases). Confidence from ipTM and PAE. Co-folding models are known to be weak on antibody-antigen complexes specifically, so low confidence is informative rather than a failure.

*Route B: restraint-guided docking.* HADDOCK or ClusPro with the Phase 2 bin as an **ambiguous interaction restraint**. This is the payoff of the whole competition-assay thesis: it converts a global docking search into a local one, a far easier problem. Predicted CDR3 residues active on the VHH side, bin footprint active on the HER2 side.

**Output:** confidence-weighted per-residue contact frequency (Track A) and ranked complexes (Track B).

**Exit:** on a held-out VHH with known structure, the pipeline recovers the true epitope at acceptable DockQ or with residue-level AUC clearly above the composite prior.

---

### Phase 8B: Uncertainty estimation (weeks 14 to 16)

With 7 scored targets, knowing *when* the pipeline is wrong is nearly as valuable as being right, because it determines which of two disagreeing routes to trust per target.

| Method | Scope | Use |
|---|---|---|
| **Deep ensembles** | Bin classifier | N models across seeds and folds; predictive variance over bin probabilities. Most reliable option here. |
| **Structural ensemble spread** | Docking / co-folding | Variance in contact frequency across ensemble members. Already produced by Phase 8A at no extra cost. |
| **Route disagreement** | Cross-pipeline | **The most actionable signal.** Where the bin-prior route and the docking route agree, confidence is high. Where they diverge, flag the target and hedge. |
| **MC dropout** | Neural heads | Cheap, but typically underestimates uncertainty. Secondary check only. |
| **Temperature scaling** | Final output | Only if the metric is threshold-based (G5). |
| **Conformal prediction** | **Residue-level only** | Each target has hundreds of residues, so residue-level conformal sets are feasible on held-out complexes. **Do not attempt conformal over targets:** 7 calibration points yields intervals so wide they are vacuous. |

**How uncertainty changes the submission:**

1. **Per-target route selection.** Bin classifier confident and docking confident: trust the fused sharp prediction. Bin confident but docking scattered: fall back toward the bin footprint. Both uncertain: fall back to the composite prior, which is the safest floor.
2. **Spread control.** Uncertain targets get flatter distributions. Under an AUC metric this changes nothing, so implement only if G5 is threshold-based.
3. **Reporting.** Per-target confidence goes in the technical report regardless. Being right about which of your 7 predictions to distrust is itself a result.

**Deliverable:** `reports/uncertainty.md`, with per-target confidence and the route-selection decision for each of the 7.

---

### Phase 9: Fusion and calibration (weeks 15 to 17)

For HER2 residue *r* and target VHH *v*:

```
score(r, v) =
      w1 * SUM_over_bins[ P(bin | v) * footprint_prob(r | bin) ]
    + w2 * contact_frequency(r, v)
    + w3 * composite_prior(r)
    * exposure_mask(r)
```

Fit `w1, w2, w3` and a temperature by logistic regression on held-out VHHs with known structures, **only if roughly 15 or more such targets are available** (Phase 7 should supply them from SAbDab-nano). Below that, set the weights by reasoning, document the choice, and move on. Fitting three parameters on four data points is not modelling.

**Nanobody offset correction.** Footprints are Fab-derived. Nanobody paratopes are smaller and more protruding, so their footprints are more compact and can occupy clefts a Fab cannot reach. Sharpen the distribution around the footprint centroid rather than using the full dilated Fab set. Validate against SAbDab-nano complexes.

**Spread discipline.** With 7 targets, overconfident and wrong is punished far harder than hedged. Clip to roughly [0.01, 0.95] unless the metric explicitly rewards extremes.

**Exit:** leave-one-bin-out shows the fused model beats both the pure structural pipeline and the composite prior.

---

### Phase 10 (original §4 numbering, SUPERSEDED — now Phase 14E): Submission and packaging (weeks 17 to 20)

**This section's phase number now collides with the new Phase 10E below** (Post-Phase-9 Extension). The content here is unchanged and still applies, but its execution slot is renumbered **14E** — see the Post-Phase-9 Extension subsection immediately below for why, and for what runs in the newly-opened weeks first. Do not read "Phase 10" anywhere else in this document as referring to this section from this point forward.

1. Re-validate the submission writer against the final spec.
2. Assert on every write: residue indices in range, complete coverage, probabilities in [0, 1], all 7 VHHs present, no NaNs.
3. Track A: per-residue probabilities. Track B: ranked complexes from Phase 8A.
4. Freeze the environment; confirm the pipeline runs from a clean clone.
5. Write the technical report.

**The limitations section is not optional.** State plainly: the competition-assay bridge assumes competition implies spatial overlap rather than allosteric or long-range steric interference; the prior is partly Fab-derived and therefore nanobody-biased; n=7 makes the score high-variance; the competition-assayed subset may not represent binders generally; the camelid-divergence term, if used, assumes a specific immunisation protocol.

---

### Post-Phase-9 Extension (Phases 10E-15E)

**Added 2026-08-17.** Phase 9 (fusion and calibration) is done and frozen. The same organizer email that closed G2b also moved the submission deadline out 1-2 months, opening room for a scoped improvement effort before the (still-unreleased) official Track A submission format arrives. The target is the Domain I/III coverage gap Phase 7 external validation exposed: the structural prior is built only from trastuzumab (Domain IV) and pertuzumab (Domain II) footprints, and 2 of the 3 real HER2-nanobody ground-truth cases (CLAIM B, `reports/phase7_external/`) bind Domain I/III, a region the prior has zero information about.

**Numbering note:** this subsection's phases are labelled with an `E` suffix (10E-14E) specifically so they never collide with the original §4 "Phase 10 — Submission and packaging" above, which is retained under its old heading but is now understood to execute as **14E**.

**Corrected ordering — validation before improvement.** An initial draft of this extension scored improvement work against the 3 real HER2 cases first and expanded ground truth later; that is backwards, because n=3 is not enough to detect whether a change to the prior actually helped versus moved by chance, and 2 of those 3 cases are already at chance under any current route. Ground-truth expansion is therefore Phase 10E, done first, so every later phase has a real (statistically powered, where possible) target to measure against instead of overfitting to three points.

- **Phase 10E — External HER2 ground-truth expansion (do first).** Mine PDB/SAbDab for HER2-nanobody complexes beyond 9MTE/9MTX (any date); map real epitopes to HER2 domains on the official P04626 full-length numbering (G2b); also resolve gate G10 (immunization host species + immunogen construct), since it gates Phase 11E. Defines the *n* all downstream improvement phases are scored against. If no new structures are found, downstream phases are explicitly scoped as n=3-qualitative, stated up front rather than implied. Full detail: [`reports/phase10_domain_coverage/README.md`](reports/phase10_domain_coverage/README.md).
- **Phase 11E — Camelid-divergence prior (A2b), CONDITIONAL on G10.** Human-vs-camelid ERBB2 divergence mapped onto the HER2 surface; tests whether the known trastuzumab/pertuzumab footprints AND the real Domain I/III epitopes fall preferentially in divergent regions. Cut cleanly if G10 (immunogen construct) is unconfirmable — do not substitute generic surface features and report them as a camelid-divergence result. Scored on the Phase 7 n=232 external cluster set first; the 3 HER2 cases are a qualitative sanity check only.
- **Phase 12E — Improved whole-surface prior for Domain I/III coverage.** The one primary improvement bet (see SCOPE LIMIT below). Merges what an earlier draft of this extension had split into two overlapping "coverage" and "enhanced prior" phases. Adds conservation, protrusion, solvent accessibility, nanobody-epitope statistics, and the camelid term if 11E was built, aiming for principled nonzero probability mass on Domains I/III instead of zero. Each term is ablated individually on the n=232 set; report which ones actually help.
- **Phase 13E — Re-run full evaluation on the improved prior.** Regenerate the Phase 9 fusion and `submissions/latest.csv` with Composite Prior v2; re-check both the 3 HER2 cases and the 232-cluster set; confirm whether the Phase 9 finding ("the plain prior beats bin-to-footprint and both docking arms") still holds or has changed under the new prior.
- **Phase 14E — Final submission package** (originally numbered Phase 10, above). The official Track A format is now released (2026-09), and the endgame readiness audit (2026-09-12) found the actual blocker: the deployed submission's schema and HER2-only scope don't match the official per-clone template, which also scores the VHH/paratope side — see `reports/final_readiness_audit.md`. Still blocked, now on a concrete build item rather than an unreleased spec.

**Two standing rules for this extension** (also recorded in the Status board):

1. **DO-NO-HARM.** The current frozen, validated submission (`submissions/latest.csv`, Phase 9) remains the fallback at every step. No improvement candidate replaces it unless it beats it on the 232-cluster Phase 7 set — not merely on the 3 real HER2 cases, which is too small a sample to trust for a go/no-go call.
2. **SCOPE LIMIT.** One primary improvement bet only (Phase 12E). Phase 11E is conditional on G10 and gets cut cleanly if that gate stays unconfirmable. Phases 10E and 13E are bounded evaluation bookends, not open research threads. Do not run all improvement ideas in parallel — this project's own risk register already names "over-engineered plan that never ships" as the top risk (§9), and that applies here as much as it did to the original ten-phase plan.

**Success criterion across the whole extension:** the PRIMARY bar is the 232-cluster Phase 7 external set, because it is the only piece of this evaluation with real statistical power. The 3 real HER2 cases are a qualitative check, never the bar — 2 of the 3 are in Domain I/III where every current route sits at chance, so almost anything "beats" them trivially, which makes them useless as a go/no-go threshold on their own.

#### Phase 15E: quantum signal feasibility study (addendum, 2026-10-05)

**The question asked.** Is there a quantum-computable signal in HER2's residue contact graph
that this pipeline is leaving on the table? Concretely: if the contact topology carried
epitope information, a quantum walk or a quantum PageRank over the residue adjacency
structure could rank surface residues in a way the handcrafted Composite Prior does not
already contain. The experiment was gated so that Qiskit would only be installed after
classical graph topology was shown to carry usable signal at all (Gate 2).

**Verdict: NO-GO, reached at Gate 2.** All four classical centralities (degree, PageRank,
betweenness, eigenvector) failed the gate, so Tasks 3-6 never ran and **Qiskit was never
installed**. A quantum walk and a quantum PageRank are both functions of the same
adjacency/Laplacian that these centralities summarize, so the question is answered at the
classical level rather than deferred: there is no epitope signal in the topology for a
quantum method to extract. Measured: every centrality is negatively correlated with
Composite Prior v1 (Spearman -0.48 to -0.76), and top-decile overlap with v1 is near zero by
Jaccard, so the ranking is genuinely independent, but that independent ranking is
*anti*-enriched for real epitope (1.8% to 7.1% against an 11.3% base rate). All three GO
criteria failed: the external metric fired in the wrong direction (n=235, every centrality
below 0.5 mean epitope percentile; degree 37 wins / 198 losses against per-case uniform,
p=8.7e-28, significant the wrong way), Domain I/III recall 0.096 against v1's 0.173, and
per-case HER2 PR-AUC 0.0448 against v1's 0.0734 with 0/5 poses improved.

**Two findings worth keeping.** A closed door is the main result, but it is not the only one.

1. **Composite Prior v1 is confirmed to encode the correct physics, from an independent
   direction.** The mechanism behind the anti-correlation is burial: the centralities run
   Spearman -0.53 to -0.83 against relative SASA, while v1 runs **+0.882** with it, and
   eigenvector's top decile is 89.7% buried against a 51.4% structure-wide baseline. Graph
   centrality measures how deep inside the fold a residue sits; epitopes are on the outside.
   So v1 already captures the exposure term that centrality inverts, and this is the first
   check of that property to come from outside the prior's own construction, which is worth
   more than the same check from inside it.
2. **A documented small-n false positive, caught rather than banked.** Eigenvector centrality
   looked correctly signed on the n=5 real HER2 poses, and its top decile landed entirely in
   Domains I and III, exactly the under-covered region this whole extension targets. It was
   an artifact: 0/5 poses actually beat v1, Domains I/III are simply the densest cores of this
   structure, and the n=235 corpus contradicted it outright. This is a concrete instance of
   the risk the extension's own success criterion was written to guard against (the 232/235
   cluster set as the primary bar, the 3-5 HER2 poses as a qualitative check only), and the
   clearest example this project has of that rule paying for itself.

**Deliverable:** [`reports/qiskit_feasibility.md`](https://github.com/TanishDevs11/SEPIQ-2026-VHH-Epitope-Prediction/blob/phase15e-qiskit-feasibility/reports/qiskit_feasibility.md), with its artifacts in
`experiments/qiskit_feasibility/`. Both live on the **`phase15e-qiskit-feasibility` branch
and are deliberately not merged**: GO was the stated condition for merging the experiment to
main, and GO was never reached. Nothing deployed changed, so the prior, the frozen splits and
labels, and `submissions/latest.csv` are untouched by this phase. The session narrative is
logged at [`docs/research_log_05_10_26_phase15e.md`](docs/research_log_05_10_26_phase15e.md);
on main, that log and this README entry are the whole footprint of the phase.

---

## 5. Ablation ladder

Run at the end of Phase 9 on identical frozen folds. Without this, you will not know what actually helped, and neither will anyone reading the report.

| # | Configuration | Question answered |
|---|---|---|
| A0 | Uniform over exposed residues | Absolute floor; format sanity |
| A1 | SASA mask only | Surface geometry alone |
| A2 | **Composite prior** (SASA + flexibility + protrusion + interface density) | Value of structural priors beyond exposure |
| A2b | A2 + camelid divergence term | **Value of the immunogenicity hypothesis** |
| A3 | Bin-frequency prior | The naive-guess baseline |
| A4 | A3 + classical-feature bin classifier | Value of hand-crafted biological features |
| A5 | A4 with frozen ESM-2 embeddings | Value of general protein LM representations |
| A6 | A5 with domain-adapted embeddings | **Value of Phase 5 adaptation** |
| A7 | A6 + Tier 2 auxiliary binder head | Value of the large binder label set |
| A8 | A7 + unrestrained docking | Value of structure without epitope restraints |
| A9 | A7 + **restraint-guided** docking | **Value of the central thesis** |
| A10 | Full fusion + calibration + uncertainty routing | Value of fusion and uncertainty-aware selection |

Three rows carry the scientific content:

- **A6 vs A5:** does domain adaptation on 1.84M VHH sequences improve epitope prediction? Not cleanly published for nanobodies.
- **A9 vs A8:** do competition assays carry usable epitope information? The thesis everything rests on.
- **A2b vs A2:** does camelid immunogenicity predict epitope location? Novel, cheap, untested.

If A9 does not beat A8, the thesis is wrong. Report it. That is a real finding, and a more interesting one than a mid-table placement.

---

## 6. Model registry

`models/registry.yaml`, one entry per trained artifact:

```yaml
- model_id: MDL-023
  exp_id: EXP-047
  type: esm2_150m_lora_adapted
  checkpoint: models/checkpoints/esm2_150m_lora_v3.pt
  checkpoint_sha256: a3f9...
  training_data: clusters/rep90_v2 (sha256: 7b2e...)
  config_snapshot: configs/snapshots/EXP-047.yaml
  seed: 42
  val_metric: {name: aucpr_TRAS, value: 0.71, split: group50_fold_mean}
  reproducible: true
  notes: CDR-biased masking. Beat uniform masking by 0.03 AUC-PR.
  supersedes: MDL-019
```

**Anything not in the registry cannot appear in the final report.**

---

## 7. Research log

`reports/experiments.csv` holds one row per experiment; `docs/research_log_DD_MM_YY.md` (one dated file per session, most recent: [`docs/research_log_05_10_26_phase15e.md`](docs/research_log_05_10_26_phase15e.md)) holds one narrative entry per week.

| Field | Example |
|---|---|
| exp_id | EXP-047 |
| date | 2026-09-14 |
| hypothesis | CDR-biased masking beats uniform for downstream bin prediction |
| tier | Tier 3 -> Tier 1 |
| data_version | clusters/rep90_v2 |
| split | GroupKFold, 50% identity, frozen |
| model_id | MDL-023 |
| metric | AUC-PR (TRAS) |
| result | 0.71 vs 0.68 |
| conclusion | Confirmed, modest effect |
| reproducible | yes |
| next | Test on PERT bin |

Log negative results with identical discipline. By December this file is a large part of what makes the work read as research.

---

## 8. Timeline

Two tracks, so an engineering delay does not block scientific progress and vice versa.

| Week | Engineering track | Science track |
|---|---|---|
| 1 | 0B: scaffold, `submit.py`, registry, **null submission** | 0A: biology; 0C: literature |
| 2-3 | Clustering pipeline, cache infrastructure | Phase 1: EDA, split design |
| 4 | Split generation, frozen | **Phase 2: G3 go/no-go** |
| 4-5 | Prior computation code | Phase 3: composite prior; **prior-only submission** |
| 5+ | Phase 8A infrastructure (background) | — |
| 6-8 | Feature pipeline | Phase 4: classical baseline |
| 8-11 | MLM training harness | Phase 5: adaptation study |
| 10-13 | Embedding cache scale-up | Phase 6: encoder comparison |
| 12-14 | External data ingestion | **Phase 7: external validation** |
| 12-16 | Docking orchestration | Phase 8A: structural runs |
| 14-16 | Ensemble infrastructure | **Phase 8B: uncertainty** |
| 15-17 | Fusion code | Phase 9: fusion, calibration |
| 17 | Ablation runner | **Full ablation ladder** |
| 17-20 | Packaging, Docker, clean-clone test | Phase 10: report writing |
| Reserve | 3 weeks | You will use them |

**Two non-negotiable dates:** the week-1 format-valid null submission, and the week-5 prior-only submission. After week 5, every remaining week is improvement on a working system rather than a race to have anything at all.

---

## 9. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Residue numbering mismatch | Medium | Fatal | Single numbering module; format-valid submission week 1 |
| Competition data too sparse (G3) | Medium | Severe | Documented structure-first pivot; Tiers 2 and 3 survive |
| Random-split leakage | High if unaddressed | Severe | Cluster-aware CV from Phase 1, three thresholds |
| **SAbDab structures in model training data** | **High** | **Severe** | **Mandatory deposition-date filtering in Phase 7** |
| Competition-assayed clones a biased subset | Medium | Moderate | Test in Phase 2; document in limitations |
| Catastrophic forgetting during adaptation | Medium | Moderate | LoRA path, low LR, frozen control in every comparison |
| Perplexity improves, downstream does not | High | Low | Expected outcome; report as a negative result |
| Co-folding fails on antibody-antigen | High | Moderate | Restraint-guided docking as a parallel route, not a backup |
| Compute overrun at 1.84M | Medium | Severe | P1 and P2: clustered embedding, 150M sweeps, hash-keyed cache |
| Camelid-divergence hypothesis wrong | Medium | Low | Cheap to test, ablated as A2b, dropped if negative |
| Bins heavily imbalanced | Medium | Moderate | Leave-one-bin-out exposes it; report honestly |
| Stalling in Phase 0 | Medium | High | Hard 5-day stops with written exit criteria |
| Overfitting to a 7-target evaluation | High | Moderate | Flooring, hedged spread, uncertainty routing |
| Licensing blocks release (G9) | Low | Moderate | Check week 1; keep code and data separable in the repo |
| **Plan too large to execute solo alongside coursework** | **High** | **Severe** | **Section 11 triage path** |

---

## 10. Publication realism

Calibrated expectations, most to least likely:

1. **A GitHub repository plus a technical report.** Certain, if the plan is followed. Portfolio value is high and immediate.
2. **A bioRxiv preprint.** Very achievable. The adaptation study (A6 vs A5) and the competition-assay result (A9 vs A8) are each preprint-worthy on their own, positive or negative.
3. **NeurIPS competition track proceedings.** Contingent on placement and on the competition having associated proceedings, which is announced separately. Not something to plan around.
4. **A workshop paper** at an ML-for-structural-biology or computational-immunology venue. Plausible if the adaptation study is clean, especially with Phase 7 external validation, which is what elevates it from a competition writeup to a result.
5. **A full venue paper.** Would need substantially more than the competition provides: multiple antigens, broader external validation, probably a collaborator with wet-lab confirmation. Not a goal for this timeline.

Aim at outcome 2, treat 4 as upside, and do not compromise the competition work chasing 5.

**Practical consequence:** write the report incrementally. `reports/adaptation_study.md` and `reports/external_validation.md` are written when the experiments finish, while the reasoning is fresh, in prose close to final.

---

## 11. Minimum viable path

This plan is ten phases over twenty weeks, executed solo, alongside final-year coursework. **The most likely failure is not a wrong hypothesis; it is an over-engineered plan that never ships.** This section exists so that falling behind is a triage decision rather than a crisis.

### The irreducible core

Four things. If only these get done, the project succeeded.

1. **Week 1: format-valid null submission.** Non-negotiable.
2. **Week 4: G3 answered**, with a written go/no-go decision.
3. **Week 5: composite-prior submission.** A real, defensible entry with zero machine learning.
4. **Week 8: classical bin classifier fused with the prior.** A complete, honest end-to-end pipeline.

Everything from Phase 5 onward is upside.

### Cut order

Cut from the top of this list first:

| Cut | What is lost |
|---|---|
| 1. Deep sequence models (Phase 6, second half) | Little. Likely to lose to gradient boosting anyway. |
| 2. ProtT5 and AbLang comparison arms | One table. Keep the ESM-2 frozen-versus-adapted comparison. |
| 3. Co-folding Route A (Phase 8A) | Some ensemble diversity. Restraint-guided docking is the higher-value route. |
| 4. MC dropout and conformal prediction (Phase 8B) | Little. Keep deep ensembles and route disagreement. |
| 5. AVIDa external validation (Phase 7) | The representation-transfer claim. **Keep SAbDab-nano**; it validates the actual task. |
| 6. Camelid divergence term (A2b) | An interesting hypothesis. Cheap enough that it should survive most cuts. |
| 7. Full ablation ladder | **Do not cut entirely.** Reduce to A2, A4, A6, A9. Those four carry the argument. |

### What never gets cut

- Frozen splits and cluster-aware CV. Without them every number is meaningless and the report is unpublishable.
- The submission assertion suite.
- The research log.
- The limitations section.

Cutting scope is a legitimate research decision and is recorded in the log as one, with reasoning. Cutting rigour is not, and it turns twenty weeks of work into an anecdote.

---

## 12. What good looks like

Independent of leaderboard position, this project should produce:

1. A reproducible pipeline running from clean clone to valid submission.
2. **Does domain-adaptive pretraining on 1.84M VHH sequences improve epitope prediction?** (A6 vs A5). Not cleanly published for nanobodies.
3. **How much epitope information do competition assays actually carry?** (A9 vs A8). A real finding either way.
4. **Does camelid immunogenicity predict epitope location?** (A2b vs A2). Novel and cheap.
5. External validation on date-filtered SAbDab-nano, which is what separates a competition writeup from a result.
6. An honest protein-language-model comparison on VHH data, negative results included.
7. A research log dense enough to sustain an hour of technical conversation.

The 7-target evaluation makes final rank substantially luck. Items 2 through 7 are not.

---

## Data and licensing

Challenge data is provided by COGNANO, Inc. through the SEPIQ consortium and is **not redistributed in this repository**. `data/raw/` is gitignored. Obtain access through the official challenge process (gated HuggingFace dataset, manual approval).

**G9 is now answered** (`docs/gates.md`): non-commercial, SEPIQ-participation-or-approved-research only, no redistribution of the dataset or substantial subsets, no attempting to reconstruct hidden evaluation labels/Cryo-EM ground truth, must cite SEPIQ/COGNANO. This repo's own code and aggregate statistics (row counts, class balances, distribution summaries) are publishable under those terms; trained checkpoints and embedding caches are a judgment call pending explicit organizer confirmation, not a clean yes. See `docs/gates.md` G9 for the full artifact-by-artifact breakdown.

Code license: not constrained by G9 (the data terms restrict the data, not code written against it) — free choice by the author.

---

## Acknowledgements

Challenge organised by the Epitope Prediction Challenge Committee (SEPIQ, London), co-organised with CAPRI, OpenFold, AMED-BINDS, and COGNANO, Inc.
