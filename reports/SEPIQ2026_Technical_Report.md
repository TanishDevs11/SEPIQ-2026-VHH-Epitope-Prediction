# SEPIQ 2026 VHH Epitope Prediction: Technical Report

**Authors:** Tanish N, Hemalakshmi P

**Date:** August 2026

**Challenge:** SEPIQ 2026 VHH-Epitope-Prediction Challenge, HER2 Track A

---

## 1. Abstract

This project developed a pipeline for blind prediction of HER2 epitopes from camelid VHH (nanobody) sequences for the SEPIQ 2026 challenge. The pipeline comprises competition-assay-derived bin classifiers, a composite structural prior from co-crystal structures (PDB 1N8Z, 1S78), restraint-guided rigid-body docking, and an uncertainty-based coverage detector. The central finding, reported honestly, is that the plain composite HER2 prior (a VHH-agnostic surface score from known antibody footprints) outperforms every piece of per-VHH machinery this project built, including the bin-to-footprint classifier, both docking arms, and a reasoned fusion of all three, on real HER2 ground truth from 9MTE/9MTX (mean PR-AUC 0.0686 vs. 0.0467/0.0375/0.0342/0.0496; source: `reports/phase9/README.md`). The dominant source of error is a coverage ceiling: 80% of real VHH-HER2 epitope mass sits in Domains I/III, which the structural supervision (Domains II/IV only) has essentially no dedicated information about (source: `reports/phase10_domain_coverage/README.md`). Restraint-guided docking does beat blind docking as a general mechanism (n=232 diverse complexes, sign-test p=0.007; source: `reports/phase7_external/README.md`), but this general result does not transfer to the specific HER2 target with its current supervision gap. The competition-assay bridge (the thesis that competition with trastuzumab implies occupancy of its footprint) remains externally untestable. An attempted Composite Prior v2, incorporating accessibility, protrusion, nanobody-epitope propensity, and camelid-divergence terms, returned NO-GO: it did not beat v1 on either the n=234 external corpus or on real HER2 ground truth (source: `reports/phase13_reevaluation/README.md`).

---

## 2. Problem and Data

**Task.** Given a VHH amino-acid sequence, predict which residues of the HER2 extracellular domain (ECD) it contacts. Track A: per-residue contact probabilities, scored by PR-AUC (source: `docs/gates.md`, G5).

**Dataset.** The SEPIQ 2026 training release (COGNANO AVIDa-hHER2) contains 1,843,875 VHH sequences from a single alpaca ("Marin"), of which 19,367 (1.05%) carry a resolved binder/non-binder label, and 7,316 (0.40%) are confirmed binders. Five blind VHH targets are scored (ONU11, ONU13, ONU23, ONU24, ONU429); one (ONU11) is labeled "noise," not a confirmed binder (source: `docs/gates.md`, G6; `docs/g3_verdict.md`).

The core asymmetry: 1.84 million training sequences, 5 (originally expected 7) scored targets. Representation learning has abundant data; final scoring has almost none.

**Three-tier supervision.** The project organized supervision into three tiers: (1) competition-assay-labeled binders (3,746 clones, 51.2% of binders), the only signal that directly localizes where a VHH binds on HER2; (2) binder/non-binder labels (19,367 clones); (3) the full 1.84M unlabeled corpus for self-supervised representation (source: `docs/g3_verdict.md`, `docs/supervision_strategy.md`).

**G3 verdict: PROCEED SIMPLIFIED.** Of 7,316 labeled binders, 3,746 (51.2%) carry at least one competition-assay value. This fell inside the roadmap's 1,000-5,000 bracket, leading to a SIMPLIFIED pipeline (binary competition heads with heavy regularization) rather than the full three-tier deep-model pipeline or a structure-first pivot (source: `docs/g3_verdict.md`).

**Competition assays.** Three competitor antibodies: trastuzumab (Domain IV, PDB 1N8Z), pertuzumab (Domain II, PDB 1S78), and RabMAb (clone D8F12, no known co-crystal structure, UNLOCALIZABLE). Coverage per antibody among binders: trastuzumab 2,874 (39.3%), pertuzumab 2,768 (37.8%), RabMAb 3,024 (41.3%). A real, quantifiable bias exists: competition-assayed binders have roughly 2x the NGS read count of non-assayed binders (median 56 vs. 26 reads), driven by sequencing depth requirements for the additional blocked sublibraries (source: `docs/g3_verdict.md`).

---

## 3. Methods

### 3.1 EDA and Frozen Split (Phase 1)

Distributional EDA (sequence composition, length, read depth, IE-scores, label balance) confirmed the G3 counts and identified the dataset's structure (source: `reports/eda/README.md`).

**Clustering.** The 19,367 labeled clones were clustered with MMseqs2 at 90%, 70%, and 50% sequence identity. The plan originally proposed 50% identity as the honest generalization estimate, but this was reversed by the data: at 70%/50% identity, the labeled set collapses into 291/24 clusters, with two clusters absorbing 61-62% of all labeled data, making balanced splitting impossible. At 90% identity: 8,186 clusters, 77% singletons, a 5x reduction in near-duplicate train/test leakage versus random splitting (source: `reports/clustering/README.md`, `reports/clustering/redundancy.md`).

**Why 90%, not 50%.** Every VHH in this corpus shares one alpaca's framework-dominated scaffold. Below ~90% identity, clustering mostly measures "is this a VHH domain" rather than true clonal relatedness. 90% was the only threshold where the labeled set is simultaneously splittable and meaningfully protected against near-duplicate leakage (source: `reports/clustering/README.md`).

**Frozen split.** A 5-fold StratifiedGroupKFold on the 90% clustering: fold 0 reserved as a never-tuned-against held-out test set, folds 1-4 as the CV pool. `data/processed/splits.parquet` frozen at this point, never regenerated (source: `reports/clustering/verification.md`).

![Labeled-clone clustering collapses below 90% identity](d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\clustering\figures\cluster_collapse.png)
*Figure 1: Cluster collapse below 90% identity. At 70%/50%, labeled clones collapse into 291/24 clusters. Source: `reports/clustering/figures/cluster_collapse.png`.*

### 3.2 Competition-Assay Label Construction (Phase 2)

**Baseline differencing.** Each competition-arm IE-score was differenced against its matched same-phase Her2 baseline column, per the sign convention (higher blocked-arm IE-score relative to baseline indicates competition; source: `docs/assay_dictionary.md`). This cost a further ~40% attrition beyond raw data availability, because the matched Her2 baseline is itself the scarcest phase-1st column (source: `reports/phase2/baseline_differencing.md`).

**Continuous vs. binary target.** The differenced signal is discrete at low read depth (98.5% of values collapse onto 4 exact numbers at 1-9 reads) but unimodal at every depth, with no natural valley to cut at. A hard binary threshold at +/-1.3 discards 51-68% of the usable population. Decision: CONTINUOUS regression on the baseline-differenced score, gated to binder + non-missing + depth-ok, giving 1,698/1,641/1,810 usable labels for trastuzumab/pertuzumab/RabMAb respectively (source: `reports/phase2/README.md`, `reports/phase2/supervision_labels.md`).

![Competition signal discreteness by read depth](d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\phase2\figures\discreteness_by_depth.png)
*Figure 2: At 1-9 total reads, 98.5% of differenced values collapse onto 4 exact numbers; by 300+ reads, the signal is genuinely continuous. Source: `reports/phase2/figures/discreteness_by_depth.png`.*

### 3.3 Classical ML Baseline (Phase 4)

**Features.** 36 handcrafted sequence descriptors plus 86 CDR-region features (CDR1/CDR2/CDR3 composition, length, charge, hydrophobicity, aromaticity via ANARCI/IMGT numbering). ANARCI validated on 19,365/19,367 sequences; CDR3 mean length 14.7 aa (range 4-29), the hallmark W47G camelid substitution present in 97.2% (source: `reports/phase4/README.md`).

**Model sweep.** 7 models (logistic L1/L2, random forest, XGBoost, LightGBM, CatBoost, SVM) x 2 feature arms (handcrafted only vs. handcrafted+CDR) x 3 competitors, cluster-grouped CV.

Best per-competitor results (random_forest, handcrafted+CDR): trastuzumab CV 0.968 +/- 0.029, frozen-test 0.946; pertuzumab CV 0.977 +/- 0.012, frozen-test 0.935; RabMAb CV 0.765 +/- 0.039, frozen-test 0.514 (source: `reports/phase4/README.md`).

**CDR features: real but modest.** 21/21 model x competitor comparisons showed CDR features improving CV mean (sign-test p=4.8e-7), but only 1 of 21 individual deltas exceeded its own fold-to-fold noise band. The aggregate consistency is the evidence, not any single comparison. SHAP confirms CDR3 features are 50-55% of top-20 feature importance mass (source: `reports/phase4/README.md`).

**RabMAb verdict.** Labels sound, signal genuinely weaker (frozen-test PR-AUC 0.514 vs. trastuzumab 0.946), no known co-crystal structure. Kept as secondary target (source: `reports/phase4/rabmab_verdict.md`).

### 3.4 Embedding Comparison (Phase 6)

**ESM-2 150M** embeddings generated for all 19,367 labeled sequences. Neither `esm2` alone nor `combined_esm2` (handcrafted+CDR concatenated with ESM-2) showed a consistent win over Phase 4's handcrafted+CDR baseline: 3/9 wins across the model x competitor grid, sign-test p=0.51 (source: `reports/phase6/README.md`).

**Distance-decay finding.** In the far-training-distance bucket (low sequence identity to training), embeddings showed a sharply growing advantage for trastuzumab and pertuzumab with logistic_l2 (delta up to +0.245), but this pattern was absent for random_forest (0/6) and for RabMAb with either model (0/4). Only 4/12 combinations showed the growing-advantage pattern (source: `reports/phase6/distance_decay.md`).

**Domain adaptation gate: DEFER.** Since frozen ESM-2 mostly did not clear the handcrafted+CDR noise band, the smaller adapted-vs-frozen delta that Phase 5 (domain-adaptive pretraining) would measure was judged unlikely to be detectable. Deferred in favor of the structural pipeline (source: `reports/phase6/adaptation_gate.md`).

### 3.5 Composite HER2 Prior and Structural Pipeline (Phase 3/7/8A)

**Composite prior.** Real heavy-atom (<=4.5 Angstrom) contacts computed from PDB coordinates: trastuzumab (1N8Z) direct contacts span residues 557-605 (Domain IV), pertuzumab (1S78) direct contacts span 128-315 (Domain II). After 6-8 Angstrom KD-tree spatial dilation: 47-residue trastuzumab footprint, 118-residue pertuzumab footprint, non-overlapping. SASA burial mask (Bio.PDB Shrake-Rupley) removes 296/630 residues as buried. RabMAb: no footprint (UNLOCALIZABLE). `src/priors.py` (source: `reports/phase7/README.md`).

**Bin-to-footprint projection.** A retrained random_forest bin classifier (leave-target-out, excluding the 5 blind targets) scored 4/4 direction-correct on genuinely held-out targets for trastuzumab and pertuzumab compete/no-compete calls. Combined with structural footprints: `score(r,v) = 0.4*P(tras|v)*tras_footprint(r) + 0.4*P(pert|v)*pert_footprint(r) + 0.2*background_prior(r)`, hard-masked by exposure (source: `reports/phase7/README.md`).

**VHH structure ensembles.** NanoBodyBuilder2 (ImmuneBuilder): all 15 target clones folded as 4-member ensembles, mean CA spread 0.5-1.0 Angstrom. IgFold: checkpoint incompatible with PyTorch >=2.6 security default, clean-skipped (source: `reports/phase7/README.md`).

**Thesis test: restraint-guided vs. unrestrained docking (A9 vs. A8).** A custom CA-level rigid-body docking sampler implementing Ambiguous Interaction Restraint (AIR) mechanics. A8 places the ligand with uniform random anchor; A9 biases toward the competition-assay footprint and faces CDR3 toward it.

Result on n=7 evaluable clones (all trastuzumab-only):
- FAR bucket (n=3): mean PR-AUC A8=0.197, A9=0.198 (a statistical tie)
- NEAR bucket (n=4): mean PR-AUC A8=0.132, A9=0.322
- ALL (n=7): sign-test p=0.45

**Verdict: the docking thesis is not confirmed in the far bucket that matters most** (source: `reports/phase7/README.md`).

![Per-clone PR-AUC: A8 unrestrained vs A9 restrained](d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\phase7\figures\thesis_test_pr_auc.png)
*Figure 3: Per-clone PR-AUC, A8 (blue) vs. A9 (orange), sorted by training-set similarity. The shaded FAR bucket shows no consistent A9 advantage. Source: `reports/phase7/figures/thesis_test_pr_auc.png`.*

![Contact frequency profile for ONU13](d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\phase7\figures\contact_frequency_profile.png)
*Figure 4: Per-residue contact frequency for ONU13. Restraint-guided A9 (orange) concentrates inside the true trastuzumab footprint; unrestrained A8 (blue) is diffuse. Source: `reports/phase7/figures/contact_frequency_profile.png`.*

![3D docking render for ONU13](d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\phase7\figures\docking_structural_render.png)
*Figure 5: Real 1N8Z HER2 coordinates, colored by docked-ensemble contact frequency. A9 (right) concentrates on the Domain IV tip; A8 (left) is diffuse. Source: `reports/phase7/figures/docking_structural_render.png`.*

### 3.6 External Validation (Phase 7)

Three claims, kept strictly separate:

**CLAIM A: Machinery generalization (n=232).** Restraint-guided docking tested on 232 real, scorable nanobody-antigen complexes from SAbDab-nano (not HER2). A9 restraint: generic relative-SASA signal, not competition-assay footprint. Result: mean PR-AUC A8=0.1247, A9=0.1403; A9 wins 137/232; sign-test p=0.007. Strongest in novel antigens (p=0.0118). One honest finding: DockQ-style/fnat disagrees in direction with PR-AUC (A9's restraint spreads mass toward better regions on average without making any one pose land exactly on the true interface). Source: `reports/phase7_external/README.md`.

**CLAIM B: Real HER2 recovery (n=3).** The full frozen HER2 pipeline tested on 3 real VHHs from 9MTE/9MTX. 2 of 3 (27A05, 29E09) bind Domain I/III, where structural supervision has zero information: every route at or near chance. The one VHH touching a covered domain (47D05) is recovered only by the VHH-agnostic composite prior (PR-AUC 0.1234, 5.1x base rate), not by bin-to-footprint (0.0577) or docking (both near base rate). Docking is weakest or near-weakest on all 3 cases. Source: `reports/phase7_external/README.md`.

**CLAIM C: Competition-assay bridge.** Externally untestable. None of the 232 CLAIM A antigens carry competition data (not HER2); the 9MTE/9MTX VHHs have no published competition results. Supported only by the internal leave-target-out result (4/4 direction-correct). Source: `reports/phase7_external/README.md`.

### 3.7 Uncertainty Estimation (Phase 8B)

Route disagreement (Jensen-Shannon divergence between composite_prior, bin_to_footprint, and docking_A8) validated as a directional out-of-coverage detector: the one covered case (47D05) has the lowest disagreement of all 8 targets; both out-of-coverage cases sit above it. Top-19 overlap: 0% for both out-of-coverage cases vs. 10.5% for the covered case. A median-split HEDGE/TRUST rule gets 3/3 correct on real ground truth. RandomForest per-tree variance does NOT corroborate (measures VHH-sequence novelty, not structural coverage). Source: `reports/phase8b/README.md`.

### 3.8 Fusion and Final Submission (Phase 9)

**Ground truth tested first.** On 3 real HER2 cases (27A05, 47D05, 29E09):

| Route | Mean PR-AUC |
|---|---:|
| composite_prior | **0.0686** |
| bin_to_footprint | 0.0467 |
| uniform floor | 0.0439 |
| docking_A8 | 0.0375 |
| docking_A9 | 0.0342 |

Fusion weights (0.20*bin_to_footprint + 0.30*docking_A9 + 0.50*composite_prior) set by reasoning, never fit to the 3 real cases: mean fusion PR-AUC 0.0496, below prior-alone 0.0686, losing on all 3 cases. **Deployed route: composite_prior alone.** Source: `reports/phase9/README.md`.

**Full ablation ladder:**

| Config | Mean PR-AUC | Description |
|---|---:|---|
| A0 | 0.0321 | Fully uniform |
| A9 | 0.0342 | Restraint-guided docking alone |
| A8 | 0.0375 | Unrestrained docking alone |
| A1 | 0.0439 | SASA exposure mask only |
| A4 | 0.0467 | Bin classifier to footprint |
| A10 | 0.0496 | Reasoned fusion |
| **A2** | **0.0686** | **Composite prior alone (deployed)** |

Both docking arms fail to clear the trivial SASA-exposure baseline (A1). Source: `reports/phase9/README.md`.

### 3.9 G2b Numbering Closure

Organizer email (2026-08-16) provided the exact HER2 construct: UniProt P04626 full-length numbering (signal peptide included), ECD residues 1-624 plus an excluded C-terminal His tag. An offset audit found 1N8Z/1S78 use MATURE numbering: a verified uniform +22 offset (zero mismatches across 1,704 checked residue identities). Before this closure, `src/priors.py` used PDB author numbers directly, a silent -22 identity shift on every structural artifact. Corrected footprints land correctly: trastuzumab in Domain IV (full-length 579-624), pertuzumab in Domain II (full-length 150-337). All Phase 7/8B/9 conclusions re-verified and hold. Source: `reports/g2b_closure.md`.

### 3.10 Post-Phase-9 Extension (Phases 10E-13E)

**Phase 10E: Coverage gap quantified.** Epitope catalog expanded from 3 to 5 real VHH-HER2 poses (adding 7QVK/NM-02 and 5MY6/2Rs15d). Every one of the 5 touches Domain I. 80% of pooled real epitope mass (65 residues) sits in Domain I/III; 69.2% of all real epitope residues are uncovered by any current footprint. Domain III has zero prior coverage. Source: `reports/phase10_domain_coverage/README.md`.

![Coverage gap visualization](d:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\reports\phase10_domain_coverage\figures\real_epitope_structural_render.png)
*Figure 6: Left: current structural prior (blue, Domains II/IV). Right: real epitope catalog touch count (orange, concentrated in Domain I). Source: `reports/phase10_domain_coverage/figures/real_epitope_structural_render.png`.*

**Phase 11E: Camelid-divergence prior.** General cross-antigen test (n=94 human-origin structures with resolvable alpaca ortholog): sign-test p=0.294, NOT CONFIRMED. Mean delta +0.0496, median +0.0180, direction positive but not significant. HER2-specific: real epitopes at ~2x background divergence (15.4% vs. 7.7%), Domain I most divergent ECD domain, suggestive but underpowered. Source: `reports/phase11_camelid_divergence/README.md`.

**Phase 12E: Composite Prior v2.** Four candidate terms ablated on n=234 external corpus: accessibility (p=9.0e-63), protrusion (p=8.8e-49), nb_epitope_propensity (p=1.1e-34), camelid_divergence (p=4.5e-6, n=94 subset). All individually significant. Combined as v2 with 0.5 weight to v1 static prior and 0.5 split proportionally among gated terms. Real but modest Domain I/III uplift (top-100 Domain III count 0 to 9, real-epitope recall 14 to 16/65). Source: `reports/phase12_improved_prior/README.md`.

**Phase 13E: Composite Prior v2 re-evaluation: NO-GO.** On n=234 corpus: v2's blending recipe does not beat the single best solo term (p=0.266) or naive average (p=0.647). On 5 real HER2 poses (per-case metric): v2 worse than v1 on average (mean PR-AUC 0.0715 vs. 0.0605; 2 real losses outweigh 3 small wins). DO-NO-HARM held; v1 and `submissions/latest.csv` unchanged. Source: `reports/phase13_reevaluation/README.md`.

---

## 4. Key Findings

**Finding 1: The composite prior beats all per-VHH machinery on real HER2 ground truth.** Mean PR-AUC 0.0686 (composite_prior) vs. 0.0467 (bin_to_footprint), 0.0375 (docking_A8), 0.0342 (docking_A9), 0.0496 (fusion). Both docking arms fail to clear even the trivial SASA-exposure baseline (0.0439). Source: `reports/phase9/README.md`.

**Finding 2: The competition-assay thesis is directionally confirmed on the classifier but not on docking for HER2.** The bin classifier correctly predicts trastuzumab/pertuzumab compete-or-not direction 4/4 on held-out targets (source: `reports/phase7/README.md`). The docking thesis test shows a far-bucket tie (A8 0.197 vs. A9 0.198, n=3; source: `reports/phase7/README.md`). However, restraint-guided docking DID beat blind docking on the n=232 general external set (p=0.007; source: `reports/phase7_external/README.md`). These are genuinely different claims about different things.

**Finding 3: 80% of real HER2-nanobody epitope mass sits in Domains I/III, which the structural supervision barely covers.** Domain III has exactly zero prior coverage; Domain I has only incidental pertuzumab-dilation spillover (27.2%). This is the dominant source of error, not fixable by reweighting fusion. Source: `reports/phase10_domain_coverage/README.md`.

**Finding 4: Composite Prior v2 did not beat v1: NO-GO.** Individually significant terms did not produce a winning blend. The DO-NO-HARM rule correctly prevented deployment. Source: `reports/phase13_reevaluation/README.md`.

**Finding 5: Camelid-divergence is directional but not confirmed.** General test p=0.294 (n=94). HER2-specific 2x enrichment is suggestive but underpowered. Source: `reports/phase11_camelid_divergence/README.md`.

---

## 5. Limitations

This section is intentionally substantial.

**n=7 variance.** Every ground-truth number comes from 3 real HER2 cases, and the challenge scores 5 targets. No claim should be read as more precise than "a real, small-sample direction." Source: `reports/phase9/README.md`.

**Domain II/IV-only supervision; Domain I/III gap.** The structural prior is built from only 2 of HER2's 4 ECD domains. 80% of real epitope mass sits in the 2 uncovered domains. This is a structural gap in the available co-crystal literature (only trastuzumab and pertuzumab have known HER2 co-structures usable for footprint construction), not a design failure. Source: `reports/phase10_domain_coverage/README.md`.

**Competition-assay bridge externally untestable (CLAIM C).** The thesis that "competes with trastuzumab implies occupies its footprint" is supported only by internal evidence (4/4 leave-target-out direction accuracy). No external dataset found in this project carries both competition-assay results and solved epitope structures for the same HER2-binding VHHs. Source: `reports/phase7_external/README.md`.

**Camelid-divergence underpowered.** The general test (n=94) was properly powered but returned p=0.294. The HER2-specific qualitative check (n=5 non-independent poses, 65 pooled residues) is suggestive but cannot stand alone as statistical evidence. Source: `reports/phase11_camelid_divergence/README.md`.

**Docking-metric disagreement.** DockQ-style/fnat (strict single-best-pose) disagrees in direction with PR-AUC (soft, aggregated). A9's restraint spreads probability mass toward better regions on average without making any one pose land exactly on the true interface. Source: `reports/phase7_external/task2_claim_a_verdict.md`.

**90%-identity CV optimism.** Cross-validation measures generalization to VHHs that share >=90% identity with training data. The blind targets may be less similar, and the 5 genuinely blind targets are from the same challenge, not confirmed near-duplicates. Every CV metric should be read as an upper bound. Source: `reports/phase2/README.md`, `reports/clustering/README.md`.

**Read-depth bias in Tier-1 labels.** Competition-assayed binders have ~2x the NGS read count of non-assayed binders. The classifier may generalize worse to lower-abundance binders. Source: `docs/g3_verdict.md`.

---

## 6. Reproducibility

**Frozen splits.** `data/processed/splits.parquet` generated once (Phase 1) and never regenerated. Every experiment uses the same split (source: `reports/clustering/verification.md`).

**Single-source numbering.** All HER2 residue indexing routes through `src/her2_numbering.py` (P04626 full-length, residues 1-624). No hardcoded residue ranges elsewhere. The +22 PDB-to-full-length offset is verified across 1,704 residue positions with zero mismatches (source: `reports/g2b_closure.md`).

**Invariant discipline.** Every phase report ends with an invariant check: `her2_numbering.py` byte-identical, frozen artifacts untouched, pytest green (43/43 as of Phase 9). Source: all phase README.md files.

**G9 licensing.** COGNANO terms prohibit redistribution of data or substantial subsets. Code and aggregate statistics are publishable. Trained checkpoints are a judgment call, not published without organizer confirmation. Source: `docs/gates.md`, G9.

---

## 7. Current Status

A validated submission exists (`submissions/latest.csv`): composite_prior for all 5 blind targets, routed through spread discipline, 3,120 rows (5 targets x 624 residues), `python -m src.submit --validate` 5/5 PASS (source: `reports/phase9/task4_final_submission.md`).

**Blocked only on the unreleased official Track A format (Phase 14E pending).** The extension (Phases 10E-13E) is complete; nothing proven beats the Phase 9 submission, which remains the fallback per DO-NO-HARM. Source: `README.md` status board.

---

## 8. References

1. **UniProt P04626** (Human ERBB2/HER2). Full-length sequence used as the official scoring construct (residues 1-624).
2. **PDB 1N8Z.** Trastuzumab Fab-HER2 ECD co-crystal structure. Domain IV contacts (residues 557-605 mature, 579-627 full-length).
3. **PDB 1S78.** Pertuzumab Fab-HER2 ECD co-crystal structure. Domain II contacts (residues 128-315 mature, 150-337 full-length).
4. **PDB 9MTE, 9MTX.** Real VHH-HER2 co-structures (deposited Jan 2025, post-ESM-2 training cutoff). Three VHHs: 27A05, 47D05 (9MTE), 29E09 (9MTX). Used as CLEAN ground truth.
5. **PDB 7QVK.** VHH NM-02 (Camelus bactrianus) bound to HER2. MEMORIZED (deposited 2022). Used for epitope cataloging only.
6. **PDB 5MY6.** VHH 2Rs15d (Camelus dromedarius) bound to HER2. MEMORIZED (deposited 2017). Used for epitope cataloging only.
7. **ESM-2** (Lin et al., 2023). Protein language model. 150M parameter variant used for embedding comparison.
8. **NanoBodyBuilder2 / ImmuneBuilder** (Abanades et al., 2023). VHH structure prediction. Used for 4-member ensemble folding.
9. **SAbDab / SAbDab-nano.** Structural Antibody Database. Used for external validation structure mining.
10. **AVIDa-hIL6** (Tsuruta et al., NeurIPS 2023). COGNANO's published nanobody dataset for IL-6. Referenced for immunogen-construct methodology parallel.
11. **MMseqs2** (Steinegger and Soding, 2017). Sequence clustering. Used at 90/70/50% identity thresholds.
12. **ANARCI / IMGT numbering** (Dunbar and Deane, 2016). VHH residue numbering via HMMER.
13. **SEPIQ 2026 / COGNANO VHH-Epitope-Prediction Challenge.** HuggingFace Space: sepiq-2026/SEPIQ-2026-Challenge. Dataset: sepiq-2026/SEPIQ-2026-training-data.
