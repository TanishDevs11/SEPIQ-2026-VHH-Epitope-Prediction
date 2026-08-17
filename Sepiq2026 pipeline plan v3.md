# SEPIQ 2026 VHH-Epitope-Prediction Challenge: Research Pipeline (v3, final)

**Author:** Tanish N
**Track focus:** Track A (residue-level, primary), Track B (atomic-level, secondary output of the same pipeline)
**Status:** Phase 0 planning
**Version:** 3.0 (final planning version; further changes go in the research log, not here)
**Last updated:** 2026-07-21

**Changes from v2:** uncertainty estimation added as Phase 8B, scoped correctly for n=7; external validation promoted to its own phase with per-dataset claims separated; composite structural prior replacing SASA-only, including a camelid-divergence immunogenicity term; prioritised computation formalised; science and engineering tracks separated; model registry, automated reporting, and reproducibility criteria added; **minimum viable path added as Section 12**.

---

## 0. Guiding thesis

The scored task: given a VHH sequence, output a probability for every residue of the HER2 extracellular domain that it lies in the antigen-antibody interface.

Available data: approximately **1.84 million VHH sequences**, a labelled binder / non-binder subset against HER2, and competition assay data against known antibodies.

Note the ratio: 1.84 million training sequences, 7 scored targets. Representation learning has abundant data; final scoring has almost none. Every design decision follows from that asymmetry. It is also why uncertainty (Phase 8B) matters nearly as much as accuracy.

### 0.1 The bridge

A binder/non-binder classifier answers "does it bind," not "where." The submission requires "where." One mechanism closes the gap:

> **Competition assays are the strongest epitope supervision in the dataset.**

A VHH competing with trastuzumab occupies or occludes the trastuzumab footprint on HER2 domain IV. Competing with pertuzumab implicates the pertuzumab footprint on domain II. Both footprints are known at atomic resolution. Competition data converts a subset of clones from "binder" into "binder at approximately this location."

**This entire thesis is conditional on gate G3.** Until the released data is inspected, treat every phase depending on Tier 1 labels as provisional. If G3 fails, pivot immediately to the documented structure-first fallback (Section 4, Phase 2). Do not attempt to force the hypothesis.

### 0.2 Three tiers of supervision

| Tier | Data | Volume | What it teaches |
|---|---|---|---|
| **Tier 1: Epitope supervision** | Competition-labelled binders | Smallest | Sequence-to-location mapping. The only tier that directly supervises the scored task. |
| **Tier 2: Binding supervision** | All binder / non-binder labels | Large | What makes a HER2 binder: CDR usage, paratope physicochemistry, framework tolerance. Supports multi-task learning and pseudo-labelling. |
| **Tier 3: Unlabelled sequence** | Full 1.84M corpus | Enormous | VHH sequence statistics, CDR3 grammar, framework covariation. Exploited by self-supervised domain adaptation. |

Tier 3 shapes the representation, Tier 2 shapes the encoder via an auxiliary head, Tier 1 supervises the output head.

### 0.3 Pipeline

```
1.84M VHH corpus
    -> [Tier 3] domain-adapted protein LM
    -> [Tier 2] binder-aware encoder (auxiliary head)
    -> [Tier 1] epitope bin classifier
    -> HER2 composite structural prior
    -> restraint-guided structural refinement
    -> fusion + calibration + uncertainty
    -> per-residue probabilities   (Track A)
    -> ranked complex structures   (Track B)
```

One pipeline, two submissions.

### 0.4 Design constraints

1. Seven scored VHHs. Variance dominates. Optimise for robustness, not marginal validation AUC.
2. Correct subdomain on 5 of 7 beats perfect calibration in the wrong region.
3. Nothing expensive is computed twice, and nothing expensive is computed on data that does not need it.
4. A format-valid submission exists from week 1 onward and is never allowed to lapse.
5. Every claim in the final report must be reproducible from a frozen artifact.

---

## 1. Hard gates

| # | Question | Why it matters |
|---|---|---|
| G1 | HER2 antigen structure provided or predicted? | If provided, skip antigen modelling. |
| G2 | Exact residue numbering for submission: full-length with signal peptide, mature, or construct-specific? | **Highest-probability catastrophic bug.** A signal-peptide offset scores like noise and looks like a modelling failure. |
| G3 | Fraction of binders carrying competition results? | **Primary go/no-go.** Determines whether Tier 1 exists. |
| G4 | Which competitor antibodies; what does "competition" mean numerically? | Binary, multi-class, or multi-label. |
| G5 | Track A metric: AUC-ROC, AUC-PR, MCC, F1 at threshold? | AUC means rank order only. Threshold-based means calibration is worth days. |
| G6 | Are the 7 blind VHHs guaranteed binders? | If not, a binder head matters at inference. |
| G7 | Paratope scored too, or epitope only? | Doubles the output head. |
| G8 | Single final submission or leaderboard with attempts? | Governs reserved calibration data. |
| G9 | COGNANO data licensing and redistribution terms. | Determines what can be published. Check week 1. |
| G10 | **Immunisation host species and protocol** (llama, alpaca, dromedary; immunogen construct). | Enables the camelid-divergence prior (Section 3.3). Likely answerable from the AVIDa-hIL6 paper or COGNANO's methods. |

**No modelling code until G2, G3, and G5 are answered.**

---

## 2. Biological grounding

### 2.1 HER2 / ERBB2 extracellular architecture

- **Domain I** (L1): ligand-binding in other ErbB members; HER2 has no known ligand.
- **Domain II** (CR1): contains the **dimerisation arm**, constitutively extended in HER2.
- **Domain III** (L2): second leucine-rich domain.
- **Domain IV** (CR2): juxtamembrane.

### 2.2 Known epitope anchors

| Antibody | Subdomain | Reference |
|---|---|---|
| Trastuzumab | Domain IV, juxtamembrane loop | PDB 1N8Z |
| Pertuzumab | Domain II, dimerisation arm | PDB 1S78 |
| Additional competitors | From challenge docs or literature | Unlocalised bin if no co-structure |

Extract contacts yourself from the PDB files with an explicit criterion (heavy-atom distance <= 4.5 Å plus a FreeSASA burial check). Record the criterion.

### 2.3 VHH structural specifics

- Single domain, ~120 aa. The former VL interface is solvent-exposed, made hydrophilic by **hallmark residues** at Kabat framework-2 positions 37, 44, 45, 47 (F/Y37, E44, R45, G47 versus V37, G44, L45, W47 in conventional VH).
- **CDR3 is long**, often 16 to 24 residues, frequently folding back over framework 2. CDR3 dominates the paratope far more than in conventional antibodies.
- Long CDR3s form convex, protruding paratopes reaching into clefts and cryptic epitopes. **Nanobody epitopes are systematically different from mAb epitopes.** A Fab-derived prior is biased; correcting this is a specific task in Phase 9.
- Some VHHs carry an extra disulfide linking CDR1 or framework 2 to CDR3.

**Implication:** all pooling and feature aggregation is CDR3-weighted. Uniform mean-pooling dilutes signal across ~100 near-invariant framework positions.

### 2.4 Numbering

ANARCI (or `abnumber`) with the **IMGT** scheme for all VHH numbering and CDR extraction. No regex, no length heuristics. Record the scheme. Mixing IMGT and Kabat mid-project is a classic silent failure.

---

## 3. Standing principles

### P1. Compute discipline

- **Cluster before embedding.** MMseqs2 over the full corpus at 90% identity; embed representatives, propagate to members.
- **Cache:** float16, memory-mapped or HDF5, keyed by **sequence hash**, never by row index.
- **Model tiering:** ESM-2 150M for sweeps and ablations, 650M only for final configurations.
- **Provenance per cache entry:** model name, checkpoint hash, pooling scheme, date. An uncatalogued cache is unusable within weeks.

### P2. Prioritised computation (formalised in v3)

Not every sequence deserves equal compute. The selection criterion **differs by purpose**, and using one criterion everywhere would introduce bias.

| Purpose | Selection criterion | Rationale |
|---|---|---|
| Tier 3 MLM adaptation | **Cluster-balanced** sampling, inverse to cluster size | Prevents memorising dominant clone families. Do *not* select only novel sequences; that skews the learned distribution away from the real repertoire. |
| Tier 1 bin classifier training | All competition-labelled clones, no subsampling | Tier 1 is label-starved. Use everything. |
| Embedding cache | Cluster representatives at 90%, plus all Tier 1 clones at full resolution | Tier 1 clones are scarce and valuable; do not compress them. |
| Structural modelling | The 7 targets, plus their nearest neighbours by sequence identity, plus any clone with a known structure | Folding and docking are the most expensive operations. Spend them only where they inform the scored targets or provide validation ground truth. |

Note the distinction from active learning: there is no oracle to query and no new labels to acquire. This is allocation of finite compute over a fixed dataset.

### P3. Frozen splits

`data/processed/splits.parquet` is generated once in Phase 1 and never regenerated. Changing it invalidates every prior result.

### P4. A valid submission always exists

`submissions/latest.csv` is format-valid from week 1 to the deadline. Every improvement replaces it.

### P5. Reproducibility as an exit criterion

Every phase's exit criterion includes: **can a clean clone reproduce this result?** Concretely, each recorded experiment carries:

- Deterministic seed (set for Python, NumPy, PyTorch, and CUDA where applicable; note where full determinism is not achievable, such as some GPU reductions).
- Config snapshot committed alongside the result, not just referenced.
- Data version hash (DVC or content-addressed).
- Model checkpoint hash.
- Environment lock file hash.

An experiment lacking any of these is marked `NON-REPRODUCIBLE` in the registry and cannot be cited in the final report.

### P6. Automated reporting

No number is ever manually copied into a document. `src/report.py` takes an experiment ID and emits a markdown block with metrics tables and figures, generated from the stored result artifacts. Manual transcription is how a research log becomes quietly wrong.

---

## 4. Phase plan

### Phase 0A: Biology grounding (5 days, parallel)

**Reading, in priority order:**
1. **AVIDa-hIL6 paper.** COGNANO's prior public dataset; highest-value single document. Likely shares schema, assay methodology, quirks. **Also the most likely source for gate G10.**
2. Challenge guidelines. Answer G1 to G10 in `docs/gates.md`.
3. HER2 ECD structural biology review.
4. Nanobody structure and function, with attention to epitope bias versus conventional antibodies.
5. Recent CAPRI assessment papers, for how interface prediction is actually scored.

**Structural work:** pull 1N8Z and 1S78, compute trastuzumab and pertuzumab contact sets, write `data/reference/her2_epitope_bins.json`, visualise both footprints in PyMOL.

**Exit:** gates file complete with explicit "unknown, mitigation is X" entries; epitope bins derived from real coordinates.

---

### Phase 0B: Engineering setup (5 days, parallel)

- Python 3.11, uv or conda, fully pinned.
- Install: ANARCI/abnumber, BioPython, Biotite, FreeSASA, MMseqs2, PyTorch + fair-esm, scikit-learn, XGBoost/LightGBM/CatBoost, DockQ.
- Repo scaffold (Section 6), modules stubbed with signatures.
- `src/her2_numbering.py`: single source of truth for HER2 indexing.
- `src/submit.py`: writer plus assertion suite, **before any model exists**.
- `src/report.py`: automated experiment report generator (P6).
- `models/registry.yaml` initialised (Section 7).
- Experiment tracking live and confirmed logging.
- Pre-commit hook running submission assertions.

**Exit:** `python -m src.submit --null` produces a format-valid submission. Nothing about it is correct except the format, which is the point.

---

### Phase 0C: Literature reconnaissance (5 days, hard stop)

Orientation, not reproduction. Reproducing AVIDa, CAPRI, AntiBERTy, NanoBodyBuilder2, and co-folding benchmarks before the data arrives would consume months and is the failure mode this plan exists to avoid.

**Do:**
- `docs/literature.md`: for AVIDa-hIL6, recent CAPRI antibody rounds, HER2 epitope mapping, AntiBERTy/AbLang, NanoBodyBuilder2/IgFold, and current co-folding models: what was done, what metric, what failed, what it implies here.
- **Reproduce exactly one thing:** the evaluation harness. A known VHH-antigen complex from the PDB through NanoBodyBuilder2, docking or co-folding, contact extraction, DockQ and residue-level AUC. This validates the toolchain against ground truth and is the only reproduction with direct payoff.
- Record where the literature has gaps. Those are the contribution opportunities.

**Do not:** retrain or benchmark published models from scratch.

**Exit:** notes written; harness produces a sane DockQ on a known complex. **Hard stop day 5 regardless of completeness.**

---

### Phase 1: EDA and validation design (weeks 2 to 3)

**EDA:**
- Corpus composition: how much of 1.84M is labelled, and whether the labelled subset is a biased sample of the bulk. If only high-affinity clones were assayed, that biases everything downstream and must be documented now.
- Class balance; sequence and CDR length distributions post-ANARCI.
- Amino acid composition, overall and per-CDR.
- Hallmark residue conformity: contamination check.
- Cluster structure at 90/70/50% identity: counts, size distribution, label purity.
- IE score distribution and relation to the binder call.
- Missing data map, especially competition coverage (G3).
- Near-duplicate detection across any provided train/test boundary.

**Validation design.** Random k-fold produces a beautiful meaningless number here; VHH libraries contain vast near-identical families.

**Cluster-aware grouped CV:**
1. MMseqs2 at 90%, 70%, 50% identity.
2. `GroupKFold` on cluster ID, 5 folds, each threshold.
3. Report all metrics at all three. **The 90-to-50 gap is the leakage diagnostic**; the 50% number is the honest estimate for novel VHHs, which is what the 7 blind targets are.

Plus **leave-one-bin-out**: hold out an entire epitope bin. Collapse indicates the model learned bin frequency, not sequence-to-epitope mapping.

**Exit:** splits frozen and committed (P3).

---

### Phase 2: Competition-assay label construction (week 4)

1. Parse competition columns. Establish what "competes" means. If continuous, threshold from distribution modality, not from a default 0.5.
2. Define label space: `TRAS` (domain IV), `PERT` (domain II), `BOTH` (spanning or allosteric, likely the II/III junction), `NEITHER` (domain I, III, or cryptic). **Multi-label** if competition is independent across antibodies.
3. Count per bin.
4. Biological sanity check: does bin membership correlate with CDR3 length and composition defensibly? Long-CDR3 clones should enrich in cryptic and `NEITHER` bins. If bins correlate with nothing biological, suspect assay artefact.
5. Test whether competition-assayed clones are a representative sample of binders.

**Go / no-go (G3):**

| Usable Tier 1 clones | Decision |
|---|---|
| > 5,000, balanced | Full three-tier pipeline as planned. |
| 1,000 to 5,000 | Simplified Tier 1: binary trastuzumab head only, heavy regularisation, lean harder on Tiers 2 and 3. Drop deep sequence models. |
| < 1,000 | **Tier 1 fails. Pivot immediately.** Structure-first: model all 7 targets, dock unrestrained against HER2, use confidence-weighted ensemble contact frequency as the prediction. Tier 2 becomes a docking rescoring signal. Tier 3 still supports representation learning and the adaptation study. The composite prior (Phase 3) carries proportionally more weight. **This remains a viable and publishable project.** |

**Deliverable:** `data/processed/bin_labels.parquet` plus a written decision citing the counts.

---

### Phase 3: Composite HER2 residue prior (weeks 4 to 5, parallel with Phase 2)

Deterministic, independent of the G3 gate, so run concurrently. Expanded in v3 from SASA-only to a composite.

**Component terms, each computed per HER2 residue:**

1. **Solvent accessibility** (FreeSASA). Buried residues cannot be epitope. Hard mask; free accuracy.
2. **Structural flexibility.** Crystallographic B-factors normalised per structure, plus predicted flexibility. Epitopes are enriched in flexible, protruding regions.
3. **Protrusion / convexity.** Distance from the protein's centre of mass along the surface normal, or a standard protrusion index. Nanobody paratopes are convex and favour concave or protruding partner surfaces.
4. **Known interface density.** Frequency across all HER2 co-structures obtainable from the PDB. Encodes empirical immunodominance.
5. **Camelid divergence (new in v3, contingent on G10).** If these VHHs were raised by immunising camelids with human HER2, then HER2 regions identical to camelid ERBB2 are seen as self and are immunologically silent, while divergent regions are immunodominant. Align human HER2 ECD against llama/alpaca/dromedary ERBB2, map per-residue divergence onto the structure, and include it as a term.

   This is a **hypothesis, not an assumption.** Test it directly: do the trastuzumab and pertuzumab footprints, and the observed Tier 1 bin distribution, sit preferentially in divergent regions? If yes, this is a strong prior almost no competing team will compute. If no, drop the term and record the negative result. Cost to test: low. Potential value: high.

   Caveat: if the immunogen was a HER2 domain construct rather than the full ECD, immunodominance is dominated by which domains were present, which is an even stronger and simpler signal. Establish the construct from G10.

6. **Sequence conservation across ErbB paralogs.** Weak and ambiguous for antibody epitopes; include for completeness but expect low weight. Do not over-interpret.

**Combination:** weighted sum with an exposure mask, weights set by fitting against known HER2 co-structure interfaces (many more of these exist than nanobody complexes, so fitting here is better-powered than the Phase 9 fusion).

**Output:** `data/reference/her2_residue_prior.parquet`, one row per residue with every component term plus the composite.

**Exit (week-5 milestone):** a complete submission from the composite prior alone, no machine learning. Floor, integration test, insurance policy.

---

### Phase 4: Classical ML baseline (weeks 6 to 8)

**Features:** CDR1/2/3 lengths; per-CDR amino acid composition and physicochemical aggregates (net charge at pH 7.4, GRAVY, aromaticity, fraction aromatic, fraction charged); whole-sequence molecular weight, pI, instability index, hydrophobic moment; hallmark residues at IMGT-mapped 37/44/45/47; extra-disulfide presence; **CDR3-restricted** 3-mers (framework k-mers are near-constant and would swamp the matrix); cluster size as an artefact-detection covariate.

**Models:** logistic regression (L1/L2), Random Forest, XGBoost, LightGBM, CatBoost. One-vs-rest for multi-label.

**Protocol:** grouped CV on frozen splits at all three thresholds. AUC-ROC, AUC-PR, MCC per bin. SHAP on the best tree model.

**Diagnostic:** CDR3 features must dominate SHAP attribution. Framework or cluster-size dominance means leakage or batch structure, not biology. Stop and fix.

**Exit:** beats the bin-frequency prior at 50% clustering, with defensible attributions.

---

### Phase 5: Domain-adaptive pretraining (weeks 8 to 11)

**Hypothesis:** ESM-2 was trained on UniRef, where VHHs are a minority and long-CDR3 nanobodies are underrepresented. Continued MLM pretraining on the SEPIQ corpus should yield representations better matched to VHH statistics, improving downstream bin prediction.

**Protocol (details matter; naive fine-tuning fails):**

1. **Deduplicate first.** Train on cluster representatives with cluster-size-inverse sampling (principle P2). MLM on a thousand-fold-redundant corpus memorises dominant families.
2. **Cluster-drawn held-out perplexity split**, so perplexity measures generalisation rather than memorisation.
3. **Low learning rate** (~1e-5 to 5e-5) with warmup. Catastrophic forgetting is the main risk.
4. **Three adaptation strategies compared:** full fine-tune, LoRA/adapters, frozen control.
5. **Masking ablation:** uniform 15% versus CDR-biased masking. CDR-biased masking forces prediction of variable regions from framework context, closer to the downstream task. Genuinely open question.
6. **Two evaluation axes:** held-out MLM perplexity, and downstream bin AUC-PR. **Perplexity improvement without downstream improvement is a negative result and must be reported as such.** Common and instructive.

**Compute:** 150M scale on deduplicated representatives is tractable on one GPU over days. Do not full-fine-tune 650M on the full corpus.

**Deliverable:** `reports/adaptation_study.md`. Publishable-quality content independent of leaderboard outcome.

---

### Phase 6: Embedding comparison and sequence models (weeks 10 to 13)

**Caveat:** AntiBERTy and AbLang were trained predominantly on conventional paired VH/VL repertoires. VHH framework 2 differs systematically and VHH CDR3 length sits outside the conventional distribution. Test transfer; do not assume it.

| Model | Role |
|---|---|
| ESM-2 650M frozen | General baseline |
| ESM-2 domain-adapted | The hypothesis under test |
| ProtT5-XL | Different inductive bias, ensemble diversity |
| AbLang2 / AntiBERTy | Test and report honestly; a negative result here is information the field lacks |
| Nanobody-specific LM if one exists | Search at project start; if validated, likely strongest |

**Pooling:** CDR3 mean-pool concatenated with whole-sequence mean-pool; optionally learned attention pooling. Never uniform alone.

**Multi-task head (Tier 2):** auxiliary binder/non-binder head alongside the bin head. Orders of magnitude more labels, regularises the shared representation. Ablate the loss weight; drop if it does not help and record that.

**Deep sequence models** only after classical and embedding comparisons settle. With Tier 1 counts likely in the thousands, deep models risk overfitting and may lose to gradient boosting on embeddings. A legitimate finding.

**Exit:** head-to-head table across encoders on identical folds, committed. If Phase 4 hand features win, keep them and say so.

---

### Phase 7: External validation (weeks 12 to 14, new in v3)

The strongest available scientific evidence. **Each dataset validates a different claim, and conflating them would produce a false result.**

| Dataset | What it validates | What it does NOT validate |
|---|---|---|
| **AVIDa-hIL6** | Whether domain-adapted VHH representations transfer to binding prediction on a **different antigen** (IL-6). Tests representation generality. | Nothing about HER2 epitope location. Different antigen entirely. |
| **SAbDab / SAbDab-nano** | **The actual scored task.** Real nanobody-antigen complexes with solved structures. The only external test of epitope prediction as such. | HER2-specific tuning; these are diverse antigens. |
| **Held-out HER2 nanobody structures (PDB)** | Most direct validation: right task, right antigen. | Sample size will be very small. Report n explicitly and do not over-interpret. |

**Leakage trap.** SAbDab structures may appear in the training data of ESM-2, AlphaFold-Multimer, or any co-folding model used. **Check deposition dates against every model's training cutoff and report a date-filtered subset separately.** Validating on structures a model memorised is worse than not validating, because it produces a confident wrong conclusion. This check is mandatory, not optional.

**Deliverable:** `reports/external_validation.md`, with per-dataset claims stated separately and the date-filtered SAbDab result reported as the headline number.

---

### Phase 8A: Structural modelling

**Infrastructure (from week 5, background):** NanoBodyBuilder2 primary (nanobody-specific, fast), IgFold cross-check, ESMFold third opinion. **Ensembles, not single structures**: CDR3 conformational uncertainty is the dominant error source. Contact extraction at 4.5 Å. DockQ harness validated in Phase 0C.

**Runs (from week 12, post-gate):**

*Route A: co-folding.* AlphaFold-Multimer or a current co-folding model (Boltz-2, Chai-1, OpenFold3; the challenge is co-organised by OpenFold, so track releases). Confidence from ipTM and PAE. Co-folding models are known to be weak on antibody-antigen complexes, so low confidence is informative rather than a failure.

*Route B: restraint-guided docking.* HADDOCK or ClusPro with the Phase 2 bin as an **ambiguous interaction restraint**. This is the payoff of the whole thesis: it converts global docking into local docking. Predicted CDR3 residues active on the VHH side, bin footprint active on HER2.

**Output:** confidence-weighted per-residue contact frequency (Track A) and ranked complexes (Track B).

---

### Phase 8B: Uncertainty estimation (weeks 14 to 16, new in v3)

With 7 scored targets, knowing *when* the pipeline is wrong is nearly as valuable as being right, because it determines which of two disagreeing routes to trust per target.

**Methods, scoped to what actually works at this sample size:**

| Method | Scope | Use |
|---|---|---|
| **Deep ensembles** | Bin classifier | Train N models across seeds and folds; predictive variance over bin probabilities. Most reliable option here. |
| **Structural ensemble spread** | Docking / co-folding | Variance in contact frequency across ensemble members. Already produced by Phase 8A at no extra cost. |
| **Route disagreement** | Cross-pipeline | **The most actionable signal.** Where the bin-prior route and the docking route agree, confidence is high. Where they diverge, flag the target and hedge the distribution. |
| **MC dropout** | Neural heads | Cheap, but typically underestimates uncertainty. Use as a secondary check, not a primary. |
| **Temperature scaling** | Final output | Only if the metric is threshold-based (G5). |
| **Conformal prediction** | **Residue-level only** | Each target has hundreds of residues, so residue-level conformal sets are feasible on held-out complexes. **Do not attempt conformal over targets**: 7 calibration points yields intervals so wide they are vacuous. |

**How uncertainty changes the submission:**

1. **Per-target route selection.** High bin-classifier confidence plus high docking confidence: trust the fused sharp prediction. Bin confident but docking scattered: fall back toward the bin footprint prior. Both uncertain: fall back to the composite prior from Phase 3, which is the safest floor.
2. **Spread control.** Uncertain targets get flatter distributions. If the metric is AUC this affects nothing, so it is only worth implementing under a threshold-based metric (G5).
3. **Reporting.** Per-target confidence is stated in the technical report regardless. Being right about which of your 7 predictions to distrust is itself a result.

**Deliverable:** `reports/uncertainty.md`, with per-target confidence estimates and the route-selection decision for each of the 7.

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

Fit `w1, w2, w3` and temperature by logistic regression on held-out VHHs with known structures **only if you have roughly 15 or more such targets** (Phase 7 should supply them from SAbDab-nano). Below that, set weights by reasoning, document the choice, and move on. Fitting three parameters on four points is not modelling.

**Nanobody offset correction.** Footprints are Fab-derived. Nanobody paratopes are smaller and more protruding; their footprints are more compact and can occupy clefts a Fab cannot. Sharpen around the footprint centroid rather than using the full dilated Fab set. Validate against SAbDab-nano complexes.

**Spread discipline.** With 7 targets, overconfident and wrong is punished far harder than hedged. Clip to roughly [0.01, 0.95] unless the metric rewards extremes.

**Exit:** leave-one-bin-out shows the fused model beats both the pure structural pipeline and the composite prior.

---

### Phase 10: Submission and packaging (weeks 17 to 20)

1. Re-validate the submission writer against the final spec.
2. Assert on every write: indices in range, complete coverage, probabilities in [0,1], all 7 VHHs, no NaNs.
3. Track A probabilities; Track B ranked complexes.
4. Freeze environment; confirm clean-clone execution.
5. Technical report.

**Limitations section, non-negotiable.** State plainly: the competition bridge assumes competition implies spatial overlap rather than allosteric or long-range steric interference; the prior is partly Fab-derived and therefore nanobody-biased; n=7 makes the score high-variance; the competition-assayed subset may not represent binders generally; the camelid-divergence term (if used) assumes a specific immunisation protocol. You made this call correctly on the TCGA-versus-GTEx confound. Same instinct.

---

## 5. Ablation ladder

Run at end of Phase 9 on identical frozen folds.

| # | Configuration | Question |
|---|---|---|
| A0 | Uniform over exposed residues | Absolute floor, format sanity |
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

Three rows carry the scientific content. **A6 vs A5**: does domain adaptation on 1.84M VHH sequences help? Nobody has cleanly published this for nanobodies. **A9 vs A8**: do competition assays carry usable epitope information? The thesis everything rests on. **A2b vs A2**: does camelid immunogenicity predict epitope location? Novel, cheap, and untested.

If A9 does not beat A8, the thesis is wrong. Report it. That is a real finding and more interesting than a mid-table placement.

---

## 6. Repository structure

```
SEPIQ2026/
├── README.md
├── requirements.txt              # pinned
├── Dockerfile
├── dvc.yaml
├── docs/
│   ├── gates.md                  # G1-G10
│   ├── biology_notes.md
│   ├── literature.md
│   └── research_log.md
├── configs/                      # snapshotted per experiment (P5)
├── data/
│   ├── raw/                      # immutable, gitignored
│   ├── reference/
│   │   ├── her2_epitope_bins.json
│   │   ├── her2_residue_prior.parquet   # composite, all terms
│   │   └── pdb/
│   ├── external/                 # AVIDa, SAbDab (Phase 7)
│   ├── interim/
│   └── processed/
│       ├── splits.parquet        # FROZEN (P3)
│       ├── bin_labels.parquet
│       ├── clusters/
│       └── embeddings/           # hash-keyed + manifest
├── notebooks/
├── src/
│   ├── her2_numbering.py         # single source of truth
│   ├── numbering.py              # ANARCI/IMGT
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── priors.py                 # composite prior terms
│   ├── features.py
│   ├── embeddings.py             # cache + provenance
│   ├── adaptation.py             # MLM
│   ├── bin_classifier.py
│   ├── structure/
│   │   ├── fold.py
│   │   ├── dock.py
│   │   └── contacts.py
│   ├── uncertainty.py            # Phase 8B
│   ├── fusion.py
│   ├── calibrate.py
│   ├── external_validation.py    # Phase 7
│   ├── ablation.py
│   ├── evaluate.py
│   ├── report.py                 # automated reporting (P6)
│   └── submit.py                 # + assertions
├── models/
│   ├── registry.yaml             # Section 7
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
    └── latest.csv                # always valid (P4)
```

---

## 7. Model registry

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

Anything not in the registry cannot appear in the final report.

---

## 8. Research log

`reports/experiments.csv`, one row per experiment; `docs/research_log.md`, one narrative entry per week.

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

Negative results logged with identical discipline.

---

## 9. Timeline: two tracks

Separating these prevents an engineering delay from blocking scientific progress and vice versa.

| Week | Engineering track | Science track |
|---|---|---|
| 1 | 0B: scaffold, submit.py, registry, **null submission** | 0A: biology; 0C: literature |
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

**Two non-negotiable dates:** week-1 format-valid null submission, week-5 prior-only submission. After week 5, every week is improvement on a working system.

---

## 10. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Residue numbering mismatch | Medium | Fatal | Single numbering module; format-valid submission week 1 |
| Competition data too sparse (G3) | Medium | Severe | Documented structure-first pivot; Tiers 2 and 3 survive |
| Random-split leakage | High if unaddressed | Severe | Cluster-aware CV from Phase 1, three thresholds |
| **SAbDab structures in model training data** | **High** | **Severe** | **Mandatory deposition-date filtering in Phase 7** |
| Competition-assayed clones a biased subset | Medium | Moderate | Test in Phase 2; document in limitations |
| Catastrophic forgetting in adaptation | Medium | Moderate | LoRA path, low LR, frozen control in every comparison |
| Perplexity improves, downstream does not | High | Low | Expected; report as negative result |
| Co-folding fails on antibody-antigen | High | Moderate | Restraint-guided docking as parallel route |
| Compute overrun at 1.84M | Medium | Severe | P1 and P2: clustered embedding, 150M sweeps, hash cache |
| Camelid-divergence hypothesis wrong | Medium | Low | Cheap to test, ablated as A2b, dropped if negative |
| Bins heavily imbalanced | Medium | Moderate | Leave-one-bin-out exposes it |
| Stalling in Phase 0 | Medium | High | Hard 5-day stops with written exits |
| Overfitting to 7-target evaluation | High | Moderate | Flooring, hedged spread, uncertainty routing |
| Licensing blocks release (G9) | Low | Moderate | Check week 1; separate code from data in repo |
| **Plan too large to execute solo alongside coursework** | **High** | **Severe** | **Section 12 triage path** |

---

## 11. Publication realism

The critique correctly notes this could become a paper. Calibrate expectations:

**Realistic outcomes, in order of likelihood:**
1. **A GitHub repository plus a technical report.** Certain, if the plan is followed. Portfolio value is high and immediate.
2. **A preprint on bioRxiv.** Very achievable. The adaptation study (A6 vs A5) and the competition-assay result (A9 vs A8) are each preprint-worthy on their own, positive or negative.
3. **NeurIPS competition track proceedings.** Contingent on placement and on the competition having an associated proceedings, which is announced separately. Not something to plan around.
4. **A standalone workshop paper** (an ML-for-structural-biology or computational-immunology workshop). Plausible if the adaptation study is clean, especially with the external validation from Phase 7, which is what elevates it from a competition writeup to a result.
5. **A full venue paper.** Would require substantially more than the competition provides: multiple antigens, more external validation, and probably a collaborator with wet-lab confirmation. Not a goal for this timeline.

Aim at outcome 2 and treat 4 as upside. Do not compromise the competition work to chase 5.

**Practical consequence:** write the report incrementally, not at the end. `reports/adaptation_study.md` and `reports/external_validation.md` should be written when the experiments finish, while the reasoning is fresh, in a form close to final prose.

---

## 12. Minimum viable path (new in v3)

This plan is ten phases over twenty weeks, executed solo, alongside final-year coursework. **The most likely failure is not a wrong hypothesis; it is an over-engineered plan that never ships.** Section 12 exists so that being behind schedule is a triage decision rather than a crisis.

### The irreducible core

Four things. If only these get done, the project succeeded.

1. **Week 1: format-valid null submission.** Non-negotiable.
2. **Week 4: G3 answered**, with a written go/no-go.
3. **Week 5: composite-prior submission.** A real, defensible entry with zero machine learning.
4. **Week 8: classical bin classifier fused with the prior.** A complete, honest pipeline end to end.

Everything from Phase 5 onward is upside.

### Cut order, if behind schedule

Cut from the bottom of this list first:

| Cut | What is lost |
|---|---|
| 1. Deep sequence models (Phase 6, second half) | Little. Likely to lose to gradient boosting anyway. |
| 2. ProtT5 and AbLang comparison arms | One table in the report. Keep the ESM-2 frozen-versus-adapted comparison. |
| 3. Co-folding Route A (Phase 8A) | Some ensemble diversity. Restraint-guided docking is the higher-value route. |
| 4. MC dropout and conformal (Phase 8B) | Little. Keep deep ensembles and route disagreement, which are the useful signals. |
| 5. AVIDa external validation (Phase 7) | Representation-transfer claim. **Keep SAbDab-nano**; it validates the actual task. |
| 6. Camelid divergence term (A2b) | An interesting hypothesis. Cheap enough that it should survive most cuts. |
| 7. Full ablation ladder | **Do not cut entirely.** Reduce to A2, A4, A6, A9. Those four carry the argument. |

### What never gets cut

- Frozen splits and cluster-aware CV. Without them every number is meaningless and the report is unpublishable.
- The submission assertion suite.
- The research log.
- The limitations section.

Cutting scope is a legitimate research decision and should be recorded in the log as one, with the reasoning. Cutting rigour is not, and turns twenty weeks of work into an anecdote.

---

## 13. What "good" looks like

Independent of leaderboard position:

1. A reproducible pipeline from clean clone to valid submission.
2. **Does domain-adaptive pretraining on 1.84M VHH sequences improve epitope prediction?** (A6 vs A5). Not cleanly published for nanobodies.
3. **How much epitope information do competition assays actually carry?** (A9 vs A8). A real finding either way.
4. **Does camelid immunogenicity predict epitope location?** (A2b vs A2). Novel and cheap.
5. External validation on date-filtered SAbDab-nano, which is what separates a competition writeup from a result.
6. An honest PLM comparison on VHH data, negative results included.
7. A research log dense enough to sustain an hour of technical conversation.

The 7-target evaluation makes final rank substantially luck. Items 2 through 7 are not.

---

## Post-Phase-9 Extension: Domain I/III Coverage

**Added 2026-08-17, status: PLAN.** Phase 9 (fusion and calibration) finished and is frozen (`reports/phase9/README.md`, `submissions/latest.csv`). The organizer email that closed gate G2b (official HER2 residue numbering, `docs/gates.md`) also moved the submission deadline out 1-2 months. That gave room for a scoped improvement effort before the official Track A submission format is released, and this section is that plan.

**Numbering collision, handled explicitly.** §4 above already has a "Phase 10 — Submission and packaging." The five phases below are labelled **E10 through E14** (extension phases 1 through 5) specifically to avoid colliding with that number. §4's Phase 10 is not renumbered in place — its content is unchanged — but its execution slot now runs last, after E14, since it is blocked on an external dependency (the submission format) that this extension cannot resolve. Nowhere in this section does "Phase 10" mean §4's phase; every reference here is spelled E10.

### Why the ordering was corrected from the initial draft

An earlier draft of this extension made three mistakes worth naming, because avoiding them is most of the value of writing this section out as a plan rather than jumping straight to code:

1. **It scored improvement work against the 3 real HER2 cases before expanding ground truth.** That is backwards. With n=3, and 2 of those 3 cases already sitting at chance under every current route (Phase 7 external validation, CLAIM B), a change to the prior can look like an improvement purely from sampling noise, in either direction. The correct order is to establish a properly-powered evaluation set first, then measure improvement against it — which is exactly the "validation before improvement" principle this project has already applied once, in Phase 7 external validation, where the n=232 non-HER2 cluster set (CLAIM A) is what actually carries statistical weight, and the n=3 HER2 case study (CLAIM B) is explicitly the qualitative anchor, not the headline number. Applying that same discipline here means external ground-truth expansion has to be E10, not the last step.
2. **The camelid-divergence phase drifted off its own thesis.** The original idea (§4, A2b, §13 item 4) is a specific, testable claim: does human-versus-camelid ERBB2 sequence divergence predict where a camelid-raised nanobody's paratope lands on HER2. That claim is conditional on a fact this project has never confirmed on its own data — the immunogen construct used to raise the VHHs (gate G10, `docs/gates.md`, currently PARTIAL: host species is CLOSED at a single alpaca, "Marin," but the immunogen construct is BLOCKED). A version of this phase that proceeds anyway by substituting generic surface features (protrusion, accessibility) for the divergence signal and still calling the result "camelid-divergence" would misrepresent what was actually tested. The corrected plan makes the phase explicitly conditional on G10 and states the cut condition up front, rather than letting scope quietly drift once the blocker is hit mid-phase.
3. **Two prior-building phases overlapped.** An earlier pass at this plan had a separate "coverage" phase and a separate "enhanced prior" phase, both proposing to add largely the same features (conservation, accessibility, protrusion) to the composite prior for largely the same reason (Domain I/III has zero probability mass right now). Splitting them invited exactly the failure mode this plan's own §12 already warns about — "the most likely failure is not a wrong hypothesis; it is an over-engineered plan that never ships" — by turning one improvement bet into two sequential ones with no clear boundary between them. They are merged into a single phase (E12) here, with the camelid term folded in as one candidate feature among several rather than a phase of its own, so there is exactly one thing being decided: does the improved prior, taken as a whole, put defensible nonzero mass on Domains I/III, and does it help.

### E10 — External HER2 ground-truth expansion

**Goal.** Establish the real *n* every later extension phase is scored against, and answer whether that *n* is large enough to support anything beyond a qualitative check.

**Tasks.**
1. Search RCSB and SAbDab-nano (the working API route recovered during the Phase 7 external-validation audit, `src/external_validation/structures.py`) for HER2/ERBB2-nanobody co-complexes beyond 9MTE/9MTX, any deposition date. Record PDB ID, deposition date, resolution, chain IDs, and CLEAN-vs-MEMORIZED status against this project's existing pre/post-2022 cutoff convention (Phase 7 external validation, `reports/phase7_external/task1_clean_set_count.md`). Lightly scan recent preprints and patents for candidate structures not yet in the PDB; do not chase these hard if they are not readily resolvable.
2. For every real HER2-nanobody complex found (9MTE/9MTX included, for a consistent catalog), compute the true epitope as 4.5 A heavy-atom contacts (`src/priors.py::compute_contact_residues`, the same function used throughout this project) and map it onto a HER2 domain (I/II/III/IV) using the now-official P04626 full-length numbering (`src/her2_numbering.py`, G2b). Build a catalog of every known real HER2-nanobody epitope this project has access to.
3. Quantify domain coverage: how much of each HER2 domain do the current structural priors (trastuzumab/pertuzumab footprints, Domain IV and Domain II respectively) actually cover, against how much of the real epitope catalog's mass falls in Domains I and III, which the current prior does not touch at all.
4. Resolve gate G10 as far as the literature allows: the AVIDa-hIL6 paper (the dataset's own stated methodology source, `data/raw/README.md` reference [1]) and any COGNANO-published methods or dataset-card material, for the immunization host species (already CLOSED: single alpaca "Marin") and the immunogen construct (still BLOCKED as of this plan). Record the result in `docs/gates.md` as CLOSED, PARTIAL, or BLOCKED, since this is the direct go/no-go gate for E11.

**Success criteria.** A written catalog of every real HER2-nanobody co-structure available, with domain-mapped epitopes, committed to `reports/phase10_domain_coverage/`. A quantified Domain I/III coverage gap (not just an assertion that one exists). An explicit G10 verdict that E11 can be scoped against. If no new structures are found beyond 9MTE/9MTX, this phase says so plainly and states that E11-E13 remain n=3-qualitative rather than statistically powered — a scope limitation stated up front, not discovered midway through E12 or E13.

**Gate.** None upstream; this phase is read-only with respect to every frozen artifact (splits, labels, the Phase 9 prior and submission) and can run at any time.

### E11 — Camelid-divergence prior (A2b), CONDITIONAL on G10

**Goal.** Test whether human-versus-camelid ERBB2 sequence divergence predicts nanobody epitope location on HER2 — the original §4/A2b thesis, tested properly rather than assumed.

**Tasks.** Map human P04626 against the camelid (alpaca, *Vicugna pacos* or nearest available camelid ERBB2 ortholog) sequence; identify divergent surface positions. Test two things against the E10 catalog: do the known trastuzumab/pertuzumab footprints preferentially sit in divergent regions, and do the real Domain I/III epitopes from E10 also concentrate there. Score primarily against the Phase 7 n=232 external cluster set (general nanobody-epitope-vs-divergence relationship, not HER2-specific, so it can use the larger n), with the 3 real HER2 cases layered on top as a qualitative sanity check only, exactly as Phase 7 external validation already separates CLAIM A (n=232, statistical) from CLAIM B (n=3, qualitative).

**Success criteria.** A real correlation (or lack of one) between camelid-divergence and epitope location on the n=232 set, reported honestly either way. If run, the feature is precise about what it represents (camelid-versus-human divergence at a specific, cited immunogen construct) rather than a generic surface-property proxy relabelled.

**Gate — the cut condition, stated plainly.** This phase runs only if E10's G10 resolution reaches at least PARTIAL confirmation of the immunogen construct (full ECD versus a specific domain construct), because the divergence calculation needs to know what surface was actually presented to the alpaca's immune system. If G10 stays BLOCKED after E10, this phase is cut cleanly and its budget folds into E12 instead. Building a generic surface-property term and calling it "camelid-divergence" without a confirmed immunogen is exactly the failure mode named in the ordering-correction note above, and this plan explicitly forbids it.

### E12 — Improved whole-surface prior for Domain I/III coverage

**Goal.** The one primary improvement bet this extension makes (see SCOPE LIMIT below): give the composite HER2 prior principled, nonzero probability mass on Domains I and III, where it currently has none, without abandoning the Domain II/IV signal that is already working.

**Tasks.** Extend `src/priors.py`'s composite prior with additional whole-surface features beyond the existing trastuzumab/pertuzumab footprints and SASA exposure mask: sequence conservation (ERBB2 orthologs), surface protrusion (a known correlate of nanobody, as opposed to Fab, epitopes per this plan's own §2.3 biological grounding), general accessibility, aggregate nanobody-epitope statistics from the E10 catalog and the broader Phase 7 n=232 set, and the camelid-divergence term from E11 if it was built and cleared its own gate. Each term is added and ablated individually against the n=232 set — the same ablation-ladder discipline §5 already applies to the fusion weights — so the final report can state which terms actually moved the needle and which did not, rather than shipping a bundle and hoping.

**Success criteria.** Domains I and III carry defensible nonzero prior mass, justified by which ablated term(s) produced it, not by construction. Per-term ablation results on the n=232 set, reported even where a term does not help.

**Gate.** Depends on E10's catalog and coverage-gap quantification as its evaluation target. Independent of E11's outcome (runs either way; E11's term is simply included or omitted).

### E13 — Re-run full evaluation on the improved prior

**Goal.** Confirm whether Composite Prior v2 (from E12) actually beats the deployed Phase 9 configuration, on the same terms Phase 9 itself used to reach its verdict.

**Tasks.** Regenerate the Phase 9 fusion ablation ladder (`reports/phase9/README.md`'s A0-A10 ladder) with Composite Prior v2 substituted for the original. Re-run both the E10 catalog and the Phase 7 n=232 external set as evaluation targets. Re-check whether Phase 9's headline finding — the plain prior alone beats bin-to-footprint and both docking arms on every real HER2 case — still holds, changes, or reverses under the new prior.

**Success criteria, per the DO-NO-HARM rule below.** Composite Prior v2 replaces the deployed `submissions/latest.csv` only if it beats the current frozen submission on the n=232 set. A result that only improves the 3 HER2 cases, or improves neither, is reported honestly as a negative or null result, exactly as Phase 6 (embedding comparison) and Phase 7 (A8-vs-A9 docking thesis) both already did in this project when the evidence did not support the hoped-for improvement.

**Gate.** Depends on E12's output prior.

### E14 — Final submission package (was §4 Phase 10)

Unchanged from §4's "Phase 10 — Submission and packaging" above: re-validate the submission writer against the final spec, assert on every write, freeze the environment, confirm clean-clone execution, write the technical report and its non-negotiable limitations section. Runs last because it is blocked on the official Track A submission format, which is not yet released as of this writing — the E10-E13 phases above are scoped to fill that waiting time with evaluated, DO-NO-HARM-gated improvement work rather than idling.

### Two standing rules for this extension

1. **DO-NO-HARM.** The current frozen, validated submission (`submissions/latest.csv`, produced by Phase 9) is the fallback at every step of E10-E13. No improvement candidate replaces it unless it beats it on the Phase 7 n=232 external cluster set — the only evaluation target in this whole extension with real statistical power. Beating it only on the 3 real HER2 cases is not sufficient grounds for replacement, per the ordering-correction reasoning above.
2. **SCOPE LIMIT.** Exactly one primary improvement bet (E12). E11 is conditional on G10 and is cut cleanly, not quietly descoped, if that gate cannot be confirmed. E10 and E13 are bounded evaluation bookends — they measure, they do not build competing improvement ideas of their own. This project's own risk register (§10) already names an over-engineered plan that never ships as a top risk; running every improvement idea in parallel here would be exactly that mistake, applied to this extension instead of the original ten-phase plan.

**Success criteria across the whole extension.** The PRIMARY bar is the Phase 7 n=232 external cluster set, because it is the only piece of this evaluation with real statistical power. The 3 real HER2 cases (9MTE/9MTX) are a qualitative check, never the bar for a go/no-go call — 2 of the 3 sit in Domain I/III where every current route is already at chance, so almost any change "beats" them trivially, which would make them a meaningless threshold if used as one.
