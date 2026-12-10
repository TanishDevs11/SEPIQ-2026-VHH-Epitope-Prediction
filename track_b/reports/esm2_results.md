# Frozen, mean-pooled `esm2_t12_35M_UR50D` embeddings on the leak-free split: results

Finished 2026-12-10T16:45:07+00:00 from `hf` (**REAL**), seed 20261129, in 3 invocation(s) of the script (a run stopped by its time or memory budget resumes from a checkpoint; every resume re-checks the baseline bit-for-bit).

Protocol, variants and decision rule were fixed in advance in [`esm2_preregistration.md`](esm2_preregistration.md), committed before any model ran. All four pre-registered variants are reported below, including the ones that lose.

## What this page is, and is not, evidence about

**Tested:** *frozen, mean-pooled* embeddings from `facebook/esm2_t12_35M_UR50D` -- the **smallest** ESM-2 checkpoint (480 dims) -- at a pinned revision, used as features for the four pre-registered variants below, against the handcrafted LightGBM baseline on one split. No weights were updated: every variant is a head fitted on fixed vectors.

**Not tested, and therefore not claimed either way:**

- larger ESM-2 checkpoints (150M, 650M) or other protein language models (ProtT5, AbLang, AntiBERTy);
- **fine-tuning** or any form of domain adaptation of the encoder;
- **per-residue** features, or pooling restricted to the CDRs, rather than one mean over the whole sequence;
- attention- or contact-map-derived features;
- any pooling of an intermediate layer (only the last layer was used).

So the finding below is about **this representation**, not about ESM-2 as a model, and not about protein language models in general.

## What was held fixed

- 19,367 labelled rows, 7,316 positive; 15,490 scored out-of-fold rows
- linkage grouping, 8,438 groups, 5 folds, hold-out fold 0 excluded
- baseline reproduced bit-for-bit: 0.7999751389 vs registered 0.7999751389 -> **identical**

## The embedding

| | |
|---|---|
| checkpoint | `facebook/esm2_t12_35M_UR50D` |
| revision | `6fbf070e65b0b7291e7bbcd451118c216cff79d8` |
| pooling | residues, last_hidden_state, float32 |
| shape | 19,367 x 480 |
| device | NVIDIA GeForce RTX 4060 Laptop GPU |
| wall time | 97.92 s |
| peak GPU memory | 332.6 MB |
| peak process RSS | 2788.8 MB |
| cache | hit: the rows above describe the run that computed it |
| torch / transformers | 2.11.0+cu128 / 5.15.0 |
| SHA-256 | `94ae38682c3843a3aade69575d07ea9b...` |

Cached under `track_b/cache/plm/` (gitignored) with that digest beside it, so the run is reproducible without the embeddings entering git.

## Results

Pooled out-of-fold, same rows for every row of the table. Cluster-bootstrap CIs, B = 1,000, resampling linkage groups.

| Variant | Features | AUPRC | 95% CI | AUROC | MCC | bal. acc. | fold mean ± sd |
|---|---|---|---|---|---|---|---|
| **baseline** | handcrafted (8,651) | **0.8000** | [0.7183, 0.8661] | 0.8330 | 0.4800 | 0.7472 | 0.8001 ± 0.0330 |
| E1 | ESM-2 mean (480) | **0.6574** | [0.5671, 0.7372] | 0.7594 | 0.3765 | 0.6941 | 0.6570 ± 0.0392 |
| E2 | ESM-2 mean (480) | **0.6939** | [0.5992, 0.7807] | 0.7568 | 0.3173 | 0.6574 | 0.6918 ± 0.0550 |
| E3 | handcrafted + ESM-2 | **0.7973** | [0.7112, 0.8662] | 0.8283 | 0.4585 | 0.7353 | 0.7973 ± 0.0302 |
| E4 | baseline + E1 scores | **0.7866** | [0.7008, 0.8524] | 0.8331 | 0.4802 | 0.7462 | 0.7856 ± 0.0328 |
| _prevalence floor_ | _all-positive_ | _0.3777_ | _-_ | _0.5000_ | _0.0000_ | _0.5000_ | _-_ |
| _1-NN lookup_ | _no fitting_ | _0.5107_ | _-_ | _-_ | _-_ | _-_ | _-_ |

The baseline's CI is recomputed here with the same procedure and seed; it is the same model on the same rows as `cv_metrics.md`.

## Against the baseline, paired

Δ = variant − baseline AUPRC, with both models scored on each resampled set of linkage groups. Paired, because the two share rows and therefore share noise; comparing two separate intervals for overlap would be far too conservative. The level is 98.75%: 95% Bonferroni-adjusted for the 4 pre-registered variants.

| Variant | Δ AUPRC | adjusted CI | folds improved | Δ per fold | control AUROC | verdict |
|---|---|---|---|---|---|---|
| E1 | -0.1425 | [-0.2070, -0.0827] | 0/4 | -0.161, -0.142, -0.127, -0.143 | 0.5004 OK | worse than the baseline |
| E2 | -0.1061 | [-0.1702, -0.0569] | 0/4 | -0.093, -0.053, -0.136, -0.152 | 0.4995 OK | worse than the baseline |
| E3 | -0.0026 | [-0.0306, +0.0226] | 1/4 | -0.005, -0.008, +0.025, -0.023 | 0.5005 OK | indistinguishable from the baseline |
| E4 | -0.0133 | [-0.0537, +0.0236] | 0/4 | -0.017, -0.016, -0.008, -0.017 | 0.4981 OK | indistinguishable from the baseline |

## Was the pre-registered criterion met?

**No.** No variant satisfies the four criteria fixed in advance (Δ ≥ 0.033, adjusted paired CI excluding zero, improvement in every fold, clean control).

The handcrafted LightGBM baseline stays the headline result, and `features.plm.enabled` stays `false`. **This is the finding, not a failed run:** a negative result on a pre-registered comparison is evidence.

Stated at the width it was measured: **frozen, mean-pooled `esm2_t12_35M_UR50D` embeddings do not improve this classifier on this split.** Not "ESM-2 does not help", and not "protein language models do not help" -- neither was tested.

It points the same way as Track A's Phase 6, without being a replication of it: Phase 6 used the larger **150M** checkpoint with **CDR3 mean-pool concatenated with whole-sequence mean-pool** (1,280 dims) on these same 19,367 labelled rows, but under Track A's per-competitor framing and its own split, and found no consistent win either (3/9 comparisons, sign test p = 0.51; `../../reports/phase6/encoder_comparison.md`). Two different representations, two different task framings, same direction.

- **E1** (ESM-2 mean (480)): Δ -0.1425, worse than the baseline.
- **E2** (ESM-2 mean (480)): Δ -0.1061, worse than the baseline.
- **E3** (handcrafted + ESM-2): Δ -0.0026, indistinguishable from the baseline.
- **E4** (baseline + E1 scores): Δ -0.0133, indistinguishable from the baseline.

### Why mean-pooling is a poor fit here (hypothesis, NOT measured)

**This subsection is an untested explanation, not a finding.** Nothing in this experiment tested it, and no number above depends on it. It is recorded because it is the obvious next thing to check, and because it predicts which follow-up would be worth running.

A VHH is mostly framework. The framework regions take up most of the sequence length and are near-constant across clones in a single-library panning corpus like this one, while the CDRs carry the variation that decides whether a clone binds. One mean over all residue tokens therefore averages the few informative positions into a much larger, nearly identical background -- diluting precisely the signal the task needs, and leaving rows that differ mainly in their CDRs mapped to nearby vectors.

Two things on this page are consistent with that reading, which is weaker than evidence for it:

- the handcrafted features win while containing explicit CDR extraction and 8,192 hashed 3-mers, neither of which is averaged across the whole sequence the way a single mean-pool is;
- E1 and E2 land at 0.66-0.69 AUPRC, well above the 0.5107 1-NN lookup and the 0.3777 prevalence floor, so the embeddings clearly carry real signal -- it is the *form* this pooling leaves it in that the heads cannot exploit, not an absence of signal.

**The framework-to-CDR length ratio was not measured.** It would need a pass over the sequences that no committed report provides, and this pass re-ran nothing, so no figure for it is quoted here. The closest committed observation is G3's: across 2,000 sampled validation sequences the median MinHash(5-mer) Jaccard against the training fold is 0.492 while the exact >=93%-identity near-duplicate rate is 0.0%, and `reports/gates.md` attributes that floor to "the shared VHH framework every clone has in common regardless of relatedness" -- i.e. unrelated clones already share about half their 5-mers. That is about the framework being large and shared; it does not establish the pooling mechanism above.

### What would be a different experiment, not a retry

Per-residue features, pooling restricted to CDR3, or a fine-tuned head would each change the representation under test, so none is a re-run of this comparison and none could be reported against this page's decision rule; each needs its own pre-registration. Note that CDR3-restricted pooling is not untouched territory: Phase 6 tried CDR3 ⊕ whole-sequence pooling at 150M on these same rows under a different framing and found no consistent win, which is a reason to expect modest returns rather than a reason to skip it. **Nothing here is planned, scheduled or promised** -- this paragraph exists so that a future session knows what was and was not ruled out.

## Run cost

Variants ran one at a time in the order E1 -> E4 -> E2 -> E3 (cheapest first), each followed by its own control and checkpointed. Order changes no number.

| Step | wall time (s) | peak process RSS (MB) |
|---|---|---|
| baseline re-fit | 27.12 | 1768.5 |
| E1 | 33.68 | 1700.1 |
| E1 control (x5) | 9.75 | 1711.3 |
| E4 | 31.53 | 1629.7 |
| E4 control (x5) | 160.29 | 1819.6 |
| E2 | 101.33 | 1932.2 |
| E2 control (x5) | 260.28 | 1931.1 |
| E3 | 129.39 | 2198.9 |
| E3 control (x5) | 454.09 | 2272.6 |

Process RSS with the full table loaded: 1434.5 MB; after releasing it: 1432.7 MB. Peak RSS over the last invocation: 2272.6 MB. Steps resumed from a checkpoint show the numbers of the invocation that ran them.

> **Memory release did not take effect in this run.** The full table was dropped (1,434.5 to 1,432.7 MB above), but pyarrow's mimalloc pool kept the freed pages, so every peak in this table carries about 1.05 GB that the experiment did not need. Found after the run; the script now also calls `pyarrow.default_memory_pool().release_unused()`, verified on the real corpus at 1,398 to 348 MB. It affects memory only, no number on this page depends on it, and the run was not repeated.

## Controls

| Variant | mean AUROC | sd | permutations | allowed \|Δ\| | verdict |
|---|---|---|---|---|---|
| E1 | 0.5004 | 0.0071 | 5 | 0.0200 | chance, OK |
| E2 | 0.4995 | 0.0016 | 5 | 0.0200 | chance, OK |
| E3 | 0.5005 | 0.0019 | 5 | 0.0200 | chance, OK |
| E4 | 0.4981 | 0.0044 | 5 | 0.0200 | chance, OK |

Labels permuted with the fold assignment held fixed, so a leaking split would show up here as above-chance performance on labels that carry no information.

## Amendments

None: the four variants above are exactly the pre-registered set, with the pre-registered hyperparameters, and nothing was added after seeing results.

---

Regenerate with `python -u scripts/run_esm2_experiment.py --data-source hf --acknowledge-download --time-budget-min 7`, repeated until it exits 0 (exit 5 = paused at the time budget, 4 = paused for memory; both resume). Aggregate numbers only: no sequence, no per-clone prediction, no embedding is written here.
