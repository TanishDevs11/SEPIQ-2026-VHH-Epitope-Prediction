# ESM-2 on the leak-free split: pre-registration

**Registered:** 2026-12-10, committed to git **before** any ESM-2 embedding is
computed and before the experiment script exists. The commit that adds this
file is the registration record. Anything changed after that commit is marked
**post-hoc** in the "Amendments" section at the bottom, with the date and the
reason.

**Question.** Do ESM-2 sequence embeddings improve on the current handcrafted
LightGBM binder classifier, on the same leak-free split?

**Prior.** Modest. Track A's Phase 6 found no consistent ESM-2 win over
handcrafted features (ESM-2 150M, noise-aware sign test;
`../../reports/phase6/`). This corpus has 19,367 labelled rows. **"ESM-2 does
not help" is an acceptable, publishable outcome.** If that is the result, it is
the finding and is reported as such.

---

## 1. What is held fixed

Nothing about the split changes. If any of it has to, the experiment stops and
the change is reported before anything else runs.

| Item | Value |
|---|---|
| Rows | the 19,367 labelled rows (`Yes` 7,316 / `Not` 12,051); `noise`/`non-sig.` excluded, as in G2/G3 |
| Grouping | `cv.grouping: linkage` (single-linkage components at ≥93% identity, 8,438 groups) |
| Folds | `make_grouped_folds`, 5 folds, seed `20261129`, **hold-out fold 0 excluded and never scored**; 15,490 scored out-of-fold rows across 4 CV folds |
| Seed | `20261129` for every model and every control |
| Baseline | LightGBM on the 8,651 handcrafted features (`aac`, `dpc`, `physchem`, hashed 3-mers, `cdr`), `models.lightgbm` params from `configs/pipeline.yaml`, `deterministic: true` |
| Baseline numbers to reproduce | AUPRC 0.8000 (0.79997513888…), AUROC 0.8330, MCC 0.4800, fold std 0.0330, per-fold AUPRC 0.7537 / 0.8391 / 0.7858 / 0.8217 |
| References | prevalence floor 0.3777; 1-NN lookup 0.5107 (`split_comparison.md`) |

**Integrity check, run first:** the experiment re-fits the baseline and must
reproduce the pooled AUPRC **bit-for-bit**, as G9 does. If it does not, the
folds or features differ from the registered ones and the experiment stops.

## 2. Embeddings

| Item | Value |
|---|---|
| Model | `facebook/esm2_t12_35M_UR50D`, revision **`6fbf070e65b0b7291e7bbcd451118c216cff79d8`** (pinned; recorded with the cache) |
| Download | `model.safetensors` 136.0 MB plus tokenizer/config files (a few kB) |
| Inputs | the 19,367 labelled sequences only; the full 1.84M table is **not** embedded |
| Representation | last layer (layer 12), **mean over residue tokens only** (BOS/CLS, EOS and padding excluded), 480 dims, float32 |
| Precision | float32 inference (no fp16), so precision cannot be the reason a variant wins or loses |
| Truncation | none needed (sequences are 100–199 aa; the model's limit is 1,022 residues); a truncated sequence would stop the run |
| Cache | `track_b/cache/plm/` (gitignored), keyed by model, revision and the exact sequence set, with a metadata JSON recording revision, torch/transformers/CUDA versions, device and the array's SHA-256 |

## 3. The variants: exactly four, all reported

Hyperparameters are **fixed now and not tuned**. Nothing is selected on any
fold that is scored. If tuning ever became necessary it would be nested inside
the training folds, and it would be reported as post-hoc.

| ID | Features | Model | Fixed hyperparameters |
|---|---|---|---|
| **E1** | ESM-2 mean (480) | standardised + L2 logistic regression | `C=1.0`, `class_weight=balanced`, `max_iter=2000`, `random_state=seed`; scaler fit on the training folds only |
| **E2** | ESM-2 mean (480) | LightGBM | identical to the baseline's `models.lightgbm` params, `deterministic`, same seed |
| **E3** | handcrafted 8,651 ⊕ ESM-2 480 | LightGBM | identical to the baseline |
| **E4** | ensemble | rank average | equal-weight mean of within-fold percentile ranks of **baseline LightGBM** and **E1** OOF scores; no weights fitted |

Each variant is compared with the baseline on the same 15,490 out-of-fold rows.

## 4. Controls

Every variant gets a shuffled-label control: **5 permutations** of the labels
with the fold assignment held fixed, seeds `seed + 1000 + r` (the G4
convention). For E4, the ensemble is formed from the baseline's and E1's
shuffled-label OOF scores under the *same* permutation.

A control passes if `|mean AUROC − 0.5| ≤ max(0.02, 2·sd/√5)` (the
`run_baseline.py` rule). **If any control fails, the experiment stops.** No
metric of any variant is reported as a result: something is leaking.

## 5. Metrics reported for every variant

Pooled out-of-fold AUPRC, AUROC, MCC and balanced accuracy; mean ± sd of each
across the 4 CV folds; and 95% cluster-bootstrap CIs (B = 1,000, resampling
linkage groups; the G5 procedure) for AUPRC, AUROC and MCC. Each is shown
against the baseline row, the 0.3777 prevalence floor and the 0.5107 1-NN
lookup.

## 6. Decision rule, fixed now

The primary metric is pooled out-of-fold AUPRC. **Δ** = variant AUPRC −
baseline AUPRC, computed on the same rows.

A variant counts as a **real win** (and would be adopted) only if **all four**
hold:

1. **Size:** Δ ≥ **+0.033**, at least one baseline fold-to-fold standard
   deviation;
2. **Not noise:** the **paired** cluster-bootstrap interval for Δ excludes 0.
   Both models are evaluated on the same resampled linkage groups,
   B = 1,000, with Bonferroni adjustment for 4 variants, so it is a
   **98.75%** percentile interval;
3. **Consistent:** Δ > 0 in **all 4** CV folds;
4. **Clean:** the variant's shuffled-label control passes.

Every other outcome is reported in one of these categories:

| Outcome | Wording that will be used |
|---|---|
| paired interval includes 0 | "**indistinguishable from the baseline**", whatever the sign of Δ |
| interval excludes 0, Δ < 0.033, or not 4/4 folds | "detectable but below the pre-registered threshold; not adopted" |
| interval entirely below 0 | "worse than the baseline" |

**Why 0.033.** The baseline's AUPRC moves by 0.033 (one sd) from fold to fold,
purely from *which* linkage groups land in validation. An improvement smaller
than that would not reliably survive a different draw of clusters. It would
also not justify a 136 MB model dependency and a GPU step in a pipeline whose
baseline runs in 30 s on CPU. The G5 margin (+0.02) is a floor *against*
baselines, not a bar for adopting new machinery, so it is not reused here.
Criterion 2 is the separate statistical test: fold sd describes spread
*between* folds, while a paired comparison on identical rows has much less
noise, so the paired interval is what can tell a small real effect from
none. Both have to agree before anything is called a win.

## 7. What happens with the result

- **A win (all four criteria):** the best winning variant replaces the G5
  model, the gates are re-run on real data, and the README table is
  regenerated from that run.
- **No win:** the handcrafted baseline stays the headline and G5 is not
  touched. The negative result goes in `reports/esm2_results.md`, and
  `features.plm.enabled` stays `false`, with the decision recorded in
  `features/plm.py`.

In both cases all four variants and all their controls are reported,
including every one that loses.

---

## Amendments (post-hoc)

No variant, metric, threshold or hyperparameter was added or changed. Any
that is goes here, dated, with the reason, and is reported separately from
E1–E4.

**2026-12-10, execution only.** The changes below were made before any
variant result existed; this note was written after the run finished.
The first real run was stopped by the host's low-memory guard before any
variant finished. The script was then changed in ways that alter *when* and
*with how much memory* numbers are computed, not *which* numbers:

- the variants run one at a time in the order E1 → E4 → E2 → E3 (cheapest
  first), each followed immediately by its own control, instead of all four
  variants then all four controls;
- each finished variant and each control permutation is checkpointed
  (aggregate numbers only), and a stopped run resumes after re-checking the
  baseline bit-for-bit; a recorded failed control is never re-run;
- each control permutation is computed by a function that reproduces
  `cv.shuffled_label_control` exactly (same permutation seeds, same CV call;
  `tests/test_esm2_experiment.py` asserts bit-identical AUROCs);
- the full 1.84M-row table and pyarrow's memory pool are released before any
  model runs, and models are freed between folds.

On the mock corpus every variant and control number was identical before and
after these changes, and identical across a run split into three resumed
invocations.
