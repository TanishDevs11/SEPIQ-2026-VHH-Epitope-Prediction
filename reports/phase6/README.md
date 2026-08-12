# Phase 6: Embedding Comparison and the Domain-Adaptation Gate

Consolidates this phase's four pieces: compute setup, the ESM-2 embedding
cache, the noise-aware encoder comparison, and the distance-decay probe -
ending in a go/no-go gate on roadmap Phase 5 (domain-adaptive pretraining).
Detail is in each linked report; this page is the bottom line.

## Compute mode: GPU

RTX 4060 Laptop GPU (8.6 GB VRAM). `torch==2.11.0+cu128` installed for this
session (Python 3.14 only publishes CUDA wheels on the `cu128` index).
Full detail: [`esm2_embedding_cache.md`](esm2_embedding_cache.md).

## What was generated

All 19,367 frozen-labeled-set sequences embedded with ESM-2 150M
(`facebook/esm2_t30_150M_UR50D`, never the 650M final-config checkpoint),
CDR3+whole-sequence pooled, float16, hash-keyed cache with full provenance.
Cache round-trip, SHA-256 integrity, and full manifest resolution verified.

ProtT5 and AntiBERTy could not be cached in this environment - ProtT5-XL
(~3B params) crashed with a Rust-level allocator abort loading in available
memory; AntiBERTy hit a genuine `transformers` 5.15.0 API incompatibility
(`'AntiBERTy' object has no attribute 'all_tied_weights_keys'`). Both are
recorded as unavailable with their real errors, never faked.

## The noise-aware encoder verdict

Full detail: [`encoder_comparison.md`](encoder_comparison.md).

Neither `esm2` (alone) nor `combined_esm2` (handcrafted+CDR concatenated
with ESM-2) shows a statistically consistent win over the Phase 4
handcrafted+CDR baseline across the 3-model (logistic_l2, random_forest,
lightgbm) x 3-competitor grid: **3/9 wins, sign-test p=0.51** - no better
than chance, in sharp contrast to Phase 4's CDR-vs-whole-sequence result
(21/21 wins, p=4.8e-7). Of the 3 individual deltas that do exceed their own
fold-noise band, **all 3 are losses** for embeddings.

A real sub-pattern survives the pooled average: **logistic_l2 wins 3/3
competitors in both embedding arms; random_forest and lightgbm lose 3/3
each**, identically in both arms. Embeddings help a linear model and hurt
tree ensembles under fixed Phase 4 hyperparameters - a model-family effect,
not noise, but not a property of the encoder alone either.

## The distance-decay finding

Full detail: [`distance_decay.md`](distance_decay.md).

Stratifying frozen-test performance by nearest-training-neighbor identity
(Phase 4's own `nearest_neighbor_identity` tool) surfaces the one place
embeddings clear this project's noise bar cleanly: for **Trastuzumab and
Pertuzumab, with logistic_l2**, the embedding-vs-handcrafted advantage
grows sharply in the far (low-identity) bucket - Pertuzumab far-bucket
delta **+0.245**, Trastuzumab **+0.061 to +0.076**, both far larger than
those configs' near-bucket deltas (~0.000-0.005). This pattern is **absent
for random_forest in every competitor (0/6)** and **absent for RabMAb with
either model (0/4)** - RabMAb's far bucket is uniformly worse than its near
bucket for embeddings, the opposite direction. 4/12 (embedding_arm,
competitor, model) combinations show the growing-advantage pattern; all 4
are logistic_l2 on Trastuzumab or Pertuzumab.

## The adaptation gate: DEFER

Full reasoning: [`adaptation_gate.md`](adaptation_gate.md).

Domain adaptation (roadmap Phase 5) would measure adapted-vs-frozen ESM-2,
an expected effect smaller than frozen-ESM-2-vs-handcrafted+CDR - which was
just shown to mostly not clear this project's own noise band (no mean-level
win; the only noise-clearing individual deltas are losses; the one real
positive signal is narrow - one model family, two of three competitors,
and absent for RabMAb, the competitor that most needs help). **Recommend
deferring domain adaptation this round** and spending the remaining time on
the structural pipeline instead. The narrow logistic_l2 far-bucket signal
for Trastuzumab/Pertuzumab is flagged as a cheaper thing to revisit first
(recalibrating model choice per feature arm) if time allows, before any
future adaptation investment.

## AntiBERTy framing

Never ran in this environment (dependency incompatibility, not faked). The
roadmap caveat - AntiBERTy/AbLang are trained on conventional VH/VL, not
VHH, so transfer is an open test, never assumed - remains untested. Any
future AntiBERTy number is one data point in that open comparison, never
evidence of VHH validation.

## Model registry: no change

`src/models/registry.py`'s `MODEL_REGISTRY` (classifier constructors) and
`PLM_REGISTRY` (backend availability metadata, describing a clean clone's
default state before `pip install -e .[plm]`) are both left as-is. No
embedding arm won decisively enough to replace Phase 4's random_forest +
handcrafted+CDR as the recommended default per-competitor config
(`reports/phase4/README.md`) - the only embedding win is conditional on
switching to logistic_l2, which is not the per-competitor winner on its own
handcrafted-only merits either. `PLM_REGISTRY`'s `esm2` entry describes a
clean-clone default (weights not installed until the optional `plm` extra
is installed), which remains accurate independent of this session's
environment having them installed.

## Invariants confirmed intact

- `src/her2_numbering.py`: no diff against the version this phase started
  from (never touched).
- `import src.embeddings` succeeds without heavy deps at the source-code
  level (all PLM imports remain lazy, inside functions - no module-level
  `import torch`/`transformers`/`antiberty` was added).
- Backends clean-skip on missing/broken dependencies (ProtT5, AntiBERTy)
  rather than returning placeholder embeddings.
- No AntiBERTy-validated-for-VHH claim anywhere in this phase's reports.
- Frozen artifacts (`data/processed/splits.parquet`, `labels.parquet`,
  Phase 4 registry) untouched - only read, never regenerated.
- `pytest -q`: 29/29 passed throughout this phase.
- No giant files, model weights, or `.pyc` staged - the embedding cache
  (`data/processed/embeddings/`) is gitignored (`data/processed/` in
  `.gitignore`); only reports (largest committed artifact: ~120 KB PNG
  curves) were committed.
