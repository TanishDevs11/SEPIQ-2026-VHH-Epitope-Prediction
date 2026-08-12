# Research log

One narrative entry per week/session. Negative results and blocked items
logged with the same discipline as positive ones (P5/P6).

---

## 2026-08-12 — PR #11 (H-branch): title/diff contradiction, nothing landable

**What happened.** PR #11's title claimed to "restore `src/her2_numbering.py`
to the intended HER2 antigen numbering implementation," but CodeRabbit's
summary showed the diff also carried the full Phase 5 embedding payload and
Phase 1 EDA modules - the same stale-base bundle rejected in #3/#5 and
partially in #7/#9. Diagnosed before touching anything:

1. `git diff origin/main origin/H-branch -- src/her2_numbering.py` was
   **empty** - the branch's copy is already byte-identical to current main.
   The "restoration" is a no-op; main was never broken on this branch's own
   terms once compared against itself, not some earlier main snapshot.
2. `git merge-base origin/main origin/H-branch` resolved to
   `443811f` ("Research log: append Phase 4 report-back summary",
   2026-08-03) - the same stale base as #7/#9. Main has 11 commits since
   then that H-branch never picked up: all of Phase 5A (#7/#8) and Phase 5B
   (#9/#10).
3. Full diff (`git diff --stat origin/main origin/H-branch`, 22 files
   changed) bucketed as: (a) `her2_numbering.py`, `pyproject.toml`,
   `src/models/registry.py`, `src/antiberty_embeddings.py`,
   `src/prott5_embeddings.py` - no diff, already identical; (b) every
   Phase 5 file (`embeddings.py`, `embedding_cache.py`,
   `embedding_benchmark.py`, `embedding_dataset.py`, `esm2_embeddings.py`,
   `configs/phase5_embeddings.yaml`, `reports/phase5/*`,
   `reports/Phase5_Plan.md`) - pure regressions to the pre-Phase-5A/5B
   state (e.g. `Phase5_Plan.md` reverts to "no embeddings are generated in
   this phase" and `dependency_versions.json` reverts to an older
   torch-unavailable snapshot); (c) `src/numbering.py` - regression,
   reintroducing the old `number_sequences`/Phase 3 dual-calling-convention
   shim main had already cleaned up in Phase 4; (d) `docs/feature_inventory.md`,
   `reports/Phase3_Summary.md` - stale docs still describing CDR features
   and PLM embeddings as unimplemented "future work," predating Phase 4/5;
   (e) `src/eda/label_analysis.py`, `src/eda/sequence_statistics.py` - the
   same stale/lower-rigor EDA (His-tag inflation bug) already excluded from
   #3/#5/#7/#9; (f) `tests/test_embedding_cache.py` - branch has none,
   would delete the 9 regression tests PR #9/#10 added; (g)
   `src/eda/sequence_quality.py`, `reports/eda/ie_scores.md` - trivial
   whitespace/formatting noise only.

No file in the diff contained content that was both new and correct
relative to current main. There was nothing to extract onto an integration
branch.

Verified current main directly (no branch changes needed): `her2_numbering.py`
`get_residue_ids()`/`n_residues()`/`PROVISIONAL_RESIDUE_IDS` intact
(630 residues, HER2_UNIPROT `P04626`, PROVISIONAL scheme). `import
src.embeddings` succeeds with torch installed but sentencepiece/antiberty
absent (`esm2.available() == True`, `prott5.available() == False`,
`antiberty.available() == False` - real status, not placeholders).
`pytest -q`: 29 passed. `python -m src.submit --null` + `--validate`:
3,150 rows, all 5 checks PASS. `git status` clean on `main`.

PR #11 closed (not merged) with a single summary comment explaining the
no-op restoration and the stale Phase 5/EDA regression, no itemized review
thread. `H-branch` not deleted.

**Status:** STOPPED-BY-DESIGN (nothing to merge, not a blocker). The
`her2_numbering.py` "restoration" was a no-op; main was already correct
and untouched. `H-branch` remains stale-based at the pre-Phase-5A commit;
any future PR from it will need the same diagnosis until it's rebased onto
current main.

---

## 2026-08-12 — Phase 6: ESM-2 embedding benchmark and the domain-adaptation gate

**What happened.** This session's Phase 6 task (roadmap "Embedding
comparison," run ahead of table order same as Phase 4 was) had one job:
compare frozen PLM embeddings against the Phase 4 handcrafted+CDR baseline
in a way that could detect signal through the fold noise Phase 4 itself
flagged (individual CDR-vs-whole-sequence deltas were smaller than fold
std at this sample size; only the 21-comparison sign test, p=4.8e-7, was
significant), then use the result as a genuine go/no-go gate on domain
adaptation (roadmap Phase 5) rather than defaulting to "proceed."

**Task 0 (compute detection):** GPU MODE. This machine has an RTX 4060
(8.6 GB VRAM) but the venv's torch was CPU-only; Python 3.14 only has
CUDA-enabled torch wheels on the `download.pytorch.org/whl/cu128` index
(cu121/124/126 don't publish `cp314` yet), so `torch==2.11.0+cu128` was
installed for this session. Also installed: `sentencepiece`, `fair-esm`,
`psutil`, `protobuf`, `tiktoken`, `antiberty`.

**Task 1 (embeddings):** All 19,367 labeled sequences embedded with ESM-2
150M (never 650M, per README.md P1 tiering), CDR3+whole-sequence pooled
(1280-dim), float16, on GPU in 102.5s. Cache round-trip, SHA-256, and full
manifest resolution verified. ProtT5-XL (~3B params) crashed with a
Rust-level allocator abort loading in available memory (`memory allocation
of 66979400 bytes failed` - not a catchable Python exception); AntiBERTy
hit a genuine `transformers` 5.15.0 incompatibility
(`AttributeError: 'AntiBERTy' object has no attribute
'all_tied_weights_keys'` inside `_finalize_model_loading`). Neither was
patched around; both recorded unavailable with their real errors.

**Task 2 (noise-aware encoder comparison):** Extended
`src.embedding_benchmark.run_benchmark` to sweep the Phase 4 model set
(logistic_l2, random_forest, lightgbm) instead of random_forest only, and
added `src.phase6_encoder_comparison` for the sign test. Result: neither
`esm2` nor `combined_esm2` shows a consistent win over handcrafted+CDR
(3/9, sign-test p=0.51 - no better than chance, contrast Phase 4's
p=4.8e-7). The 3 individual deltas that do exceed their own fold-noise
band are all losses. A real sub-pattern survives the average: logistic_l2
wins 3/3 competitors in both embedding arms; random_forest and lightgbm
lose 3/3 each, identically in both arms - embeddings help the linear model
and hurt tree ensembles under fixed Phase 4 hyperparameters.

**Task 3 (distance-decay):** Reused Phase 4's
`generalization_probe.nearest_neighbor_identity` to stratify frozen-test
performance by training-set distance for handcrafted+CDR, esm2, and
combined_esm2, across random_forest and logistic_l2. Real result: for
Trastuzumab and Pertuzumab with logistic_l2, the embedding advantage over
handcrafted grows sharply in the far (low-identity) bucket - Pertuzumab
+0.245, Trastuzumab +0.061 to +0.076, both far larger than near-bucket
deltas (~0.000-0.005) and larger than those configs' own cv_pool fold std.
Absent for random_forest in every competitor (0/6) and absent for RabMAb
with either model (0/4) - RabMAb's far bucket is uniformly worse than near
for embeddings, the opposite direction. Found and fixed a real bug in the
first draft of the near/far bucket-labeling logic (compared each bucket's
own max id to itself, always True) before this result was trustworthy.

**Task 4 (AntiBERTy framing + gate):** No AntiBERTy number exists to frame
(see Task 1). Gate decision in `reports/phase6/adaptation_gate.md`:
**DEFER** domain adaptation this round. Adapted-vs-frozen ESM-2 is a
smaller expected effect than frozen-ESM-2-vs-handcrafted+CDR, which mostly
did not clear this project's own noise band (no mean-level win; the only
noise-clearing individual deltas are losses); the one real positive signal
is narrow (one model family, two of three competitors, absent for RabMAb -
the competitor most needing help). Recommended the structural pipeline for
the remaining week instead, flagging the logistic_l2 far-bucket signal as
a cheaper thing to revisit first if time allows.

**Task 5 (consolidate):** `reports/phase6/README.md` written. No
`src/models/registry.py` change - no embedding arm won decisively enough
to replace Phase 4's random_forest + handcrafted+CDR as the default
per-competitor recommendation. README.md status board updated: Phase 6
marked done (ahead of table order), Phase 5 marked "deferred (gated
no-go)" with the reasoning, not left blank. Verified: `her2_numbering.py`
no diff from phase start; `import src.embeddings` still lazy (no top-level
heavy imports added); `pytest -q` 29/29 throughout; frozen
splits.parquet/labels.parquet only read, never regenerated; embedding
cache (`data/processed/embeddings/`) gitignored, nothing large staged.

**Status:** COMPLETE. Compute mode was GPU (not the no-GPU job-script
fallback path). Adding embeddings does not improve PR-AUC consistently
across the model x competitor grid at the mean level (sign-test p=0.51,
not significant); one individual-config effect (ESM-2 alone, tree
ensembles) exceeds fold noise, but as a loss, not a gain. Distance-decay
shows embeddings do help more on far-from-training clones, but only for
Trastuzumab/Pertuzumab with logistic_l2 - not RabMAb, not tree ensembles.
Domain-adaptation gate: DEFER, structural pipeline recommended instead.
PLM deps actually installed: torch (cu128), transformers, sentencepiece,
fair-esm, antiberty, protobuf, tiktoken, psutil - ESM-2 fully working;
ProtT5 blocked by a memory/allocator crash on the XL checkpoint; AntiBERTy
blocked by a transformers-version incompatibility. Invariants intact,
frozen artifacts untouched, tests green throughout.
