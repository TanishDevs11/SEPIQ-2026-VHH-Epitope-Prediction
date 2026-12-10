# Track B gate report

**Generated:** 2026-12-10 08:48:18 UTC  
**Data:** `REAL`

## Summary

| Gate | Name | Status | Time |
|---|---|---|---|
| `g0_spec` | Spec & access | **WARN** | 1.29s |
| `g1_schema` | Schema & integrity | **WARN** | 4.75s |
| `g2_labels` | Label consistency & leakage | **WARN** | 4.44s |
| `g3_splits` | Split integrity | **WARN** | 22.88s |
| `g4_sanity` | Sanity & null models | **PASS** | 29.43s |
| `g5_performance` | Performance | **PASS** | 50.31s |
| `g6_calibration` | Calibration & robustness | **WARN** | 56.84s |
| `g7_submission` | Submission format | **BLOCKED** | 0.01s |
| `g8_hygiene` | Repo hygiene & licence | **PASS** | 2.36s |
| `g9_reproducibility` | Reproducibility & provenance | **PASS** | 28.05s |

## `g0_spec` — Spec & access

**Status:** WARN

- **TASK MISMATCH.** SPEC.md records that the official Track B deliverable (atomic complex structures, CAPRI/DockQ) is NOT the task the released training corpus supports (sequence -> binder). This pipeline builds the latter as Tier-2 supervision. The G7 submission gate is BLOCKED and submit/writer.py refuses to emit, so no file can claim otherwise. See SPEC.md section 1.
- Track B's published submission window has CLOSED (CAPRI R66 human prediction end 2026-11-20 23:59). The organiser extension recorded in ../README.md is RESOLVED in SPEC.md section 6: it applied to Track A and was already baked into the 2026-10-31 date, so it opens no Track B window.
- CAPRI registration is NOT CONFIRMED and CAPRI registration is closed. Recorded as-is, not assumed.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| spec.task_definition — required for the pipeline to proceed | `FOUND` | `FOUND or FOUND_PARTIAL` | PASS |
| spec.evaluation_metric — required for the pipeline to proceed | `FOUND` | `FOUND or FOUND_PARTIAL` | PASS |
| spec.submission_format — required for the pipeline to proceed | `FOUND_PARTIAL` | `FOUND or FOUND_PARTIAL` | PASS |
| spec.task_mismatch — released corpus's task differs from the official deliverable | `True` | `-` | WARN |
| spec.track_b_deadline — informational; does not block the pipeline | `CLOSED` | `-` | WARN |
| spec.track_a_deadline — informational; does not block the pipeline | `CLOSED` | `-` | WARN |
| spec.deadline_extension — informational; does not block the pipeline | `FOUND` | `-` | PASS |
| hf_token_present — read from $HF_TOKEN or the huggingface-cli cache; value never logged | `True` | `-` | PASS |
| hf_files_listable — authorised: metadata probe of AVIDa-hHER2.csv succeeded | `True` | `-` | PASS |
| hf_n_files | `5` | `-` | PASS |
| raw_data_present_locally — the main table is already in track_b/data/raw/ | `True` | `-` | PASS |

## `g1_schema` — Schema & integrity

**Status:** WARN

- 7 column(s) are spelled differently in the files than on the dataset card: 'Background IE-score' -> 'background_IE_score', 'Binary Label' -> 'binary_label', 'Cluster size' -> 'Cluster_size', 'Label' -> 'label', 'Sequence' -> 'sequence', 'Target IE-score' -> 'target_IE_score', 'Total' -> 'total'. The real header wins; the card's spelling is kept in configs/schema.yaml:card_aliases for the documentation trail. Code reaches columns only through schema.column(<logical name>).
- 'Cluster size' disagrees with the counted membership on 104 row(s). Expected if this table is a SUBSET of the corpus (sizes were computed on the whole), which is why this is a WARN. On the full table it would mean the cluster columns were not carried over faithfully.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| n_rows | `1843875` | `-` | PASS |
| n_columns | `36` | `-` | PASS |
| missing_required_columns — fix configs/schema.yaml if the real headers differ | `[]` | `== []` | PASS |
| n_columns_renamed_from_card — card display name differs from the real CSV header | `7` | `-` | PASS |
| n_empty_sequences | `0` | `<= 0` | PASS |
| fraction_non_canonical_sequences — rows are quarantined, never silently dropped | `0` | `<= 0.01` | PASS |
| fraction_length_outliers — outside 90-160 aa | `2.386e-05` | `<= 0.02` | PASS |
| sequence_length_min | `100` | `-` | PASS |
| sequence_length_max | `199` | `-` | PASS |
| sequence_length_median | `129` | `-` | PASS |
| n_duplicate_sequences — the card calls the corpus 'unique VHH sequences' | `0` | `== 0` | PASS |
| n_duplicate_onu_ids | `0` | `<= 0` | PASS |
| n_clusters | `473728` | `-` | PASS |
| n_cluster_size_mismatches — 'Cluster size' vs. counted members in this table | `104` | `<= 0` | WARN |
| label_counts | `{'non-sig.': 1823762, 'Not': 12051, 'Yes': 7316, 'noise': 746}` | `-` | PASS |
| unexpected_label_values — label vocabulary from the card | `[]` | `== []` | PASS |
| n_label_binder — 0.40% of rows | `7316` | `-` | PASS |
| n_label_non_binder — 0.65% of rows | `12051` | `-` | PASS |
| n_label_noise — 0.04% of rows | `746` | `-` | PASS |
| n_label_non_significant — 98.91% of rows | `1823762` | `-` | PASS |
| background_ie_min_max — -500 is the documented substitute for negative infinity | `[-500.0, 500.0]` | `-` | PASS |
| n_background_ie_non_numeric — non-numeric or missing IE-score; G2 reports these unresolvable | `0` | `== 0` | PASS |
| target_ie_min_max — -500 is the documented substitute for negative infinity | `[-500.0, 500.0]` | `-` | PASS |
| n_target_ie_non_numeric — non-numeric or missing IE-score; G2 reports these unresolvable | `0` | `== 0` | PASS |

## `g2_labels` — Label consistency & leakage

**Status:** WARN

- Label is reproducible from the IE-scores at 100.0000% agreement. This CONFIRMS the leakage hypothesis: 'Background IE-score' and 'Target IE-score' are the target in disguise and must never be model features. Enforcement: configs/schema.yaml:forbidden_features + features/matrix.py.
- Read count alone reaches AUROC 0.605 on this corpus (vs 0.654 for sequence-derived features). That is expected -- the label comes from enrichment -- and is exactly why 'Total', the sublibrary counts and '#ONU ID' (which is ordered by descending read count) are forbidden as features. This is a WARN, not a FAIL: the fact is informational, the enforcement is what matters.
- Training policy: Yes/Not only. 98.9% of rows are excluded (746 noise + 1,823,762 non-sig.). The card assigns 'Binary Label' to Yes/Not only and calls the rest 'pending', so treating them as negatives would be a modelling assumption dressed as a data fact. The soft-negative experiment exists behind training.include_non_sig_as_soft_negatives and is off by default. noise rows are never included: they are clones enriched in the negative controls, i.e. assay artifacts.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| label_agreement_rate — FAIL below 0.99; re-derived from the two IE-scores | `1` | `>= 0.999` | PASS |
| n_comparable_rows | `1843875` | `-` | PASS |
| n_unresolvable_labels — a missing IE-score makes the rules unevaluable | `0` | `== 0` | PASS |
| n_binary_label_violations — must be non-null exactly where Label is Yes or Not | `0` | `== 0` | PASS |
| forbidden_features_blocked — a deliberately injected forbidden column must be refused | `True` | `== True` | PASS |
| n_forbidden_names_in_feature_matrix — features are built from Sequence alone | `0` | `== 0` | PASS |
| n_forbidden_columns_detected | `40` | `-` | PASS |
| total_only_auroc — informational: read count must stay forbidden either way | `0.6049` | `<= 0.6` | WARN |
| sequence_only_auroc | `0.6535` | `-` | PASS |
| supervised_positive_rate — Yes / (Yes + Not) -- the prevalence every AUPRC must be read against | `0.3778` | `-` | PASS |
| fraction_excluded_from_training — noise + non-sig., excluded by default | `0.9895` | `-` | PASS |
| n_supervised_rows — Yes + Not; too few makes grouped CV meaningless | `19367` | `>= 100` | PASS |

## `g3_splits` — Split integrity

**Status:** WARN

- 6,884 of 8,438 linkage groups hold a single row: that row has no neighbour at or above 93% identity anywhere in the labelled corpus. These are the rows a model must genuinely generalise to, not recall.
- Max train/validation similarity proxy on fold 1: 0.953 (median 0.492, p99 0.750) over 2,000 sampled validation sequences. Method: MinHash(128 perm) Jaccard on 5-mers. Read it with the caveat that k-mer Jaccard UNDER-reports true sequence identity, so a high value is strong evidence of a near-duplicate while a low value is weaker evidence of its absence. The absolute level is also inflated by the shared VHH framework, which every clone has in common regardless of relatedness -- compare the max against the median, not against 0.
- The proxy exceeds the threshold (0.953), but under linkage grouping that is a statement about the proxy, not about the split: k-mer Jaccard is inflated by the VHH framework every clone shares, and the single-linkage closure makes a true >=93% pair across folds impossible. Believe the exact audit below, which is the same relation the split was built from. If the exact audit is 0 and the proxy is high, the proxy is wrong.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| organizer_split_column — an organiser split would take priority over ours | `none found` | `-` | PASS |
| grouping — linkage is leak-free by construction; released_cluster is not | `linkage` | `== linkage` | PASS |
| shared_clusters_across_folds — grouping must make this exactly 0 | `0` | `<= 0` | PASS |
| shared_sequences_across_folds | `0` | `<= 0` | PASS |
| n_splits | `5` | `-` | PASS |
| n_clusters | `8438` | `-` | PASS |
| largest_group_fraction_of_rows — a group larger than one fold cannot be placed; single linkage chaining is how this breaks | `0.0489` | `<= 0.2` | PASS |
| n_singleton_groups — unclustered rows given their own group id; never dropped | `6884` | `-` | PASS |
| n_rows | `19367` | `-` | PASS |
| global_positive_rate | `0.3778` | `-` | PASS |
| max_fold_positive_rate_deviation — absolute deviation from the global positive rate | `0.0001733` | `<= 0.02` | PASS |
| folds_missing_a_class — a fold with one class cannot be scored | `[]` | `== []` | PASS |
| fold_sizes | `{...}` | `-` | PASS |
| holdout_fold — frozen; excluded from CV so it stays a hold-out | `0` | `-` | PASS |
| min_positives_per_fold — fewer than ~10 makes a fold's AUPRC very noisy | `1462` | `>= 10` | PASS |
| max_identity_proxy — MinHash(128 perm) Jaccard on 5-mers; a PROXY, not an alignment | `0.9531` | `<= 0.93` | WARN |
| identity_proxy_p99 | `0.75` | `-` | PASS |
| identity_proxy_median | `0.4922` | `-` | PASS |
| fraction_validation_rows_with_near_identical_training_neighbour — true identity >= 0.93, exact (not the proxy) | `0` | `<= 0.05` | PASS |
| nearest_neighbour_identity_median | `0.8659` | `-` | PASS |
| nearest_neighbour_identity_max | `0.9299` | `-` | PASS |

## `g4_sanity` — Sanity & null models

**Status:** PASS

- Shuffled-label control passed: AUROC 0.4993 +/- 0.0061 over 5 permutations, i.e. indistinguishable from chance. The pipeline is not leaking through its plumbing.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| n_features | `8651` | `-` | PASS |
| feature_blocks | `{...}` | `-` | PASS |
| features_deterministic — sha256 7344dac87fb7... | `True` | `== True` | PASS |
| majority_auprc | `0.3777` | `-` | PASS |
| majority_auroc | `0.4999` | `-` | PASS |
| length_only_auprc | `0.3869` | `-` | PASS |
| length_only_auroc | `0.5166` | `-` | PASS |
| logistic_aac_auprc | `0.5651` | `-` | PASS |
| logistic_aac_auroc | `0.7097` | `-` | PASS |
| constant_predictor_auroc_is_chance — metric plumbing check: a constant vector must score exactly 0.5 | `0.5` | `== 0.5` | PASS |
| majority_oof_auroc_near_chance — deviates from 0.5 only because per-fold training prevalences differ | `0.0001198` | `<= 0.02` | PASS |
| majority_auprc_equals_prevalence — AUPRC floor is the prevalence (0.3777) | `6.969e-05` | `<= 0.01` | PASS |
| strongest_baseline — this is the floor G5 must beat by its configured margin | `logistic_aac (AUPRC 0.5651)` | `-` | PASS |
| shuffled_label_mean_auroc — mean over 5 permutations; std 0.0061 | `0.4993` | `0.5 +/- 0.0200 0.5` | PASS |
| shuffled_label_detection_limit — max(configured 0.02, 2 x SE 0.0055); leakage smaller than this is below the test's power here | `0.02` | `-` | PASS |
| shuffled_label_per_repeat | `[0.5064248617973304, 0.4942595422401075, 0.5020818111509796, 0.49013544487531924, 0.5036068480773128]` | `-` | PASS |
| g4_runtime_seconds — budget applies to MOCK only; real data is expected to be slower | `29.43` | `-` | PASS |

## `g5_performance` — Performance

**Status:** PASS

- Primary metric is **auprc**, chosen as a DEFAULT, not sourced from the challenge: pipeline.yaml default; the official Track B metric (DockQ) is structural and has no counterpart for a per-sequence classifier (SPEC.md section 2). It is an internal model-selection metric only, and no leaderboard position follows from it.
- [REAL] LightGBM auprc=0.8000 (95% CI [0.7691, 0.8280], cluster bootstrap, B=1000), fold std 0.0330, vs logistic_aac 0.5651 -> margin +0.2349 (required +0.0200). Prevalence 0.3777, so the AUPRC floor is 0.3777 and this is 2.12x it.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| primary_metric — pipeline.yaml default; the official Track B metric (DockQ) is structural and has no counterpart for a per-sequence classifier (SPEC.md section 2) | `auprc` | `-` | PASS |
| model_auprc — prevalence 0.3777 | `0.8` | `-` | PASS |
| baseline_auprc — strongest: logistic_aac | `0.5651` | `-` | PASS |
| margin_over_strongest_baseline — model minus logistic_aac | `0.2349` | `>= 0.02` | PASS |
| fold_std — auprc standard deviation across folds | `0.03298` | `<= 0.08` | PASS |
| oof_auroc | `0.833` | `-` | PASS |
| oof_auprc | `0.8` | `-` | PASS |
| oof_mcc | `0.48` | `-` | PASS |
| oof_f1 | `0.6932` | `-` | PASS |
| oof_balanced_accuracy | `0.7472` | `-` | PASS |
| oof_f1_threshold — chosen on the pooled OOF vector, not inside a fold | `0.01478` | `-` | PASS |
| auprc_lift_over_prevalence — AUPRC / prevalence; 1.0 means no better than random | `2.118` | `-` | PASS |
| enrichment_at_1pct — fold enrichment of binders in the top 1% -- the number a wet lab cares about | `2.647` | `-` | PASS |
| auprc_ci95 — cluster bootstrap: whole clusters resampled, since rows within a 93%-identity cluster are not independent | `[0.7691, 0.828]` | `-` | PASS |
| ci_clears_baseline — the bootstrap CI excludes the baseline score | `True` | `== True` | PASS |
| per_fold_auprc | `[0.7537, 0.8391, 0.7858, 0.8217]` | `-` | PASS |
| n_scored_rows | `15490` | `-` | PASS |
| cv_seconds | `27.9` | `-` | PASS |

## `g6_calibration` — Calibration & robustness

**Status:** WARN

- Calibration: isotonic: ECE 0.2344 -> 0.0293 (improved), Brier 0.2242 -> 0.1565, AUROC 0.8330 -> 0.8210 (ranking must be unchanged)
- Pooled AUROC moved 0.0120 under calibration while the worst within-fold shift was 0.0022. That is the expected consequence of cross-fitting (one monotone map per fold, pooled together), not a broken calibrator. Practical consequence: rank clones on the UNCALIBRATED scores and use calibrated values only where a probability is needed.
- Performance drops 52.0% (in AUPRC lift) on stratum mother_library=neither relative to the pooled result. Check whether that stratum is a group the model cannot generalise to -- a collapse on singleton clusters in particular would mean the model recognises families it has already seen rather than learning sequence determinants.
- Rank stability over seeds [20261129, 7, 1337]: Spearman 0.9566 (min pairwise), top-1% overlap 85.06%, AUPRC {20261129: 0.8, 7: 0.8027, 1337: 0.7991}.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| calibration_method | `isotonic` | `-` | PASS |
| ece_before | `0.2344` | `-` | PASS |
| ece_after — cross-fitted: no prediction scored by a calibrator that saw it | `0.02925` | `<= 0.1` | PASS |
| calibration_improved_ece — 0.2344 -> 0.0293 | `True` | `== True` | PASS |
| max_within_fold_auroc_shift — a monotone map must not reorder WITHIN a fold | `0.00225` | `<= 0.01` | PASS |
| pooled_auroc_shift_from_calibration — expected and benign: cross-fitting uses a different map per fold, so rank clones on uncalibrated scores | `0.01199` | `-` | PASS |
| max_relative_auprc_lift_drop — worst stratum: mother_library=neither; measured in lift over each stratum's own prevalence | `0.5199` | `<= 0.15` | WARN |
| n_strata_scored | `9` | `-` | PASS |
| min_rank_spearman_across_seeds — over seeds [20261129, 7, 1337]; pairwise minimum | `0.9566` | `>= 0.9` | PASS |
| seed_auprc_values | `{20261129: 0.8, 7: 0.8027, 1337: 0.7991}` | `-` | PASS |
| top1pct_overlap_across_seeds — fraction of the top 1% of clones shared between seeds -- the set a wet lab would actually pick | `0.8506` | `-` | PASS |

## `g7_submission` — Submission format

**Status:** BLOCKED

- **BLOCKED, not failed.** G7 cannot pass for reasons outside this repository: the submission contract in SPEC.md section 10 has UNKNOWN fields: `filename_pattern`, `pdb.header_target_pattern`; and the official artifact is `atomic_complex_structure` (3D complex coordinates scored by DockQ) and this pipeline produces `per_sequence_probability`, so no file it makes can satisfy the contract even once the format is known. The writer refuses to emit, and later gates still run.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| allow_guessed_format — guessing a submission format is forbidden (CLAUDE.md rule 4) | `False` | `== False` | PASS |
| spec.submission_format — SPEC.md section 9 | `FOUND_PARTIAL` | `-` | PASS |
| contract.container — SPEC.md section 10 | `pdb` | `-` | PASS |
| contract.unresolved_fields — UNKNOWN in SPEC.md section 10; filling one in needs a source, not a guess | `['filename_pattern', 'pdb.header_target_pattern']` | `== []` | BLOCKED |
| contract.artifact — what the official deliverable is vs what this pipeline produces | `atomic_complex_structure` | `== per_sequence_probability` | BLOCKED |
| writer_refuses_while_blocked — submit/writer.py must refuse to emit a Track B entry while G7 is blocked | `True` | `== True` | PASS |
| files_in_submission_dir — while blocked, any file there could only have been produced by guessing | `0` | `== 0` | PASS |

## `g8_hygiene` — Repo hygiene & licence

**Status:** PASS

- Track A check scope: `check_track_a_untouched` used to diff against `main`, which passes trivially now that track_b is merged. This gate compares against the recorded pre-Track-B baseline `6f5c149810c1` instead (`gates.g8_hygiene.track_a_baseline_sha`). It proves Track A is byte-identical to its state before Track B began; if Track A is ever changed on purpose, the baseline must be advanced deliberately.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| tracked_files_scanned — 71 under track_b/ | `381` | `-` | PASS |
| tracked_data_extension_files — track_b/ only | `0` | `== 0` | PASS |
| tracked_files_over_5mb — track_b/ only | `0` | `== 0` | PASS |
| token_shaped_strings — hf_, hf_oauth_, oauth- shapes; whole repo | `0` | `== 0` | PASS |
| data_paths_ever_committed — all refs, names only | `0` | `== 0` | PASS |
| gitignore_missing_entries — track_b/data|artifacts|cache | `0` | `== 0` | PASS |
| gitignore_ineffective_or_bypassed — probe paths not ignored, or files force-added | `0` | `== 0` | PASS |
| sequence_runs_in_reports — runs of >= 30 aa; no allowlist | `0` | `== 0` | PASS |
| sequence_runs_outside_allowlist — allowlisted synthetic fixtures: 2 | `0` | `== 0` | PASS |
| dataset_sequences_in_tracked_files — exact match of 2 run(s) against the real corpus | `0` | `== 0` | PASS |
| readme_notice_problems — SEPIQ / COGNANO / not redistribute | `0` | `== 0` | PASS |
| track_a_files_changed_since_baseline — vs 6f5c149810c1 (pre-Track-B) | `0` | `== 0` | PASS |
| pre_commit_hook_installed — run `make hooks`; this gate re-runs the hook's rules regardless | `True` | `== True` | PASS |

## `g9_reproducibility` — Reproducibility & provenance

**Status:** PASS

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| seed — configs/pipeline.yaml | `20261129` | `-` | PASS |
| seed_in_rank_stability_list — seeds: [20261129, 7, 1337] | `True` | `== True` | PASS |
| global_rngs_seeded — by the runner before G0 | `{'python_random': True, 'numpy_global': True, 'torch': 'not in use'}` | `-` | PASS |
| pythonhashseed — reported only; no code path depends on str hashing | `unset` | `-` | PASS |
| lightgbm_deterministic_and_seeded — 4 fold fits, seed 20261129 | `True` | `== True` | PASS |
| torch_in_use — torch: not in use | `False` | `-` | PASS |
| environment_report — 9 packages; pins from requirements.txt | `environment.txt` | `-` | PASS |
| pinned_version_mismatches — installed != requirements.txt pin | `[]` | `== []` | PASS |
| raw_data_sha256 — AVIDa-hHER2.csv, hashed at load | `1c1a2b90967b08485a51e9fc0818dd8a0e05337db6286818d1478fddb306f792` | `-` | PASS |
| raw_sha256_matches.processed_metadata.raw_sha256 | `True` | `== True` | PASS |
| raw_sha256_matches.data_check.json | `True` | `== True` | PASS |
| raw_sha256_matches.CHECKSUMS.sha256 | `True` | `== True` | PASS |
| oof_max_abs_difference — LightGBM on cpu, seed 20261129, 15490 scored rows, rerun 28.0s | `0` | `<= 0` | PASS |
| rerun_auprc — first run 0.799975 | `0.8` | `-` | PASS |
| licence.provenance_recorded — gated repo, commit, file sizes and SHA-256 in reports/data_check.json | `True` | `== True` | PASS |
| licence.acknowledgement_present — SEPIQ/COGNANO acknowledgement and data-use notice in track_b/README.md | `True` | `== True` | PASS |
| licence.evaluation_endpoints_in_code — static scan of track_b/src and scripts for held-out target URLs (heuristic) | `0` | `== 0` | PASS |
| licence.non_allowlisted_hosts_in_code — allowed: huggingface.co | `0` | `== 0` | PASS |

