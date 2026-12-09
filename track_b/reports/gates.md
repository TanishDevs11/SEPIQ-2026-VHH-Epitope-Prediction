# Track B gate report

**Generated:** 2026-12-09 07:24:52 UTC  
**Data:** `REAL`

## Summary

| Gate | Name | Status | Time |
|---|---|---|---|
| `g0_spec` | Spec & access | **WARN** | 1.01s |
| `g1_schema` | Schema & integrity | **WARN** | 3.88s |
| `g2_labels` | Label consistency & leakage | **WARN** | 3.65s |
| `g3_splits` | Split integrity | **WARN** | 15.14s |
| `g4_sanity` | Sanity & null models | **PASS** | 17.14s |
| `g5_performance` | Performance | **PASS** | 48.38s |
| `g6_calibration` | Calibration & robustness | **WARN** | 60.38s |

## `g0_spec` — Spec & access

**Status:** WARN

- **TASK MISMATCH.** SPEC.md records that the official Track B deliverable (atomic complex structures, CAPRI/DockQ) is NOT the task the released training corpus supports (sequence -> binder). This pipeline builds the latter as Tier-2 supervision. The G7 submission gate FAILS by construction so no file can claim otherwise. See SPEC.md section 1.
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

- Max train/validation similarity proxy on fold 1: 1.000 (median 0.547, p99 0.953) over 2,000 sampled validation sequences. Method: MinHash(128 perm) Jaccard on 5-mers. Read it with the caveat that k-mer Jaccard UNDER-reports true sequence identity, so a high value is strong evidence of a near-duplicate while a low value is weaker evidence of its absence. The absolute level is also inflated by the shared VHH framework, which every clone has in common regardless of relatedness -- compare the max against the median, not against 0.
- The proxy exceeds the 93% clustering threshold (1.000). Grouping guarantees no *cluster* spans folds, but two distinct clusters can still be similar; consider clustering at a lower identity for the split.
- **46.2% of validation rows have a TRAINING neighbour at >=93% true identity** (7,152 of 15,494; median nearest-neighbour identity 0.920, max 0.996). Zero shared clusters is still true -- and still not enough. USEARCH clusters greedily around centroids, so two sequences can each be under 93% identical to their own centroid while being far more than 93% identical to EACH OTHER, which puts near-duplicates in different clusters and therefore in different folds. Consequence: a large part of any score here is nearest-neighbour recall, not learned sequence determinants. Every metric downstream must be read with this caveat, and the fix is to re-cluster for the split (single-linkage at >=93%, or a lower identity threshold) rather than to relax this measurement.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| organizer_split_column — an organiser split would take priority over ours | `none found` | `-` | PASS |
| shared_clusters_across_folds — grouping must make this exactly 0 | `0` | `<= 0` | PASS |
| shared_sequences_across_folds | `0` | `<= 0` | PASS |
| n_splits | `5` | `-` | PASS |
| n_clusters | `12521` | `-` | PASS |
| n_singleton_groups — unclustered rows given their own group id; never dropped | `0` | `-` | PASS |
| n_rows | `19367` | `-` | PASS |
| global_positive_rate | `0.3778` | `-` | PASS |
| max_fold_positive_rate_deviation — absolute deviation from the global positive rate | `0.000148` | `<= 0.02` | PASS |
| folds_missing_a_class — a fold with one class cannot be scored | `[]` | `== []` | PASS |
| fold_sizes | `{...}` | `-` | PASS |
| holdout_fold — frozen; excluded from CV so it stays a hold-out | `0` | `-` | PASS |
| min_positives_per_fold — fewer than ~10 makes a fold's AUPRC very noisy | `1463` | `>= 10` | PASS |
| max_identity_proxy — MinHash(128 perm) Jaccard on 5-mers; a PROXY, not an alignment | `1` | `<= 0.93` | WARN |
| identity_proxy_p99 | `0.9532` | `-` | PASS |
| identity_proxy_median | `0.5469` | `-` | PASS |
| fraction_validation_rows_with_near_identical_training_neighbour — true identity >= 0.93, exact (not the proxy) | `0.4616` | `<= 0.05` | WARN |
| nearest_neighbour_identity_median | `0.92` | `-` | PASS |
| nearest_neighbour_identity_max | `0.9962` | `-` | PASS |

## `g4_sanity` — Sanity & null models

**Status:** PASS

- Shuffled-label control passed: AUROC 0.4987 +/- 0.0063 over 5 permutations, i.e. indistinguishable from chance. The pipeline is not leaking through its plumbing.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| n_features | `8651` | `-` | PASS |
| feature_blocks | `{...}` | `-` | PASS |
| features_deterministic — sha256 7344dac87fb7... | `True` | `== True` | PASS |
| majority_auprc | `0.3777` | `-` | PASS |
| majority_auroc | `0.4999` | `-` | PASS |
| length_only_auprc | `0.3815` | `-` | PASS |
| length_only_auroc | `0.5276` | `-` | PASS |
| logistic_aac_auprc | `0.6366` | `-` | PASS |
| logistic_aac_auroc | `0.7554` | `-` | PASS |
| constant_predictor_auroc_is_chance — metric plumbing check: a constant vector must score exactly 0.5 | `0.5` | `== 0.5` | PASS |
| majority_oof_auroc_near_chance — deviates from 0.5 only because per-fold training prevalences differ | `0.000103` | `<= 0.02` | PASS |
| majority_auprc_equals_prevalence — AUPRC floor is the prevalence (0.3778) | `5.246e-05` | `<= 0.01` | PASS |
| strongest_baseline — this is the floor G5 must beat by its configured margin | `logistic_aac (AUPRC 0.6366)` | `-` | PASS |
| shuffled_label_mean_auroc — mean over 5 permutations; std 0.0063 | `0.4987` | `0.5 +/- 0.0200 0.5` | PASS |
| shuffled_label_detection_limit — max(configured 0.02, 2 x SE 0.0056); leakage smaller than this is below the test's power here | `0.02` | `-` | PASS |
| shuffled_label_per_repeat | `[0.49809819175137027, 0.4894098251127819, 0.5006323482353583, 0.4965685425547438, 0.5088545469762362]` | `-` | PASS |
| g4_runtime_seconds — budget applies to MOCK only; real data is expected to be slower | `17.13` | `-` | PASS |

## `g5_performance` — Performance

**Status:** PASS

- Primary metric is **auprc**, chosen as a DEFAULT, not sourced from the challenge: pipeline.yaml default; the official Track B metric (DockQ) is structural and has no counterpart for a per-sequence classifier (SPEC.md section 2). It is an internal model-selection metric only, and no leaderboard position follows from it.
- [REAL] LightGBM auprc=0.9661 (95% CI [0.9570, 0.9730], cluster bootstrap, B=1000), fold std 0.0041, vs logistic_aac 0.6366 -> margin +0.3295 (required +0.0200). Prevalence 0.3778, so the AUPRC floor is 0.3778 and this is 2.56x it.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| primary_metric — pipeline.yaml default; the official Track B metric (DockQ) is structural and has no counterpart for a per-sequence classifier (SPEC.md section 2) | `auprc` | `-` | PASS |
| model_auprc — prevalence 0.3778 | `0.9661` | `-` | PASS |
| baseline_auprc — strongest: logistic_aac | `0.6366` | `-` | PASS |
| margin_over_strongest_baseline — model minus logistic_aac | `0.3295` | `>= 0.02` | PASS |
| fold_std — auprc standard deviation across folds | `0.004126` | `<= 0.08` | PASS |
| oof_auroc | `0.968` | `-` | PASS |
| oof_auprc | `0.9661` | `-` | PASS |
| oof_mcc | `0.8753` | `-` | PASS |
| oof_f1 | `0.9195` | `-` | PASS |
| oof_balanced_accuracy | `0.9304` | `-` | PASS |
| oof_f1_threshold — chosen on the pooled OOF vector, not inside a fold | `0.2199` | `-` | PASS |
| auprc_lift_over_prevalence — AUPRC / prevalence; 1.0 means no better than random | `2.557` | `-` | PASS |
| enrichment_at_1pct — fold enrichment of binders in the top 1% -- the number a wet lab cares about | `2.647` | `-` | PASS |
| auprc_ci95 — cluster bootstrap: whole clusters resampled, since rows within a 93%-identity cluster are not independent | `[0.957, 0.973]` | `-` | PASS |
| ci_clears_baseline — the bootstrap CI excludes the baseline score | `True` | `== True` | PASS |
| per_fold_auprc | `[0.9681, 0.9595, 0.9705, 0.9654]` | `-` | PASS |
| n_scored_rows | `15494` | `-` | PASS |
| cv_seconds | `33.4` | `-` | PASS |

## `g6_calibration` — Calibration & robustness

**Status:** WARN

- Calibration: isotonic: ECE 0.0472 -> 0.0035 (improved), Brier 0.0544 -> 0.0490, AUROC 0.9680 -> 0.9670 (ranking must be unchanged)
- Performance drops 60.1% (in AUPRC lift) on stratum mother_library=neither relative to the pooled result. Check whether that stratum is a group the model cannot generalise to -- a collapse on singleton clusters in particular would mean the model recognises families it has already seen rather than learning sequence determinants.
- Rank stability over seeds [20261129, 7, 1337]: Spearman 0.9782 (min pairwise), top-1% overlap 70.13%, AUPRC {20261129: 0.9661, 7: 0.9667, 1337: 0.9662}.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| calibration_method | `isotonic` | `-` | PASS |
| ece_before | `0.04721` | `-` | PASS |
| ece_after — cross-fitted: no prediction scored by a calibrator that saw it | `0.003517` | `<= 0.1` | PASS |
| calibration_improved_ece — 0.0472 -> 0.0035 | `True` | `== True` | PASS |
| max_within_fold_auroc_shift — a monotone map must not reorder WITHIN a fold | `0.000568` | `<= 0.01` | PASS |
| pooled_auroc_shift_from_calibration — expected and benign: cross-fitting uses a different map per fold, so rank clones on uncalibrated scores | `0.0009458` | `-` | PASS |
| max_relative_auprc_lift_drop — worst stratum: mother_library=neither; measured in lift over each stratum's own prevalence | `0.6014` | `<= 0.15` | WARN |
| n_strata_scored | `9` | `-` | PASS |
| min_rank_spearman_across_seeds — over seeds [20261129, 7, 1337]; pairwise minimum | `0.9782` | `>= 0.9` | PASS |
| seed_auprc_values | `{20261129: 0.9661, 7: 0.9667, 1337: 0.9662}` | `-` | PASS |
| top1pct_overlap_across_seeds — fraction of the top 1% of clones shared between seeds -- the set a wet lab would actually pick | `0.7013` | `-` | PASS |

