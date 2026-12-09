# Track B gate report

**Generated:** 2026-12-09 09:46:55 UTC  
**Data:** `MOCK`

> **Every number in this report is from SYNTHETIC data.** The mock corpus
> has a planted sequence signal and is a pipeline smoke test only. None of
> these values is evidence about the real SEPIQ task.

## Summary

| Gate | Name | Status | Time |
|---|---|---|---|
| `g0_spec` | Spec & access | **WARN** | 0.99s |
| `g1_schema` | Schema & integrity | **PASS** | 0.02s |
| `g2_labels` | Label consistency & leakage | **WARN** | 0.40s |
| `g3_splits` | Split integrity | **PASS** | 3.75s |
| `g4_sanity` | Sanity & null models | **PASS** | 2.46s |
| `g5_performance` | Performance | **PASS** | 6.98s |
| `g6_calibration` | Calibration & robustness | **WARN** | 9.54s |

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

**Status:** PASS

- 7 column(s) are spelled differently in the files than on the dataset card: 'Background IE-score' -> 'background_IE_score', 'Binary Label' -> 'binary_label', 'Cluster size' -> 'Cluster_size', 'Label' -> 'label', 'Sequence' -> 'sequence', 'Target IE-score' -> 'target_IE_score', 'Total' -> 'total'. The real header wins; the card's spelling is kept in configs/schema.yaml:card_aliases for the documentation trail. Code reaches columns only through schema.column(<logical name>).

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| n_rows | `5432` | `-` | PASS |
| n_columns | `17` | `-` | PASS |
| missing_required_columns — fix configs/schema.yaml if the real headers differ | `[]` | `== []` | PASS |
| n_columns_renamed_from_card — card display name differs from the real CSV header | `7` | `-` | PASS |
| n_empty_sequences | `0` | `<= 0` | PASS |
| fraction_non_canonical_sequences — rows are quarantined, never silently dropped | `0` | `<= 0.01` | PASS |
| fraction_length_outliers — outside 90-160 aa | `0` | `<= 0.02` | PASS |
| sequence_length_min | `103` | `-` | PASS |
| sequence_length_max | `121` | `-` | PASS |
| sequence_length_median | `112` | `-` | PASS |
| n_duplicate_sequences — the card calls the corpus 'unique VHH sequences' | `0` | `== 0` | PASS |
| n_duplicate_onu_ids | `0` | `<= 0` | PASS |
| n_clusters | `2500` | `-` | PASS |
| n_cluster_size_mismatches — 'Cluster size' vs. counted members in this table | `0` | `<= 0` | PASS |
| label_counts | `{'non-sig.': 2526, 'Not': 2173, 'noise': 543, 'Yes': 190}` | `-` | PASS |
| unexpected_label_values — label vocabulary from the card | `[]` | `== []` | PASS |
| n_label_binder — 3.50% of rows | `190` | `-` | PASS |
| n_label_non_binder — 40.00% of rows | `2173` | `-` | PASS |
| n_label_noise — 10.00% of rows | `543` | `-` | PASS |
| n_label_non_significant — 46.50% of rows | `2526` | `-` | PASS |
| background_ie_min_max — -500 is the documented substitute for negative infinity | `[-500.0, 6.2395]` | `-` | PASS |
| n_background_ie_non_numeric — non-numeric or missing IE-score; G2 reports these unresolvable | `0` | `== 0` | PASS |
| target_ie_min_max — -500 is the documented substitute for negative infinity | `[-9.2122, 10.0139]` | `-` | PASS |
| n_target_ie_non_numeric — non-numeric or missing IE-score; G2 reports these unresolvable | `0` | `== 0` | PASS |

## `g2_labels` — Label consistency & leakage

**Status:** WARN

- Label is reproducible from the IE-scores at 100.0000% agreement. This CONFIRMS the leakage hypothesis: 'Background IE-score' and 'Target IE-score' are the target in disguise and must never be model features. Enforcement: configs/schema.yaml:forbidden_features + features/matrix.py.
- Read count alone reaches AUROC 0.847 on this corpus (vs 0.745 for sequence-derived features). That is expected -- the label comes from enrichment -- and is exactly why 'Total', the sublibrary counts and '#ONU ID' (which is ordered by descending read count) are forbidden as features. This is a WARN, not a FAIL: the fact is informational, the enforcement is what matters.
- Training policy: Yes/Not only. 56.5% of rows are excluded (543 noise + 2,526 non-sig.). The card assigns 'Binary Label' to Yes/Not only and calls the rest 'pending', so treating them as negatives would be a modelling assumption dressed as a data fact. The soft-negative experiment exists behind training.include_non_sig_as_soft_negatives and is off by default. noise rows are never included: they are clones enriched in the negative controls, i.e. assay artifacts.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| label_agreement_rate — FAIL below 0.99; re-derived from the two IE-scores | `1` | `>= 0.999` | PASS |
| n_comparable_rows | `5432` | `-` | PASS |
| n_unresolvable_labels — a missing IE-score makes the rules unevaluable | `0` | `== 0` | PASS |
| n_binary_label_violations — must be non-null exactly where Label is Yes or Not | `0` | `== 0` | PASS |
| forbidden_features_blocked — a deliberately injected forbidden column must be refused | `True` | `== True` | PASS |
| n_forbidden_names_in_feature_matrix — features are built from Sequence alone | `0` | `== 0` | PASS |
| n_forbidden_columns_detected | `45` | `-` | PASS |
| total_only_auroc — informational: read count must stay forbidden either way | `0.8472` | `<= 0.6` | WARN |
| sequence_only_auroc | `0.7453` | `-` | PASS |
| supervised_positive_rate — Yes / (Yes + Not) -- the prevalence every AUPRC must be read against | `0.08041` | `-` | PASS |
| fraction_excluded_from_training — noise + non-sig., excluded by default | `0.565` | `-` | PASS |
| n_supervised_rows — Yes + Not; too few makes grouped CV meaningless | `2363` | `>= 100` | PASS |

## `g3_splits` — Split integrity

**Status:** PASS

- 1,039 of 1,570 linkage groups hold a single row: that row has no neighbour at or above 93% identity anywhere in the labelled corpus. These are the rows a model must genuinely generalise to, not recall.
- Max train/validation similarity proxy on fold 1: 0.812 (median 0.586, p99 0.781) over 474 sampled validation sequences. Method: MinHash(128 perm) Jaccard on 5-mers. Read it with the caveat that k-mer Jaccard UNDER-reports true sequence identity, so a high value is strong evidence of a near-duplicate while a low value is weaker evidence of its absence. The absolute level is also inflated by the shared VHH framework, which every clone has in common regardless of relatedness -- compare the max against the median, not against 0.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| organizer_split_column — an organiser split would take priority over ours | `none found` | `-` | PASS |
| grouping — linkage is leak-free by construction; released_cluster is not | `linkage` | `== linkage` | PASS |
| shared_clusters_across_folds — grouping must make this exactly 0 | `0` | `<= 0` | PASS |
| shared_sequences_across_folds | `0` | `<= 0` | PASS |
| n_splits | `5` | `-` | PASS |
| n_clusters | `1570` | `-` | PASS |
| largest_group_fraction_of_rows — a group larger than one fold cannot be placed; single linkage chaining is how this breaks | `0.002539` | `<= 0.2` | PASS |
| n_singleton_groups — unclustered rows given their own group id; never dropped | `1039` | `-` | PASS |
| n_rows | `2363` | `-` | PASS |
| global_positive_rate | `0.08041` | `-` | PASS |
| max_fold_positive_rate_deviation — absolute deviation from the global positive rate | `0.0002375` | `<= 0.02` | PASS |
| folds_missing_a_class — a fold with one class cannot be scored | `[]` | `== []` | PASS |
| fold_sizes | `{...}` | `-` | PASS |
| holdout_fold — frozen; excluded from CV so it stays a hold-out | `0` | `-` | PASS |
| min_positives_per_fold — fewer than ~10 makes a fold's AUPRC very noisy | `38` | `>= 10` | PASS |
| max_identity_proxy — MinHash(128 perm) Jaccard on 5-mers; a PROXY, not an alignment | `0.8125` | `<= 0.93` | PASS |
| identity_proxy_p99 | `0.7812` | `-` | PASS |
| identity_proxy_median | `0.5859` | `-` | PASS |
| fraction_validation_rows_with_near_identical_training_neighbour — true identity >= 0.93, exact (not the proxy) | `0` | `<= 0.05` | PASS |
| nearest_neighbour_identity_median | `0.8279` | `-` | PASS |
| nearest_neighbour_identity_max | `0.891` | `-` | PASS |

## `g4_sanity` — Sanity & null models

**Status:** PASS

- Shuffled-label control passed: AUROC 0.5030 +/- 0.0193 over 5 permutations, i.e. indistinguishable from chance. The pipeline is not leaking through its plumbing.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| n_features | `8651` | `-` | PASS |
| feature_blocks | `{...}` | `-` | PASS |
| features_deterministic — sha256 c7a6b72d551f... | `True` | `== True` | PASS |
| majority_auprc | `0.0803` | `-` | PASS |
| majority_auroc | `0.4995` | `-` | PASS |
| length_only_auprc | `0.1597` | `-` | PASS |
| length_only_auroc | `0.7401` | `-` | PASS |
| logistic_aac_auprc | `0.1431` | `-` | PASS |
| logistic_aac_auroc | `0.6499` | `-` | PASS |
| constant_predictor_auroc_is_chance — metric plumbing check: a constant vector must score exactly 0.5 | `0.5` | `== 0.5` | PASS |
| majority_oof_auroc_near_chance — deviates from 0.5 only because per-fold training prevalences differ | `0.0005032` | `<= 0.02` | PASS |
| majority_auprc_equals_prevalence — AUPRC floor is the prevalence (0.0804) | `8.482e-05` | `<= 0.01` | PASS |
| strongest_baseline — this is the floor G5 must beat by its configured margin | `length_only (AUPRC 0.1597)` | `-` | PASS |
| shuffled_label_mean_auroc — mean over 5 permutations; std 0.0193 | `0.503` | `0.5 +/- 0.0200 0.5` | PASS |
| shuffled_label_detection_limit — max(configured 0.02, 2 x SE 0.0173); leakage smaller than this is below the test's power here | `0.02` | `-` | PASS |
| shuffled_label_per_repeat | `[0.4898683108776738, 0.5007497906675802, 0.4884272335364947, 0.4953769559032717, 0.540644743853239]` | `-` | PASS |
| g4_runtime_seconds — budget applies to MOCK only; real data is expected to be slower | `2.462` | `<= 300` | PASS |

## `g5_performance` — Performance

**Status:** PASS

- Primary metric is **auprc**, chosen as a DEFAULT, not sourced from the challenge: pipeline.yaml default; the official Track B metric (DockQ) is structural and has no counterpart for a per-sequence classifier (SPEC.md section 2). It is an internal model-selection metric only, and no leaderboard position follows from it.
- [MOCK] LightGBM auprc=0.3159 (95% CI [0.2586, 0.3857], cluster bootstrap, B=1000), fold std 0.0317, vs length_only 0.1597 -> margin +0.1562 (required +0.0200). Prevalence 0.0804, so the AUPRC floor is 0.0804 and this is 3.93x it.
- These are MOCK numbers from a synthetic corpus with a planted signal. They demonstrate the pipeline runs end to end. They are NOT evidence about VHH binding, and must never be quoted as a result.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| primary_metric — pipeline.yaml default; the official Track B metric (DockQ) is structural and has no counterpart for a per-sequence classifier (SPEC.md section 2) | `auprc` | `-` | PASS |
| model_auprc — prevalence 0.0804 | `0.3159` | `-` | PASS |
| baseline_auprc — strongest: length_only | `0.1597` | `-` | PASS |
| margin_over_strongest_baseline — model minus length_only | `0.1562` | `>= 0.02` | PASS |
| fold_std — auprc standard deviation across folds | `0.03174` | `<= 0.08` | PASS |
| oof_auroc | `0.8508` | `-` | PASS |
| oof_auprc | `0.3159` | `-` | PASS |
| oof_mcc | `0.4076` | `-` | PASS |
| oof_f1 | `0.4412` | `-` | PASS |
| oof_balanced_accuracy | `0.7824` | `-` | PASS |
| oof_f1_threshold — chosen on the pooled OOF vector, not inside a fold | `0.05732` | `-` | PASS |
| auprc_lift_over_prevalence — AUPRC / prevalence; 1.0 means no better than random | `3.93` | `-` | PASS |
| enrichment_at_1pct — fold enrichment of binders in the top 1% -- the number a wet lab cares about | `4.583` | `-` | PASS |
| auprc_ci95 — cluster bootstrap: whole clusters resampled, since rows within a 93%-identity cluster are not independent | `[0.2586, 0.3857]` | `-` | PASS |
| ci_clears_baseline — the bootstrap CI excludes the baseline score | `True` | `== True` | PASS |
| per_fold_auprc | `[0.3406, 0.2734, 0.3413, 0.3547]` | `-` | PASS |
| n_scored_rows | `1891` | `-` | PASS |
| cv_seconds | `4.8` | `-` | PASS |

## `g6_calibration` — Calibration & robustness

**Status:** WARN

- Calibration: sigmoid: ECE 0.0450 -> 0.0398 (improved), Brier 0.0699 -> 0.0680, AUROC 0.8508 -> 0.8033 (ranking must be unchanged)
- Pooled AUROC moved 0.0474 under calibration while the worst within-fold shift was 0.0000. That is the expected consequence of cross-fitting (one monotone map per fold, pooled together), not a broken calibrator. Practical consequence: rank clones on the UNCALIBRATED scores and use calibrated values only where a probability is needed.
- Performance drops 48.2% (in AUPRC lift) on stratum sequence_length=long relative to the pooled result. Check whether that stratum is a group the model cannot generalise to -- a collapse on singleton clusters in particular would mean the model recognises families it has already seen rather than learning sequence determinants.
- Rank stability over seeds [20261129, 7, 1337]: Spearman 0.9624 (min pairwise), top-1% overlap 72.22%, AUPRC {20261129: 0.3159, 7: 0.3042, 1337: 0.3019}.
- MOCK data: these calibration and robustness numbers describe a synthetic corpus and are a pipeline check only.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| calibration_method | `sigmoid` | `-` | PASS |
| ece_before | `0.04496` | `-` | PASS |
| ece_after — cross-fitted: no prediction scored by a calibrator that saw it | `0.03979` | `<= 0.1` | PASS |
| calibration_improved_ece — 0.0450 -> 0.0398 | `True` | `== True` | PASS |
| max_within_fold_auroc_shift — a monotone map must not reorder WITHIN a fold | `0` | `<= 0.01` | PASS |
| pooled_auroc_shift_from_calibration — expected and benign: cross-fitting uses a different map per fold, so rank clones on uncalibrated scores | `0.04743` | `-` | PASS |
| max_relative_auprc_lift_drop — worst stratum: sequence_length=long; measured in lift over each stratum's own prevalence | `0.4817` | `<= 0.15` | WARN |
| n_strata_scored | `7` | `-` | PASS |
| min_rank_spearman_across_seeds — over seeds [20261129, 7, 1337]; pairwise minimum | `0.9624` | `>= 0.9` | PASS |
| seed_auprc_values | `{20261129: 0.3159, 7: 0.3042, 1337: 0.3019}` | `-` | PASS |
| top1pct_overlap_across_seeds — fraction of the top 1% of clones shared between seeds -- the set a wet lab would actually pick | `0.7222` | `-` | PASS |

