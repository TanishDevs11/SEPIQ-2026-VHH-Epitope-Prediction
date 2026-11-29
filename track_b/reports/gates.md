# Track B gate report

**Generated:** 2026-11-29 12:30:36 UTC  
**Data:** `MOCK`

> **Every number in this report is from SYNTHETIC data.** The mock corpus
> has a planted sequence signal and is a pipeline smoke test only. None of
> these values is evidence about the real SEPIQ task.

## Summary

| Gate | Name | Status | Time |
|---|---|---|---|
| `g0_spec` | Spec & access | **WARN** | 1.65s |
| `g1_schema` | Schema & integrity | **PASS** | 0.02s |

## `g0_spec` — Spec & access

**Status:** WARN

- **TASK MISMATCH.** SPEC.md records that the official Track B deliverable (atomic complex structures, CAPRI/DockQ) is NOT the task the released training corpus supports (sequence -> binder). This pipeline builds the latter as Tier-2 supervision. The G7 submission gate FAILS by construction so no file can claim otherwise. See SPEC.md section 1.
- Track B's published submission window has CLOSED (CAPRI R66 human prediction end 2026-11-20 23:59). SPEC.md section 6 records an unconfirmed organiser extension as UNRESOLVED; confirm it from the email before relying on it.
- CAPRI registration is NOT CONFIRMED and CAPRI registration is closed. Recorded as-is, not assumed.

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| spec.task_definition — required for the pipeline to proceed | `FOUND` | `FOUND or FOUND_PARTIAL` | PASS |
| spec.evaluation_metric — required for the pipeline to proceed | `FOUND` | `FOUND or FOUND_PARTIAL` | PASS |
| spec.submission_format — required for the pipeline to proceed | `FOUND_PARTIAL` | `FOUND or FOUND_PARTIAL` | PASS |
| spec.task_mismatch — released corpus's task differs from the official deliverable | `True` | `-` | WARN |
| spec.track_b_deadline — informational; does not block the pipeline | `CLOSED` | `-` | WARN |
| spec.track_a_deadline — informational; does not block the pipeline | `CLOSED` | `-` | WARN |
| spec.deadline_extension — informational; does not block the pipeline | `UNRESOLVED` | `-` | WARN |
| hf_token_present — read from $HF_TOKEN or the huggingface-cli cache; value never logged | `False` | `-` | WARN |
| hf_files_listable — listed; dataset is gated, so approval still governs download | `True` | `-` | PASS |
| hf_n_files | `5` | `-` | PASS |

## `g1_schema` — Schema & integrity

**Status:** PASS

| Measurement | Value | Threshold | Status |
|---|---|---|---|
| n_rows | `5432` | `-` | PASS |
| n_columns | `17` | `-` | PASS |
| missing_required_columns — fix configs/schema.yaml if the real headers differ | `[]` | `== []` | PASS |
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

