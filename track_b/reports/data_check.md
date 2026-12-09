# Track B — raw data check

Checked 2026-12-09T06:54:57+00:00 against `sepiq-2026/SEPIQ-2026-training-data-Track-B` @ `505d7b7cbfe11a730fd039fac3a1513a3ba9ec16`. Aggregate statistics only; no sequences or row-level values are recorded here.

**Status:** `PRESENT_COMPLETE` · **Schema:** `MISMATCH`

## Files

| File | Local bytes | Remote bytes | Size match | SHA-256 (first 16) |
|---|---:|---:|:---:|---|
| `.gitattributes` | 2,617 | 2,617 | yes | `ee1ea5d64f87a0b3` |
| `AVIDa-hHER2.csv` | 499,335,870 | 499,335,870 | yes | `1c1a2b90967b0848` |
| `LICENSE` | 0 | 0 | yes | `e3b0c44298fc1c14` |
| `NGS_read_count_table.csv` | 126,170,849 | 126,170,849 | yes | `f2215da801c98776` |
| `README.md` | 17,286 | 17,286 | yes | `f54c8603b0a3bfaf` |

Total 5 files, 596.5 MB. Full hashes: `track_b/data/raw/CHECKSUMS.sha256` (gitignored).

## Main table: `AVIDa-hHER2.csv` (CSV)

- Rows: **1,843,875** (expected ~1,843,875; deviation 0.0000%)
- Columns: 36 (26 `Marin*` sublibrary columns)
- Null/empty `sequence`: 0
- Duplicate `sequence` values: 0
- Sequence length (aa): min 100, median 129.0, mean 129.10, max 199
- Distinct clusters (`Cluster`): 473,728 (excluding null); 104 rows have null `Cluster` / `#Cluster` / `Cluster_size`

### Schema vs. dataset card

The card documents display names; the CSV header uses different spellings. Exact-name comparison:

| Card name | Name in CSV | Exact match |
|---|---|:---:|
| `#ONU ID` | `#ONU ID` | yes |
| `Total` | `total` | no |
| `Sequence` | `sequence` | no |
| `Label` | `label` | no |
| `Binary Label` | `binary_label` | no |
| `Cluster` | `Cluster` | yes |
| `#Cluster` | `#Cluster` | yes |
| `Cluster size` | `Cluster_size` | no |
| `Background IE-score` | `background_IE_score` | no |
| `Target IE-score` | `target_IE_score` | no |

- Missing (exact): `Total`, `Sequence`, `Label`, `Binary Label`, `Cluster size`, `Background IE-score`, `Target IE-score`
- Missing after case/space/underscore normalisation: none
- Unexpected non-`Marin` columns: `total`, `background_IE_score`, `target_IE_score`, `label`, `binary_label`, `Cluster_size`, `sequence`

### Labels

`label`: `non-sig.` 1,823,762, `Not` 12,051, `Yes` 7,316, `noise` 746

`binary_label`: `null` 1,824,508, `0.0` 12,051, `1.0` 7,316

| label | binary_label | n |
|---|---|---:|
| Not | 0.0 | 12,051 |
| Yes | 1.0 | 7,316 |
| noise | None | 746 |
| non-sig. | None | 1,823,762 |

## Secondary table: `NGS_read_count_table.csv`

Not described in the task brief. 1,843,875 rows × 30 columns (`#ONU ID` + per-sublibrary read counts, including `Mother` libraries and a `Her2_Companion` group that the main table does not have).

## Action needed before running gates on real data

`configs/schema.yaml` maps columns to the card display names (`Sequence`, `Label`, `Binary Label`, ...), but the CSV uses `sequence`, `label`, `binary_label`, `total`, `Cluster_size`, `background_IE_score`, `target_IE_score`. Until that mapping is updated, G1 will fail on required columns.
