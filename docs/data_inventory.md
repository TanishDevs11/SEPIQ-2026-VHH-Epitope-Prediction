# Data inventory

**Generated:** 2026-07-25, from the SEPIQ 2026 training data release downloaded
this session. Source: HuggingFace dataset `sepiq-2026/SEPIQ-2026-training-data`
(gated, repo commit `9ab83abe5117affc345b659d5204acc65aedff14`). SHA-256 manifest
of every raw file: [`data/reference/raw_manifest.yaml`](../data/reference/raw_manifest.yaml).

This document reports what is **actually in the files**, not what the roadmap
guessed. Where the roadmap's assumptions (v3 plan, `docs/gates.md` predecessor)
turned out wrong, that is called out explicitly.

---

## 1. Files received

| File | Size | Format | SHA-256 (first 16 hex) |
|---|---|---|---|
| `AVIDa-hHER2.csv` | 499,335,870 bytes (~476 MiB / 499 MB) | CSV, comma-delimited, header row | `1c1a2b90967b0848...` |
| `README.md` | 16,434 bytes | Markdown + YAML frontmatter (HF dataset card) | `b51cd1f6b28ca9f3...` |
| `LICENSE` | 0 bytes | empty | `e3b0c44298fc1c14...` |

Full 64-char hashes are in `data/reference/raw_manifest.yaml`. `LICENSE` is
genuinely empty as shipped by the organizers — there is no separate legal text
file; the operative terms live in `README.md`'s YAML frontmatter and its "Data
use terms" section (see `docs/gates.md`, G9).

No structure files, no PDB/Cryo-EM data, no separate data dictionary file, and
no submission template were shipped with this release. `README.md` is the only
documentation, and it doubles as the data dictionary (summarized in full
below, since it is the closest thing to ground truth this project has).

**Size check (safety rule 2):** the CSV is 499.3 MB, under the 500 MB
chunking threshold but close enough that it was treated as large regardless.
All analysis in this document was produced with `polars.scan_csv` (lazy,
streaming aggregation) — the file was never materialized as a single
in-memory DataFrame.

---

## 2. Corpus size

- **Total rows: 1,843,875** — one row per unique VHH clone. This matches the
  README's stated figure exactly and matches `wc -l` minus the header line.
- **Columns: 36.**
- `#ONU ID` and `sequence` are each **100% unique** (1,843,875 distinct values
  in both) — one row per clone, one clone per sequence, no duplicate rows.

---

## 3. README / data-dictionary summary (STATED, from `data/raw/README.md`)

The dataset card explains its own methodology in detail; summarized here
because every downstream gate answer depends on it.

**IE-score.** "Interaction Effect" score. Method follows the published
AVIDa-hIL6 protocol: a chi-square test on the change in VHH clone
abundance before/after panning produces a p-value; the natural log of that
p-value is the score. Extremely small p-values that would compute to
`-inf` are clamped to **`-500`** ("for convenience" — this is a real,
legitimate extreme value, **not** a missing-data sentinel). Values for
*diluted* (non-enriched) clones are sign-flipped positive. **Lower
(more negative) = more likely to bind; higher (more positive) = less
likely.**

**Label-assignment algorithm** (applied to every row, deterministic, stated
in full in the README): compares `background_IE_score` and
`target_IE_score` against fixed thresholds (positive threshold 1.3,
negative threshold −1.3, adjusted negative threshold −3) to assign one of
four categories: `Yes` (binder), `Not` (non-binder), `noise`, or
`non-sig.` (non-significant). `binary_label` is only populated for `Yes`
(→1) and `Not` (→0); `noise` and `non-sig.` are left null ("treated as
pending").

**Sublibrary columns** (the `Marin-*` columns). `Marin` is the name of the
**single named alpaca** this entire release was derived from. Suffix `B`/`C`
= "Mother Library" (order of repeated immunostimulation). The hyphenated
segments encode: experiment cycle (`C1`/`C2`/`C3`), phase (`1st`/`2nd`), and
temperature (`4°C`/`37°C`).

**Target/control sublibrary groups**, verbatim from the README:

| Group | What it is |
|---|---|
| `NC1` | Protein G beads only, no HER2 — negative control |
| `NC2` | Anti-HA + Protein G + HER2, expected non-binding — negative control |
| `NC3_C1`/`NC3_C2` | BSA-coupled beads — HER2-free negative control, replicated |
| `Comparator_C1`/`Comparator_C2` | Alternative (non-HER2) comparator protein — negative control, replicated |
| `Her2`, `Her2_C1`, `Her2_C2` | HER2 coupled to beads, no antibody — the binder-selection condition |
| `Her2_Trastuzumab_C1/C2/C3` | Trastuzumab bound to Protein G beads + HER2, then panning |
| `Her2_Pertuzumab_C3` | Pertuzumab bound to Protein G beads + HER2, then panning |
| `Her2_RabMAb_C3` | Anti-HER2 rabbit monoclonal antibody bound to Protein G beads + HER2, then panning |

The README states explicitly: *"signals from VHH binders competing for
these epitopes may be reduced [in the antibody-blocked sublibraries] ...
However, competition data are available only for Mother Library B, so
competition cannot be determined for VHHs that show signals only in Mother
Library C."* This is the closest the documentation comes to defining
"competition" and it is a continuous, per-condition IE-score comparison —
**not** a binary competes/doesn't-compete column.

**Aggregated scores.** `background_IE_score` and `target_IE_score` are each
a statistical aggregate across the relevant group of sublibrary columns
(most-negative-wins if any negative, else largest-positive).

**Clustering.** USEARCH, 93% identity, clusters numbered in descending size
order (order not exact due to homology being continuous).

**Materials named** (for the antibody reagents, not the HER2 antigen
itself): Trastuzumab (Absolute Antibody, clone 4D5-8); Pertuzumab (Selleck
Chemicals, #A2008); anti-HER2 rabbit monoclonal (Cell Signaling, D8F12
clone). **No vendor/construct is named for the HER2 antigen reagent itself.**

---

## 4. Full column list

Every column, in file order. "Meaning" is **STATED** when it is drawn
directly from `README.md`'s data dictionary, **INFERRED** when I derived it
from column-name structure or values because the README doesn't spell it
out.

| # | Column | dtype | Null frac. | Cardinality | Category | Meaning | Source |
|---|---|---|---|---|---|---|---|
| 1 | `#ONU ID` | string | 0.0000 | 1,843,875 (100% unique) | identifier | VHH clone ID, assigned in descending order of total read count | STATED |
| 2 | `total` | int64 | 0.0000 | — (min 1, max 23,939, mean 2.89, median 1, std 44.8) | assay measurement | total NGS reads for this clone across all libraries | STATED |
| 3–28 | `Marin-*` (26 columns, see §3 groups) | float64 | 0.82–0.96 each (see below) | continuous | assay measurement | per-sublibrary IE-score | STATED |
| 29 | `background_IE_score` | float64 | 0.0000 | continuous (min −500, max 500, mean −0.159, median −0.345, std 0.829) | assay measurement (aggregate) | aggregated negative-control signal | STATED |
| 30 | `target_IE_score` | float64 | 0.0000 | continuous (min −500, max 500, mean −0.077, median 0.0, std 1.94) | assay measurement (aggregate) | aggregated HER2-target signal | STATED |
| 31 | `label` | string | 0.0000 | 4 (`non-sig.` 1,823,762; `Not` 12,051; `Yes` 7,316; `noise` 746) | **label** | binder-call category from the fixed-threshold algorithm | STATED |
| 32 | `binary_label` | float64 (1.0/0.0/null) | 0.9895 | 3 (null 1,824,508; 0.0 → 12,051; 1.0 → 7,316) | **label** | 1 = binder, 0 = non-binder, null = pending (noise/non-sig.) | STATED |
| 33 | `Cluster` | string | 0.0001 (104 rows) | 473,729 | metadata | cluster name, 93% identity (USEARCH) | STATED |
| 34 | `#Cluster` | float64 | 0.0001 (104 rows) | 473,729 | metadata | numeric part of `Cluster` | STATED |
| 35 | `Cluster_size` | float64 | 0.0001 (104 rows) | — (min 1, max 5,378; per-cluster median 1, per-row median 28) | metadata | members in this clone's cluster | STATED |
| 36 | `sequence` | string | 0.0000 | 1,843,875 (100% unique) | **sequence** | VHH amino-acid sequence, length 100–199 aa (mean 129.1, median 129, std 4.2) | STATED |

The 104 rows with null `Cluster`/`#Cluster`/`Cluster_size` are a genuine,
small data-quality gap (0.006% of rows) — cause not stated; plausibly
sequences USEARCH could not assign (e.g., ambiguous residues). Not
investigated further this session (out of scope: no clustering work).

### 4a. The 26 `Marin-*` sublibrary columns individually

| Column | Null frac. | Non-null count | Group |
|---|---|---|---|
| `Marin-NC1_37C-1st-B` | 0.9548 | 83,356 | NC1 |
| `Marin-NC2_37C-1st-B` | 0.9414 | 108,134 | NC2 |
| `Marin-NC2_4C-1st-B` | 0.9413 | 108,237 | NC2 |
| `Marin-NC3_C1_37C-2nd-B` | 0.8689 | 241,677 | NC3 |
| `Marin-NC3_C1_37C-2nd-C` | 0.8849 | 212,226 | NC3 |
| `Marin-NC3_C2_37C-2nd-B` | 0.8215 | 329,119 | NC3 |
| `Marin-NC3_C2_37C-2nd-C` | 0.8839 | 214,048 | NC3 |
| `Marin-Comparator_C1_37C-2nd-B` | 0.8328 | 308,215 | Comparator |
| `Marin-Comparator_C1_37C-2nd-C` | 0.8777 | 225,497 | Comparator |
| `Marin-Comparator_C2_37C-2nd-B` | 0.8301 | 313,241 | Comparator |
| `Marin-Comparator_C2_37C-2nd-C` | 0.8791 | 222,947 | Comparator |
| `Marin-Her2_37C-1st-B` | 0.9577 | 77,954 | Her2 (baseline) |
| `Marin-Her2_C1_37C-2nd-B` | 0.8880 | 206,544 | Her2 (baseline) |
| `Marin-Her2_C1_37C-2nd-C` | 0.9061 | 173,076 | Her2 (baseline) |
| `Marin-Her2_C2_37C-2nd-B` | 0.8716 | 236,717 | Her2 (baseline) |
| `Marin-Her2_C2_37C-2nd-C` | 0.9030 | 178,899 | Her2 (baseline) |
| `Marin-Her2_RabMAb_C3_37C-1st-B` | 0.9519 | 88,694 | **competition (RabMAb)** |
| `Marin-Her2_RabMAb_C3_4C-1st-B` | 0.9472 | 97,370 | **competition (RabMAb)** |
| `Marin-Her2_Pertuzumab_C3_37C-1st-B` | 0.9533 | 86,096 | **competition (Pertuzumab)** |
| `Marin-Her2_Pertuzumab_C3_4C-1st-B` | 0.9560 | 81,116 | **competition (Pertuzumab)** |
| `Marin-Her2_Trastuzumab_C1_37C-1st-B` | 0.9575 | 78,345 | **competition (Trastuzumab)** |
| `Marin-Her2_Trastuzumab_C1_4C-1st-B` | 0.9566 | 80,004 | **competition (Trastuzumab)** |
| `Marin-Her2_Trastuzumab_C2_37C-1st-B` | 0.9571 | 79,017 | **competition (Trastuzumab)** |
| `Marin-Her2_Trastuzumab_C2_4C-1st-B` | 0.9573 | 78,703 | **competition (Trastuzumab)** |
| `Marin-Her2_Trastuzumab_C3_37C-1st-B` | 0.9554 | 82,242 | **competition (Trastuzumab)** |
| `Marin-Her2_Trastuzumab_C3_4C-1st-B` | 0.9550 | 82,950 | **competition (Trastuzumab)** |

---

## 5. Column categorization (as requested)

- **Sequence:** `sequence` (1 column).
- **Identifier:** `#ONU ID` (1 column).
- **Labels:** `label`, `binary_label` (2 columns) — binder/non-binder calls.
- **Assay measurements:** `total`, the 26 `Marin-*` sublibrary IE-scores, `background_IE_score`, `target_IE_score` (29 columns).
  - Of these, **10 columns are the competition-relevant subset**: the antibody-blocked Trastuzumab (6), Pertuzumab (2), and RabMAb (2) conditions.
- **Metadata:** `Cluster`, `#Cluster`, `Cluster_size` (3 columns).
- **Cannot interpret / not fully specified:** none at the column level — the README's data dictionary is unusually complete. The one open ambiguity is *how* to turn the 10 competition columns into a discrete "competes with X" call (a threshold/differencing decision against the unblocked `Her2*` baseline), which the README explicitly does not resolve. That is Phase 2 modeling work, out of scope this session.

---

## 6. Where this differs from the roadmap's assumptions

The v3 plan guessed at column names (`TRAS`, `PERT`, `IE score`) and a
binary/multi-label competition encoding. Reality:

1. **No `TRAS`/`PERT` columns exist.** Competition data is 10 continuous
   per-condition IE-score columns (Trastuzumab ×6, Pertuzumab ×2, RabMAb ×2),
   not a precomputed label.
2. **A third competitor exists that the roadmap never anticipated**: an
   anti-HER2 **rabbit monoclonal antibody (RabMAb, clone D8F12)**, tested
   under the same design as Trastuzumab/Pertuzumab. Its structural epitope
   is not in the roadmap's literature list (only 1N8Z/1S78 for
   trastuzumab/pertuzumab) and would need separate lookup if used for
   epitope localization.
3. **Every VHH is derived from a single named alpaca ("Marin")**, not a
   generic "immunized alpaca" cohort. G10 (host species) is answered
   precisely, and more narrowly than assumed — this is one animal's
   repertoire, not a multi-animal pool.
4. **The corpus is >99% unlabeled by binder status.** Only 19,367 of
   1,843,875 rows (1.05%) carry a `Yes`/`Not` binary label at all; the
   remaining 98.95% are `non-sig.` or `noise`. Tier 2 ("Large" binder
   supervision per the roadmap's own tier table) is far smaller in absolute
   terms than "1.84M binder-labeled sequences" might suggest — the 1.84M is
   the *unlabeled* Tier-3 corpus, and Tier 2 is ~19K, not 1.84M.
5. **Sublibrary raw values, not the aggregate columns, carry the
   antibody-specific competition signal.** `background_IE_score` and
   `target_IE_score` are aggregates across non-competition and
   competition-adjacent columns respectively and do not by themselves
   distinguish Trastuzumab- from Pertuzumab- from RabMAb-competition.

Full gate-by-gate consequences are in `docs/gates.md`; the go/no-go count is
in `docs/g3_verdict.md`.
