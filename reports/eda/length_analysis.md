# Length analysis

**Phase 1 EDA, Task 2.** Source:
`src/eda/phase1_distributions.py::task2_length_analysis`, run against
`data/raw/AVIDa-hHER2.csv` (read-only). Full numeric output:
`reports/eda/task2_length_analysis.json`. Figure:
`reports/eda/figures/length_distribution.png`.

## 1. Full distribution

| Statistic | Value |
|---|---|
| n | 1,843,875 |
| min | 100 |
| max | 199 |
| mean | 129.098 |
| median | 129.0 |
| std | 4.233 |

Reconciles exactly with `docs/data_inventory.md` §4 (length 100–199 aa, mean
129.1, median 129, std 4.2) and the merged sequence-quality audit
(`docs/research_log.md`, 2026-07-27 entry).

**Full percentile table** (not just min/max):

| p1 | p5 | p25 | p50 | p75 | p95 | p99 |
|---|---|---|---|---|---|---|
| 120 | 122 | 126 | 129 | 132 | 136 | 138 |

The distribution is tight and right-skewed: the central 90% of sequences
(p5–p95) span only 14 residues (122–136), but the extreme tails (below p1 or
above p99) reach all the way to 100 and 199 — a 99-residue range explained by
a vanishingly small number of sequences, investigated below.

## 2. The "canonical VHH window" (120–130 aa) is narrower than the natural spread

Per `README.md` §2.3, a canonical VHH is ~120–130 aa. Checked directly:

| Inside [120, 130] | Outside [120, 130] |
|---|---|
| 1,068,484 (57.9%) | 775,391 (42.1%) |

**This 42.1% "outside" figure should not be read as 42% of the corpus being
anomalous.** The p5–p95 range above (122–136) shows the natural spread of
ordinary VHH length variation is already wider than the commonly-cited
120–130 rule of thumb — most of the "outside" mass is sequences a few
residues past 130 (e.g., 131–136 aa), which is normal CDR-length variation,
not a length outlier. The real question is the extreme tails, next.

## 3. Tail investigation

| Tail | Threshold | n | % of corpus |
|---|---|---|---|
| Short | ≤105 aa | 706 | 0.0383% |
| Long | ≥195 aa | 10 | 0.00054% |
| Exact 100 (absolute min) | =100 | 152 | — |
| Exact 199 (absolute max) | =199 | 2 | — |

Both tails are minuscule relative to the corpus. Two follow-up checks,
run specifically for this task (aggregate characterization only — no raw
sequence text is persisted to any committed file):

### Long tail (≥190 aa, n=10) — verdict: **not genuine long-CDR3 VHHs; flag/exclude, low-stakes either way**

All 10 sequences at or above 190 aa were pulled and characterized:

- **Label: 10/10 are `non-sig.`** — none are labeled binders or non-binders.
  Zero overlap with the Tier 1/Tier 2 supervision targets.
- **Cysteine count: mean 3.1, median 3.0** — at or slightly below the
  typical VHH count (~4, including the conserved framework disulfide plus
  an optional CDR-stabilizing extra disulfide per `README.md` §2.3). Not
  elevated, so this is not evidence of a tandem/duplicated-domain construct
  (which would show roughly double the cysteine count).
- **Motif scan: 10/10 contain the 6×His tag** (`HHHHHH`) — but Task 1 §4
  established this tag is present in **100% of the entire 1,843,875-sequence
  corpus**, short and long alike, so this is not discriminating; it does not
  by itself indicate these 10 are unusual. No hits for FLAG, Myc, HA tags,
  or GS-linker motifs beyond the universal His-tag.
- **Net finding:** the extra ~60–70 residues in these 10 sequences (190–199
  aa vs. the 129 aa median, which already includes the ~19-residue universal
  N-/C-terminal tag from Task 1 §4) are **not explained by any known
  tag/fusion motif**. That length is too large to be an unusually long CDR3
  alone (VHH CDR3 tops out around 24 aa per `README.md` §2.3) — the
  remaining ~40–50 unaccounted residues most plausibly indicate a tandem or
  duplicated-domain construct, a sequencing read-through/concatenation
  artifact, or a genuinely atypical construct that ANARCI numbering would
  either place cleanly (real long-CDR3) or fail to number at all
  (structural evidence of a non-standard construct). This can't be resolved
  without ANARCI, which is out of scope this session.

### Short tail (≤105 aa, n=706) — verdict: negligible overlap with labeled data, some possibly truncated

- **Label: 703/706 `non-sig.`, 1 `noise`, 2 `Not`, 0 `Yes`.** Effectively
  zero overlap with the Tier 1/Tier 2 supervision targets (2 non-binders
  out of 12,051 non-binders total).
- **Cysteine count: mean 2.0, median 2.0** — below the typical ~4, consistent
  with a shorter, possibly truncated or partial VHH core rather than a
  distinct construct type.
- **Universal tag check:** all 706 still carry the `MA...` N-terminal and
  `...HHHHHH` C-terminal tags found corpus-wide in Task 1 §4, so shortness
  comes from a shorter VHH core, not a missing tag.

## 4. Recommendation for Phase 1 clustering (ANARCI)

**Flag, don't hard-filter, going into ANARCI — for two independent reasons:**

1. **Stakes are low either way.** Both tails combined are 716 sequences
   (0.039% of the corpus) with essentially zero overlap with the labeled
   binder/non-binder subsets that Tier 1/Tier 2 modeling actually trains on
   (2 of 19,367 labeled clones fall in either tail). Whatever is decided
   here has negligible effect on supervised-label coverage.
2. **A pre-ANARCI hard filter risks discarding real information cheaply
   available from ANARCI itself.** ANARCI numbering will either (a) number
   the long-tail sequences cleanly with an unusually long CDR3 — a genuine,
   interesting VHH — or (b) fail to number them / number them with obvious
   gaps or a duplicated domain — direct structural evidence they are
   artifacts. That diagnosis is strictly better evidence than the aggregate
   motif scan run here, and ANARCI has to run over the corpus for clustering
   anyway, so it costs nothing extra to let it adjudicate.

Concretely: run ANARCI over the full corpus as planned; treat
**ANARCI numbering failure, or a domain-duplication signature in the
alignment**, as the exclusion criterion for the clustering/embedding
pipeline, rather than a raw length threshold decided here. If a length
pre-filter is wanted purely for ANARCI runtime, ≥190 aa is a safe, tiny
(10-sequence, entirely unlabeled) cut with no cost to labeled data.
