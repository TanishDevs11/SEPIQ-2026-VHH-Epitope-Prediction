# SEPIQ 2026 — discovered task specification (Gate G0 output)

**Compiled:** 2026-11-29. **Re-checked:** 2026-12-09 (CAPRI R66 + rules, the
HF Space and both of its Community threads re-read; sepiq.uk not re-read).
**Method:** direct reads of the pages listed in §8.
Every line below carries a source URL or the literal value `UNKNOWN`. Nothing
here is inferred from the repository's prior assumptions, and nothing is
guessed. Where two official pages disagree, both are recorded (§7).

> **Maintenance rule.** When you learn a fact that is `UNKNOWN` here — from an
> organiser email, the CAPRI team, or a page update — fill it in **with its
> source** and set the matching `status:` field. `scripts/run_gates.py` reads
> this file; G0 and G7 change behaviour based on it. Do not delete an
> `UNKNOWN` without adding a source.

---

## 0. Headline findings (read these three)

1. **The Track B deliverable is atomic complex structures, not sequence
   classification.** SEPIQ Track B is the CAPRI arm of the challenge:
   "participants should submit predicted complex atomic structures"
   (sepiq.uk/guideline). The dataset in this folder's name
   (`SEPIQ-2026-training-data-Track-B`) is *training data*; the released
   columns support a sequence → binder classifier and nothing residue- or
   atom-level. **The two are not the same task.**
2. **Both submission windows have already closed.** Track A closed
   **31 Oct 2026**. CAPRI Round 66's human prediction deadline was
   **20 Nov 2026 23:59**, and its scoring round ended **27 Nov 2026 23:59**.
   Today is **29 Nov 2026**. CAPRI Round 66 reads "This round is Closed" and
   "Registration is closed".
3. **The "1-2 month extension" is resolved, and it is not a live window.**
   The root README recorded an organiser email that "moved the submission
   deadline out 1-2 months". That postponement is now confirmed from a public
   page — but it was about **Track A**, and it had **already been applied**.
   On 2026-08-28 an organiser wrote in the Space's Community tab that "The
   submission deadline for Track A is expected to be postponed by one to two
   months"; on 2026-10-17 the same organiser gave the resulting date, "The
   deadline of Track A is 31 October 2026 at 23:59 UTC". The 31 Oct date *is*
   the extension, roughly 1.5 months after the 15 Sep date being complained
   about. No extension of any kind has been published for Track B.
   `status: FOUND` (§6).

---

## 1. Task definition

### Track B — the actual deliverable

| Field | Value | Source |
|---|---|---|
| Task | Predict antigen–VHH **complex atomic structures** from antigen and VHH sequences | sepiq.uk/guideline |
| Exact wording | "participants should submit predicted complex atomic structures. Please wait for a future announcement from CAPRI for a more detailed explanation." | sepiq.uk/guideline |
| Governing body | CAPRI Round 66, "co-organised with SEPIQ 2026" | CAPRI round 66 |
| CAPRI targets | Three: **381, 382, 383** — "three targets corresponding to three different nanobodies binding to the same protein" | CAPRI round 66 |
| Output per target | Up to 100 atomic models of the complex | CAPRI rules |
| Status | `FOUND` | — |

The CAPRI pages never name HER2; the SEPIQ pages never name targets 381–383.
The link between them is the CAPRI announcement's own statement that the round
is co-organised with SEPIQ 2026, plus the matching "three nanobodies, one
protein" shape. That inference is recorded as an inference, not a fact.

### Track A — for contrast (already built, `../src/`, do not modify)

| Field | Value | Source |
|---|---|---|
| Task | Per-residue epitope **and** paratope probability from sequence | sepiq.uk/guideline |
| Output | "a per-residue epitope/paratope probability vector", values 0–1 | sepiq.uk/guideline |
| Chains | chain A = antigen (HER2), chain B = VHH | sepiq.uk/guideline |
| Omitted residues | treated as prediction 0 | sepiq.uk/guideline |
| Structure methods | allowed: "It is perfectly acceptable to predict epitopes/paratopes based on three-dimensional structure prediction" | sepiq.uk/guideline |

### What THIS folder builds, and why that is not a substitution

A **sequence → binder/non-binder classifier** on the released AVIDa-hHER2
corpus. Justification, stated plainly so no later reader mistakes it for a
Track B entry:

- The released table's only inference-time-available column is `Sequence`
  (§3). It carries no residue-level or atomic supervision at all, so it
  *cannot* train either official task directly.
- It is **Tier 2** in the root README's three-tier supervision table ("what
  makes a HER2 binder: CDR usage, paratope physicochemistry, framework
  tolerance"), feeding a representation, not a submission.
- Per `CLAUDE.md` rule 4, this is written down rather than silently
  substituted. The G7 submission gate is **BLOCKED** here and
  `submit/writer.py` refuses to emit, so no file can claim to be a Track B
  submission. **The official Track B artifact is 3D complex coordinates (PDB
  models) scored by DockQ, so a sequence-level classifier cannot satisfy G7
  even once the format is fully known** — G7 checks the contract's `artifact`
  against what the pipeline produces (§10).

---

## 2. Evaluation metric

### Track B

| Field | Value | Source |
|---|---|---|
| Metric | CAPRI assessment via **DockQ**, built from L-RMSD, i-RMSD(bb) and fnat | sepiq.uk/guideline |
| DockQ parameters | d1 = 8.5 Å, d2 = 1.5 Å | sepiq.uk/guideline |
| Quality bands | DockQ ≥ 0.80 high accuracy; ≤ 0.23 incorrect | sepiq.uk/guideline |
| Ranking | CAPRI procedure; scorers re-rank the scoring set in a second step | CAPRI rules |
| Status | `FOUND` | — |

Note the guideline also calls Track B "a regression task with the goal of
predicting structures of antigen-antibody complexes at the atomic level". That
phrasing is an inconsistency in the source, not a second metric (§7).

### Track A

| Field | Value | Source |
|---|---|---|
| Metric | **PR-AUC**, both unweighted and area-weighted | sepiq.uk/guideline |
| Weights | Voronota-LT per-residue interface area | sepiq.uk/guideline |
| Aggregation | "The macro-average of the individual PR-AUCs of each antigen-VHH complex will be calculated"; mean over antibodies 1–3, residues **not** pooled | sepiq.uk/guideline |
| Significance | cluster bootstrap, B = 2,000 | sepiq.uk/guideline |
| Ground truth | Voronota-LT v1.1.479 interface areas from the held-out cryo-EM complexes | sepiq.uk/guideline |
| Public baseline | AntiBinder on PDB 8GZ5: PR-AUC 0.176 (random 0.126) | sepiq.uk/guideline |

### Metric used inside this pipeline

Because the released corpus supports neither official metric, the internal
primary metric is **AUPRC** (`gates.g5_performance.default_primary_metric`),
chosen because positives are rare in the corpus as a whole (`Yes` is 0.4% of
all 1,843,875 rows; it is 37.8% of the 19,367 *labelled* rows, which is the
prevalence the models are scored against) and because it matches Track A's
published choice. It is flagged in every report as
an internal selection metric, not an official one.

---

## 3. Inputs and columns (released training data)

Source: the **public** dataset card of
`sepiq-2026/SEPIQ-2026-training-data-Track-B`, read 2026-11-29. Access was
approved and the files were downloaded and verified on **2026-12-09** (repo
commit `505d7b7cbfe11a730fd039fac3a1513a3ba9ec16`), so the table below is now
confirmed against the real data except where noted. Machine-readable copy:
`configs/schema.yaml`; full audit: `reports/data_check.md`.

**The card's column names are not the file's column names.** Seven differ,
and the real header is what pandas sees:

| Card display name | Real CSV header |
|---|---|
| `Sequence` | `sequence` |
| `Label` | `label` |
| `Binary Label` | `binary_label` |
| `Total` | `total` |
| `Cluster size` | `Cluster_size` |
| `Background IE-score` | `background_IE_score` |
| `Target IE-score` | `target_IE_score` |

`#ONU ID`, `Cluster` and `#Cluster` match. The card's spellings are preserved
in `configs/schema.yaml: card_aliases`; code reaches every column through
`schema.column(<logical name>)` and never a literal.

**Verified against the real files (2026-12-09):** 1,843,875 rows × 36 columns
(26 `Marin*` sublibrary columns). `label`: `non-sig.` 1,823,762 · `Not` 12,051
· `Yes` 7,316 · `noise` 746, so the supervised corpus is **19,367 rows** at a
**37.8% positive rate** — not the ~3.5% an earlier estimate assumed, because
that figure was the `Yes` share of *all* rows rather than of the labelled
ones. Sequences are unique and non-null, 100–199 aa (median 129). 473,728
clusters; **104 rows have null `Cluster`/`#Cluster`/`Cluster_size`** and are
given singleton group ids rather than being dropped or pooled.

| Column | Meaning | Usable as a feature? |
|---|---|---|
| `#ONU ID` | clone number, "assigned in descending order based on total read counts" | **No** — the ID encodes `Total` |
| `Total` | total NGS reads across all libraries | **No** — assay readout |
| `Sequence` | amino-acid sequence of the VHH clone | **Yes — the only one** |
| `Label` | `Yes` / `Not` / `noise` / `non-sig.` from an in-house algorithm | No — it is the target |
| `Binary Label` | 1 binder, 0 non-binder; other labels "treated as pending" and unassigned | No — it is the target |
| `Cluster`, `#Cluster`, `Cluster size` | USEARCH clusters at 93% identity | No — CV grouping variable |
| `Background IE-score` | aggregated from NC1, NC2, NC3, Comparator | **No** — target leakage |
| `Target IE-score` | aggregated from Her2, Her2_Trastuzumab, Her2_Pertuzumab, Her2_RabMAb | **No** — target leakage |
| sublibrary columns | `Marin` prefix; suffix = mother library B/C, phase 1st/2nd, temperature 4/37 °C | **No** — assay readout |

Every column of the **second file**, `NGS_read_count_table.csv`
(1,843,875 × 30), is also forbidden as a model input: it is the per-library
read count the IE-scores are computed *from*, i.e. the rawest form of the same
leakage. It is permitted for analysis only. Two of its libraries appear
nowhere else — `Marin-Mother-*` (the pre-panning mother library) and
`Marin-Her2_Companion_C3_*`, which occupies the same C3 slot the main table
calls `RabMAb`; the two files appear to name one competitor library
differently, and that is recorded rather than assumed.

IE-score aggregation rule, quoted: "If any value is negative, the smallest
value is used. If all values are positive, the largest value is used."

IE-score definition: the AVIDa-hIL6 method — "a chi-square test is performed on
the change in abundance ratio", with the **common (base-10) log** of the
p-value taken; `-500` substitutes for negative infinity. "A lower IE-score
indicates a higher likelihood of binding to the target."

### Label derivation rules (card order is precedence order)

1. `Target IE ≥ 1.3` → **`Not`**
2. `Background IE ≤ -3` → **`noise`**
3. `Background IE` negative and `(Background − Target) > 2` → **`Yes`**
4. `Background IE` negative, otherwise → **`non-sig.`**
5. `Background IE` positive and `Target IE ≤ -1.3` → **`Yes`**
6. otherwise → **`non-sig.`**

Implemented in `src/sepiq_b/labels.py` with the precedence explicit and the
thresholds in `configs/schema.yaml`. **G2 re-derives `Label` from the two
IE-score columns and reports the agreement rate** — if the real data disagrees,
the transcription above is wrong and the config is what gets fixed.

**Leakage consequence:** rules 1–6 make `Label` a *deterministic function* of
the two IE-score columns. Those columns are panning-assay readouts that cannot
exist for a held-out sequence. Any model given them scores near-perfectly in CV
and is worthless. Hence the `forbidden_features` block in `configs/schema.yaml`
and the single enforced entry point in `features/matrix.py`.

### Files in the gated repo

| File | Size |
|---|---|
| `AVIDa-hHER2.csv` | 499 MB |
| `NGS_read_count_table.csv` | 126 MB |
| `README.md` | 17.3 kB |
| `LICENSE` | 0 bytes (empty — terms live in the card, §5) |
| `.gitattributes` | 2.62 kB |

Total 626 MB. Competition signals (Trastuzumab / Pertuzumab / RabMAb) exist
only for Mother Library B.

### Targets and antigen numbering

| Field | Value | Source |
|---|---|---|
| Antigen | HER2 extracellular domain, "which may dimerise" | sepiq.uk/detail |
| Numbering | UniProt **P04626**, **including the signal peptide** | sepiq.uk/detail |
| VHH clones | **ONU11, ONU13, ONU23** (full sequences on sepiq.uk/detail) | sepiq.uk/detail |
| VHH numbering | sequential; Kabat / Chothia / IMGT **not** used | sepiq.uk/detail |
| Held-out truth | three HER2–VHH cryo-EM complexes (Osaka / BINDS) | sepiq.uk/detail |

This matches what Track A already implements (`../src/her2_numbering.py`), so
no renumbering work is implied for Track B.

---

## 4. Submission format

### Track B

| Field | Value | Source |
|---|---|---|
| Container | **PDB format only** — "Predictions for CAPRI may be submitted only in the PDB format." | CAPRI format |
| First line | a `HEADER` record carrying the CAPRI target number, e.g. `HEADER    CAPRI_02` | CAPRI format |
| Multi-model | up to 100 models, each delimited `MODEL` / `ENDMDL`; chains end `TER`; entry ends `END` | CAPRI format |
| Ranking | "Submissions must contain no more than 100 models, with the top 10 models ranked at the top in decreasing quality." | CAPRI rules |
| Chain assignment | `COMPND` records | CAPRI format |
| Method description | `REMARK` records | CAPRI format |
| Transport | "Models should be submitted via the web upload service." | CAPRI format |
| Overwrite behaviour | "A new submission will automatically overwrite a previous one." | CAPRI format |
| **File naming convention** | **`UNKNOWN`** — no naming rule on any page read; the only naming requirement found is the `HEADER` line | — |
| **`HEADER` target token** | **`UNKNOWN`** — the format page gives one example (`HEADER    CAPRI_02`) but not how a Round 66 target (381–383) is written in it | — |
| Routing caveat | "Track B submissions will therefore not be handled as standard SEPIQ/Hugging Face submissions unless otherwise agreed with the CAPRI team." | sepiq.uk/detail |
| Detailed spec | SEPIQ defers it: "Please wait for a future announcement from CAPRI" | sepiq.uk/guideline |
| Status | **`FOUND_PARTIAL`** — PDB container and record structure (`HEADER`, `MODEL`/`ENDMDL`, `TER`, `END`, ≤100 models) found; file naming and the `HEADER` target token `UNKNOWN`. These two unknowns are the `UNKNOWN` fields of the §10 contract | — |

### Track A — for contrast

| Field | Value | Source |
|---|---|---|
| Format | CSV; "must return tables formed by adding a column to each input table in csv format" | sepiq.uk/guideline |
| Columns | `chain`, `seqNum`, `resName`, `prediction` | sepiq.uk/guideline |
| Templates | in `sepiq-2026/SEPIQ-2026-training-data` (note: **not** the `-Track-B` repo) | sepiq.uk/guideline |
| File naming | `UNKNOWN` | — |

Track A's templates were already audited in this repository and are confirmed
to score **both** chains (`../src/submission_format.py`).

### Consequence for this pipeline

`submit/writer.py` is a **hard-failing stub**: it raises with the reasons
listed by `refusal_reasons()`, read from §9 and §10. The format above belongs
to a different task (atomic PDB models scored by DockQ), and the pipeline here
produces per-sequence probabilities. Emitting anything would be a guess.
G7 (`gates/g7_submission.py`) validates against the §10 contract, never a
hard-coded format: `BLOCKED` while a field is `UNKNOWN` or the artifact
cannot be produced, `PASS`/`FAIL` from real checks once both are settled.

---

## 5. Licence, data use and acknowledgement

| Field | Value | Source |
|---|---|---|
| HF licence tag | `other`; the repo's `LICENSE` file is **0 bytes** | dataset card |
| Permitted use | "use the dataset only for SEPIQ Challenge participation and related approved non-commercial research" | dataset card |
| Prohibition | "not redistribute, rehost, sell, publish, or share the dataset or substantial subsets of it" | dataset card |
| Acknowledgement | "cite or acknowledge SEPIQ/COGNANO where applicable in reports, publications, or challenge submissions" | dataset card |
| Exact citation text | `UNKNOWN` — the card gives the requirement but no required wording | — |
| External data | public only (e.g. PDB, SAbDab); source and licence must be stated; proprietary/private data prohibited | sepiq.uk/guideline |
| Hidden labels | "Cryo-EM structures and derived test labels will be held out during the challenge and released only after completion of the submission evaluation." | sepiq.uk/guideline |
| Track A rights grant | entrants permit SEPIQ to use predictions for "evaluation, leaderboard reporting, meta-evaluation, and academic publication of aggregate competition results" | sepiq.uk/guideline |
| Track B data policy | follows CAPRI policy; CAPRI requires a confidentiality agreement signed on its site | sepiq.uk/detail, CAPRI rules |

`track_b/README.md` carries the acknowledgement and the data-use notice; the
G8 gate asserts both are present.

---

## 6. Deadlines, submission limits and registration

### Status as of 2026-11-29 — both windows closed

| Milestone | Date/time as published | State today |
|---|---|---|
| Track A submissions open | 1 Sep 2026 | past |
| **Track A submissions close** | **31 Oct 2026** | **CLOSED** |
| CAPRI round begins (homepage) | 16 Sep 2026 | past |
| CAPRI R66 registration opens | 20 Oct 2026, 6:56 p.m. | **"Registration is closed"** |
| CAPRI R66 prediction opens | 2 Nov 2026, 9 a.m. | past |
| **CAPRI R66 prediction ends (server)** | **6 Nov 2026, 23:59** | **CLOSED** |
| **CAPRI R66 prediction ends (human)** | **20 Nov 2026, 23:59** | **CLOSED** |
| CAPRI R66 scoring round | 23 Nov 9 a.m. – 27 Nov 2026, 23:59 | **CLOSED** |
| SEPIQ judging / evaluation | 1 Nov – 30 Nov 2026 | in progress |
| SEPIQ evaluation and results | 15 Dec 2026 | upcoming |

CAPRI Round 66 page: "This round is Closed". No registration end date is
published; the page simply reports registration closed.

| Field | Value | Source |
|---|---|---|
| Track A submission limit | up to **5** per team, "to reduce leaderboard probing" | sepiq.uk/guideline |
| Team size | at most 10 | sepiq.uk/guideline |
| Track B submission limit | "will follow the standard CAPRI submission rules"; ≤100 models per submission, and a new submission overwrites the previous one. A cap on the *number* of submissions is `UNKNOWN` | sepiq.uk/detail, CAPRI format |
| Track A registration | a registered Hugging Face account | sepiq.uk/guideline |
| Track B registration | "will follow the standard CAPRI registration": register on the CAPRI site as predictor / server / scorer, and sign the confidentiality agreement "that all CAPRI participants must sign on the Web site" | sepiq.uk/detail, CAPRI rules |
| **Our CAPRI registration state** | **`NOT CONFIRMED`** — Tanish has not confirmed registration, and CAPRI registration is now closed. Recorded as-is; **not** assumed | Tanish, 2026-11-29 |
| Extension | organisers "may extend the challenge in case of any delays or technical issues" | sepiq.uk/detail |
| **Claimed extension — RESOLVED 2026-12-09** | Confirmed publicly, but **already applied and Track A only**. Organiser, 2026-08-28: "The submission deadline for Track A is expected to be postponed by one to two months." Organiser, 2026-10-17: "The deadline of Track A is 31 October 2026 at 23:59 UTC." The 31 Oct date *is* that postponement (the thread was complaining about 15 Sep). `status: FOUND` | Space discussion 1, Space discussion 2 |
| Track A deadline time zone | **23:59 UTC** (the timeline page gives no zone) | Space discussion 2 |
| **Published Track B deadline** | **None exists.** As of 2026-10-17 the organisers were still "coordinating with the CAPRI organizers regarding the Track B registration, submission and evaluation schedule". The only Track B dates anywhere are CAPRI R66's own, all closed | Space discussion 2 |
| Further datasets | none coming: "competitors are tasked with making predictions using the currently available VHH sequence-based dataset ... No additional datasets are planned" (2026-10-17) | Space discussion 2 |

Eligibility notes (from sepiq.uk/guideline): 18+ or age of majority; residents
of Crimea, DNR/LNR, Russia, Belarus, Cuba, Iran, Syria and North Korea are
excluded; sanctioned entities excluded. Track A prizes $3,000 / $2,000 /
$1,000; Track B prizes TBD with CAPRI. Support: info@cognano.co.jp.

---

## 7. Contradictions found between official sources

Recorded rather than resolved, because resolving them means guessing.

1. **"3" vs "7" VHHs.** The sepiq.uk homepage says both "Predict epitopes for
   3 specific VHH antibodies" and "seven given VHH antibodies". `/detail` and
   `/guideline` both say three (ONU11/13/23). This repository's root README
   assumed seven in places. **Three is the better-sourced number.**
2. **Track B called "a regression task"** in the guideline, which does not fit
   atomic structure prediction scored by DockQ.
3. **Corpus size:** "over a million" (homepage) vs "1.8 million"
   (timeline, /detail).
4. **Start date:** homepage "scheduled to begin in June 2026" vs the timeline's
   1 Sep 2026 opening.
5. **Task framing:** SEPIQ describes itself to CAPRI as benchmarking methods
   that "predict antibody–antigen interaction sites from VHH nanobody sequence
   data" — an *interaction-site* task — while CAPRI's submission format accepts
   only full atomic models. The two framings are not the same deliverable.
6. **Deadline:** published dates (all past) vs the organiser-email extension
   in the root README. **Resolved 2026-12-09:** the extension was real, was
   Track A's, and was already baked into the 31 Oct date. See §6.
7. **Who publishes the Track B schedule.** SEPIQ defers the Track B timetable
   to CAPRI ("coordinating with the CAPRI organizers", 2026-10-17) while CAPRI
   R66 published and then closed its windows without SEPIQ announcing them.
   The result is that Track B's window opened and shut with no SEPIQ-side
   announcement on any page read.

---

## 8. Sources

| Source key | URL | Read |
|---|---|---|
| dataset card | https://huggingface.co/datasets/sepiq-2026/SEPIQ-2026-training-data-Track-B | 2026-11-29 |
| dataset files | https://huggingface.co/datasets/sepiq-2026/SEPIQ-2026-training-data-Track-B/tree/main | 2026-11-29 |
| HF Space | https://huggingface.co/spaces/sepiq-2026/SEPIQ-2026-Challenge | 2026-11-29 |
| Space README | https://huggingface.co/spaces/sepiq-2026/SEPIQ-2026-Challenge/blob/main/README.md | 2026-11-29 |
| sepiq.uk | https://sepiq.uk/ | 2026-11-29 |
| sepiq.uk/guideline | https://sepiq.uk/guideline | 2026-11-29 |
| sepiq.uk/detail | https://sepiq.uk/detail | 2026-11-29 |
| CAPRI round 66 | https://www.ebi.ac.uk/pdbe/complex-pred/capri/round/66/ | 2026-11-29 |
| CAPRI rules | https://www.ebi.ac.uk/pdbe/complex-pred/capri/capri-rules/ | 2026-11-29 |
| CAPRI format | https://www.ebi.ac.uk/pdbe/complex-pred/capri/capri-format/ | 2026-11-29 |
| Space discussion 1 | https://huggingface.co/spaces/sepiq-2026/SEPIQ-2026-Challenge/discussions/1 | 2026-12-09 ("About the deadline of Track A") |
| Space discussion 2 | https://huggingface.co/spaces/sepiq-2026/SEPIQ-2026-Challenge/discussions/2 | 2026-12-09 ("Track A scorer and Track B target/submission contract") |
| CAPRI target 381 | https://www.ebi.ac.uk/pdbe/complex-pred/capri/target/66/381/ | 2026-11-29 (gated: "You have to be registered for this round to download the target information.") |

The HF Space is a **docker** SDK Space whose app text did not render
("Fetching metadata from the HF Docker repository"); its `README.md` is 232
bytes of YAML metadata only, with no rules or task text.

**Re-check, 2026-12-09.** CAPRI R66, the CAPRI rules page, the Space, its
README and **both** Community threads were re-read. Nothing changed on the
CAPRI side: R66 still reads "This round is Closed" and "Registration is
closed", with the same target numbers (381/382/383) and the same dates, and
no extension anywhere. The two Community threads were read for the first time
and settled the extension question (§6). They do **not** state a Track B
submission format, file naming, or submission cap — the question was asked
on 2026-10-17 and answered only with "coordinating with the CAPRI
organizers".

### Not yet read — the remaining places a format answer could live

- `sepiq-2026/SEPIQ-2026-training-data` (the non-`Track-B` repo) — holds the
  Track A templates, may hold Track B material.
- https://www.capri-docking.org/ — the guideline says CAPRI policy governs
  Track B.
- The CAPRI Round 66 participant list, `/pdbe/complex-pred/capri/memberlist/66/`
  — would settle our registration state.
- sepiq.uk/{,guideline,detail} were **not** re-read on 2026-12-09; the
  2026-11-29 reads stand.

---

## 9. Machine-readable status block

`gates/g0_spec.py` parses this block. Keep the keys and the vocabulary
(`FOUND` / `FOUND_PARTIAL` / `UNKNOWN` / `UNRESOLVED` / `CLOSED`) exact.

```yaml
task_definition: FOUND              # atomic complex structures, CAPRI-assessed
evaluation_metric: FOUND            # DockQ / CAPRI assessment
submission_format: FOUND_PARTIAL    # PDB + HEADER + MODEL/ENDMDL known; file naming
                                    # and HEADER target token UNKNOWN (see section 10)
submission_file_naming: UNKNOWN
track_b_deadline: CLOSED            # human prediction end 2026-11-20 23:59
track_a_deadline: CLOSED            # 2026-10-31
deadline_extension: FOUND           # confirmed 2026-12-09: Track A only, already
                                    # applied (15 Sep -> 31 Oct 2026 23:59 UTC);
                                    # no Track B extension published
capri_registration: NOT_CONFIRMED
licence_terms: FOUND
citation_wording: UNKNOWN
track_b_submission_limit: UNKNOWN   # no cap on the NUMBER of submissions on any
                                    # CAPRI or SEPIQ page read (<=100 models each)
track_b_published_deadline: UNKNOWN # SEPIQ never published one; only CAPRI R66's
                                    # own windows exist, and those are CLOSED
# Set true because the released corpus's task (sequence -> binder) is not the
# official Track B task (sequence -> atomic complex). This flag keeps the G7
# submission gate BLOCKED and the writer refusing, so no file can be emitted
# that claims otherwise.
task_mismatch: true
```

---

## 10. Machine-readable submission contract

`submit/validator.py` and `gates/g7_submission.py` parse this block; nothing
about the format is hard-coded anywhere else. Every value is sourced in §4 (or
§1 for the targets) or is the literal `UNKNOWN`. **A field set to `UNKNOWN`
keeps G7 `BLOCKED`.** When a value becomes known, fill it in here *with its
source in §4*; G7 then validates real files against it with no code change.

`artifact` names what the deliverable *is*. G7 compares it with what this
pipeline produces (`per_sequence_probability`); while they differ, G7 stays
`BLOCKED` even with every other field filled in.

```yaml
artifact: atomic_complex_structure  # §1: "predicted complex atomic structures"
container: pdb                      # §4: "PDB format only"
filename_pattern: UNKNOWN           # §4: no naming rule on any page read
target_ids: ["381", "382", "383"]   # §1: CAPRI Round 66 targets
pdb:
  # §4 gives one example ("HEADER    CAPRI_02") but not the exact token for a
  # Round 66 target; a regex with a named group `target` goes here once known.
  header_target_pattern: UNKNOWN
  min_models: 1                     # §4: "up to 100 models"
  max_models: 100                   # §4: "no more than 100 models"
  require_ter: true                 # §4: "chains end TER"
```

Validation also requires the set of targets across the produced files to
equal `target_ids` exactly, with no target twice. That completeness rule is
this pipeline's own policy, not a CAPRI rule.
