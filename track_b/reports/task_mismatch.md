# What G0's "TASK MISMATCH" means

G0 raises this on every run, on real data and on mock. It is not a bug, a
threshold to tune, or a message to suppress. It records one fact:

> **The thing SEPIQ Track B asks for cannot be built from the data SEPIQ Track
> B released.**

Everything in `track_b/` is downstream of that, so it is worth stating in plain
words rather than leaving as a flag in a JSON file.

---

## 1. What the official Track B task is

Submit **three-dimensional atomic coordinates** of antigen–VHH complexes — the
actual positions of the atoms where a nanobody meets HER2 — and have them
scored by CAPRI.

| | |
|---|---|
| Deliverable | "participants should submit predicted complex atomic structures" |
| Assessed by | CAPRI Round 66, "co-organised with SEPIQ 2026" |
| Targets | Three: **381, 382, 383** — "three targets corresponding to three different nanobodies binding to the same protein" |
| Output per target | Up to 100 atomic models of the complex |
| Metric | **DockQ** (from L-RMSD, interface RMSD and fnat), d1 = 8.5 Å, d2 = 1.5 Å |

Sources:

- <https://sepiq.uk/guideline> — the task wording and the DockQ parameters
- <https://www.ebi.ac.uk/pdbe/complex-pred/capri/round/66/> — the round, its
  co-organisation with SEPIQ 2026, and the three target numbers
- <https://www.ebi.ac.uk/pdbe/complex-pred/capri/capri-rules/> — the 100-model
  limit and the scoring procedure
- <https://www.ebi.ac.uk/pdbe/complex-pred/capri/capri-format/> — the
  coordinate submission format

A note on one inference: the CAPRI pages never say "HER2", and the SEPIQ pages
never say "381/382/383". The two are connected by CAPRI's own statement that
R66 is co-organised with SEPIQ 2026, plus the matching "three nanobodies, one
protein" shape. That is recorded as an inference in `SPEC.md` §1, not as a
sourced fact.

## 2. What the released training data actually contains

One table, `AVIDa-hHER2.csv`: 1,843,875 rows, 36 columns, one row per VHH
clone.

| Column group | Count | What it is |
|---|---|---|
| `sequence` | 1 | the VHH amino-acid sequence, as a string |
| `#ONU ID` | 1 | a clone id, ordered by descending read count |
| `total` + sublibrary counts | 27 | NGS read counts per experimental condition |
| `background_IE_score`, `target_IE_score` | 2 | enrichment scores from the assay |
| `label`, `binary_label` | 2 | binder / non-binder / `non-sig.` / `noise` |
| `Cluster`, `#Cluster`, `Cluster_size` | 3 | 93%-identity clustering metadata |

Sources:

- <https://huggingface.co/datasets/sepiq-2026/SEPIQ-2026-training-data-Track-B>
  (gated; access granted) — the card
- `track_b/reports/data_check.md` — the verified counts, read from the files
  themselves on 2026-12-09

## 3. Where the mismatch is

Compare the two lists. The official task needs, per training example:

- the **antigen's** structure or at least its sequence — *absent*; HER2 is
  named nowhere in the table, and there is no antigen column at all;
- **atomic coordinates** of a complex, to learn from or to be scored against —
  *absent*; there is no 3D information of any kind, for either partner;
- **residue-level** correspondence between the two chains — *absent*; the
  finest resolution in the table is one number per clone.

What is present is one sequence and one assay-derived verdict per clone. That
supports exactly one supervised task:

> **sequence → binds HER2 / does not bind HER2**, per clone.

That is a per-sequence binary classification problem. It is not structure
prediction, it is not per-residue epitope prediction, and no transformation of
this table turns it into either, because the information needed is not in the
table to be transformed.

For completeness: the *other* SEPIQ track, Track A, asks for per-residue
epitope/paratope probability vectors (also <https://sepiq.uk/guideline>). The
released Track B table cannot train that one either, for the same reason — no
residue-level supervision.

## 4. What this folder builds instead, and why that is not a substitution

A sequence → binder classifier on the 19,367 labelled rows. In the root
README's three-tier framing it is **Tier 2** supervision: it learns what makes
a HER2 binder — CDR usage, paratope physicochemistry, framework tolerance —
and feeds a representation. It is not, and cannot become, a Track B entry.

Three things keep that honest rather than aspirational:

1. `SPEC.md` §1 states the official task first and this folder's task second,
   with the gap spelled out.
2. **The G7 submission gate is BLOCKED, and the writer refuses.**
   `submit/writer.py` raises rather than emit a file claiming to be a Track B
   submission, so the substitution cannot happen by accident later. G7 reads
   the submission contract in `SPEC.md` §10 and is `BLOCKED` (not `FAIL`:
   nothing is broken, the gate cannot pass for a reason outside this
   repository) while any contract field is `UNKNOWN`. **Even with every field
   filled in it stays `BLOCKED`:** the official Track B artifact is 3D complex
   coordinates (PDB models) scored by DockQ, and a sequence-level classifier
   produces per-sequence probabilities, which no format can turn into
   coordinates. Only a pipeline that actually predicts complex structures
   could ever reach PASS.
3. G0 raises TASK MISMATCH on every single run, which is why you are reading
   this.

`CLAUDE.md` rule 4 is the governing instruction: *"Never silently substitute a
different task for the real one."* The WARN is the opposite of silence.

## 5. Why it is a WARN and not a FAIL

A FAIL halts the gate run. There is nothing to halt for: the mismatch is a
permanent, known property of the released data, not a defect that a later run
might fix. Halting would also stop the gates that *do* catch real defects —
G1's schema check, G2's leakage check, G3's split integrity, G4's shuffled-label
control — from ever running.

So the mismatch is reported loudly and permanently instead, in three places at
once: `gates.md`, `gates.json`, and `SPEC.md` §1. The gate is not being
softened to hide it; it is WARN *because* the honest response to a permanent
fact is to record it, and FAIL *would* hide it by preventing the run that
reports it.

## 6. The separate deadline fact, not to be confused with this one

G0 also reports that Track B's submission window is **closed** (CAPRI R66 human
prediction ended 2026-11-20 23:59; registration closed). The "1–2 month
extension" discussed publicly by an organiser on 2026-08-28 applied to **Track
A** and is already baked into the 2026-10-31 23:59 UTC date. It opens no Track
B window. SEPIQ never published a Track B deadline of its own.

Sources:

- <https://huggingface.co/spaces/sepiq-2026/SEPIQ-2026-Challenge/discussions/1>
  — "About the deadline of Track A"
- <https://huggingface.co/spaces/sepiq-2026/SEPIQ-2026-Challenge/discussions/2>
  — Track A scorer and the Track B target/submission contract; the Track B
  format question was asked on 2026-10-17 and answered only with
  "coordinating with the CAPRI organizers"

That is a *separate* fact from the task mismatch. The mismatch would hold even
if the window were open.
