# Track B — rules for any session working in `track_b/`

These are hard constraints, not preferences. They override convenience,
override "it would be faster if", and override a request to skip them made
without an explicit, specific override from Tanish.

## 1. The dataset is gated and must never be redistributed

Source: `sepiq-2026/SEPIQ-2026-training-data-Track-B` on Hugging Face. The
card's data-use terms require that you:

- "use the dataset only for SEPIQ Challenge participation and related approved
  non-commercial research"
- "not redistribute, rehost, sell, publish, or share the dataset or
  substantial subsets of it"
- "cite or acknowledge SEPIQ/COGNANO where applicable in reports,
  publications, or challenge submissions"

Concretely, **never commit**:

- real data, in any format, at any size;
- derived *row-level* data (per-clone predictions, per-clone features, filtered
  subsets);
- embeddings of real sequences;
- model outputs that contain sequences;
- anything under `track_b/data/`, `track_b/artifacts/`, `track_b/cache/` —
  these are gitignored, and that is load-bearing.

Aggregate statistics (counts per label, mean metrics, fold std) *are* fine to
commit, and `track_b/reports/` is tracked for exactly that reason.

Enforcement, which you should not disable: `sepiq_b/hygiene.py` →
the pre-commit hook (`scripts/pre_commit_guard.py`), the G8 gate, and
`tests/test_hygiene.py`. It refuses files over 5 MB under `track_b/`, any
`.parquet/.csv/.tsv/.npy/.pt/.pkl` under `track_b/`, and any
Hugging-Face-token-shaped string.

## 2. No hidden-label inference

The challenge holds out cryo-EM structures and derived test labels. Do not
write code that probes, scrapes, or reverse-engineers the organisers'
evaluation, and do not attempt to reconstruct hidden labels or ground truth.
Only the training data we have been granted is in scope.

## 3. Secrets

Read the Hugging Face token **only** from the `HF_TOKEN` environment variable
or the `huggingface-cli login` cache. Never print it, log it, write it to a
file, or interpolate it into a URL or an error message.

## 4. Do not invent the task spec

`SPEC.md` is the single source of truth for the task definition, metric,
submission format and deadlines, and every line in it carries a source URL or
the literal value `UNKNOWN`. If something is `UNKNOWN`:

- do the parts that do not depend on it;
- make the dependent code a clearly marked, pluggable stub;
- **refuse loudly rather than guessing** — this is why the G7 submission gate
  is `BLOCKED` and `submit/writer.py` raises instead of emitting a file while
  any field of the `SPEC.md` §10 submission contract is `UNKNOWN`. Fill a
  field in only with a source; G7 then validates against it with no code
  change. Never set `allow_guessed_format: true` (G7 FAILs if you do).

Never silently substitute a different task for the real one. In particular:
the SEPIQ Track B deliverable is **atomic complex structures assessed by
CAPRI**, *not* per-sequence binder classification. The binder model in this
folder is Tier-2 supervision (see the root README's three-tier table), and
`SPEC.md` §1 says so explicitly. Do not relabel it as "the Track B
submission".

## 5. No fabricated results

Never report a metric you did not compute in the current session. Every number
produced from `make mock` is labelled `MOCK` everywhere it appears — in
stdout, in `reports/gates.md`, and in `reports/cv_metrics.md`. A MOCK number
is a pipeline smoke test, never evidence about the real task.

## 6. Do not touch Track A

Everything outside `track_b/` is Track A and is frozen. Read it for
conventions; do not edit it. The only two exceptions, both additive, are the
root `README.md` Track B pointer section and the `.gitignore` rules. The G8
gate asserts this with
`git diff --name-only <baseline> -- . ':!track_b' ':!README.md' ':!.gitignore'`,
where `<baseline>` is `gates.g8_hygiene.track_a_baseline_sha` in
`configs/pipeline.yaml` — the last commit before Track B existed. Diffing
against `main` instead would pass trivially now that Track B is merged. Do not
advance the baseline to make G8 pass; it moves only if Track A is changed on
purpose, by its owner.

## 7. Leakage is the main modelling risk

The dataset card's label rules make `Label` a **deterministic function** of
`Background IE-score` and `Target IE-score`. Those are assay readouts that
cannot exist for a held-out sequence. `Total` and the sublibrary read counts
are enrichment signal from the same experiment, and `#ONU ID` is *ordered by
descending read count*, so the ID encodes the read count.

All of them are in `configs/schema.yaml: forbidden_features`. Features come
from `Sequence` alone, and every model gets its matrix through
`features/matrix.py::build_feature_matrix`, which asserts the forbidden set is
absent. Do not add a second path into a model.

## 8. Splits are grouped, and the released cluster column is not enough

A random split puts near-identical sequences on both sides and inflates every
metric. Always split with `splits.py::make_grouped_folds`
(StratifiedGroupKFold). The G3 gate asserts zero shared groups and zero shared
sequences across folds.

**Which groups, though, is the load-bearing question.** The corpus ships a
`Cluster` column from greedy centroid clustering at 93% identity. Grouping by
it is *not* sufficient, and that was measured, not guessed: greedy centroid
assignment is not transitive, so two sequences can each sit below 93% identity
to their own centroid while being well above 93% identical to each other,
which puts near-duplicates in different clusters and therefore different
folds. On 2026-12-09, 46.3% of validation rows had a training neighbour at
>=93% true identity under that grouping, and a no-fitting 1-nearest-neighbour
lookup scored AUPRC 0.9204 against LightGBM's 0.9661.

So the default is `cv.grouping: linkage` — single-linkage connected components
at >=93% identity (`sepiq_b/linkage.py`), which is the transitive closure of
the relation and therefore makes the near-duplicate rate **zero by
construction**. Under it the same lookup scores 0.5107 and LightGBM 0.8000.
`reports/split_comparison.md` holds the full side-by-side.

Two rules follow:

- Do not report a metric computed under `released_cluster` grouping without
  saying so. G3 WARNs on it and `run_baseline.py` prints a warning.
- `true_identity` is the **symmetrised** SequenceMatcher ratio. Do not
  "simplify" it back to a single call: `ratio(a, b) != ratio(b, a)` for 70% of
  this corpus's unequal-length pairs, which is enough to break the linkage
  guarantee. `tests/test_linkage.py` checks this, and checks the whole
  grouping against brute force.

## 9. Memory discipline on the real data

`AVIDa-hHER2.csv` is 499 MB with wide string columns. Never `read_csv` it
naively. Convert once to Parquet with categorical dtypes
(`io.py::csv_to_parquet`, chunked at `training.csv_chunk_rows`) and process in
chunks thereafter.

## 10. Working style

Gates before models. `pytest -q` and `make mock` must both pass before any
step is called done. Commit after each step with a message that says what
changed and why.

## 11. Gate states: BLOCKED is not FAIL, and not PASS

Four terminal states, and the difference between the last two is load-bearing:

| State | Meaning | Counts as pass? | Halts the run? |
|---|---|---|---|
| `PASS` | every measurement within its threshold | yes | no |
| `WARN` | ran, and found something worth knowing | yes | no |
| `BLOCKED` | implemented and correct, but cannot pass for a reason **outside this repository** | **no** | **no** |
| `FAIL` | a defect in data, code or repository | no | **yes** |

`BLOCKED` is for a gate that has done its job and found that the world, not
the code, stops it passing: an `UNKNOWN` in `SPEC.md`, gated access not yet
approved, or a deliverable this pipeline cannot produce. G7 is the standing
case. It must not halt the run, or G8 and G9 would quietly stop producing
hygiene and reproducibility evidence. It must never be reported as a pass,
and `require_fresh_gates()` rejects it like a FAIL.

Rules:

- Never downgrade a genuine defect to `BLOCKED` to keep the run going. If the
  cause is inside this repository, it is a `FAIL`.
- Never loosen a threshold or a check to turn a `FAIL` into a `PASS`. A `WARN`
  or `BLOCKED` with an honest reason is a better outcome than a loosened gate.
- Exit codes of `scripts/run_gates.py`: **0** = no FAIL and every BLOCKED gate
  is in `ACKNOWLEDGED_BLOCKED` (in that script; today only `g7_submission`);
  **1** = a FAIL; **2** = a BLOCKED gate that is *not* acknowledged (or any
  BLOCKED under `--strict-blocked`); **3** = could not start. Acknowledging a
  block changes only the exit code: the gate stays `BLOCKED` in every report
  and never counts as a pass. Add a gate to that list only with a checkable
  reason for a known, permanent block, never to get a clean exit code. A new
  block (e.g. G0 when Hugging Face access is refused) must keep exiting 2.
