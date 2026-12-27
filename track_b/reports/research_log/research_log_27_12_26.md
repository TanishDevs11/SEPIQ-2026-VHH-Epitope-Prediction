# Research log — 2026-12-27 — Track B: verifying and merging the ESM-2 scoping pass

**Branch:** `track-b-esm2-scope` → `main` (PR #18, merge commit `5b34b8c`).
**Scope:** Track B only; the root `README.md` is the sole file outside
`track_b/` touched, which is the one allowance in CLAUDE.md rule 6.

**One-line summary.** Nothing was measured today. The scoping pass written on
2026-12-10 (`research_log_10_12_26.md` §7) was sitting on a pushed branch with
no pull request; today it was **verified rather than redone**, one stale line
was corrected, and it was merged. **No experiment was re-run and no recorded
number changed.**

---

## 1. What was already there

`track-b-esm2-scope` held a single commit, `b88f7f1` ("scope the ESM-2 claim
to what was tested; record the mechanism as a hypothesis"), authored
2026-12-10 and pushed to `origin` the same day. It was never turned into a PR,
so `main` still carried the unscoped wording from PR #17 for seventeen days.

The commit touches seven files: the root `README.md`, `track_b/README.md`,
`configs/pipeline.yaml`, `reports/esm2_results.md`,
`reports/research_log/research_log_10_12_26.md`,
`scripts/run_esm2_experiment.py` and `src/sepiq_b/features/plm.py`. The script
is in there because `reports/esm2_results.md` is **generated**: the prose lives
in `render_markdown`, so scoping the claim on the page means editing the
renderer, and the page was re-rendered from the existing JSON rather than from
a new run.

## 2. Verification, not repetition

Three things were checked by command, not assumed.

**The tables are byte-identical.** Both versions of `reports/esm2_results.md`
were reduced to their table rows and diffed:

```
git show HEAD~1:track_b/reports/esm2_results.md | grep '^|' > before.txt
grep '^|' track_b/reports/esm2_results.md       > after.txt
diff before.txt after.txt
```

45 rows each, `diff` silent. `reports/esm2_results.json` does not appear in
`git diff --stat` at all, so every metric in the pre-registered comparison —
E1 0.657, E2 0.694, E3 Δ −0.003, E4 Δ −0.013 against the 0.800 handcrafted
baseline — is the number recorded on 2026-12-10, unchanged by this pass.

**The gates did not re-run**, so the generated gate table in the root README
and its summary line are unchanged, as §7 claimed.

**The test suite passes at 481, not 480.** `pytest -q` from `track_b/` with
`.venv/Scripts/python.exe`: **481 passed, 18 warnings**. The expected figure
going in was 480. The extra case is the documentation itself:
`tests/test_documented_commands.py` parametrises one case per command
documented in a README, and the scoping pass added
`python scripts/run_esm2_experiment.py --plan-only` to the root README's
command block, so documenting a command adds its own test. The README was
already correct at 481; the **"State at stop" block of
`research_log_10_12_26.md` still read 480**, true at the result pass and not
at the branch tip.

That line was the only change made today (commit `b86f3c4`): it now records
481 and says where the 481st case comes from. No other number was touched.

## 3. Hygiene, over full history

Every blob reachable from every ref, via
`git rev-list --objects --all | git cat-file --batch-check`: **672 blobs, 170
of them under `track_b/`**.

| Check, scoped to `track_b/` | Result |
|---|---|
| Embeddings — `.npy`, `.pt`, `.pth`, `.safetensors` | **PASS** — 0 of 170 |
| Model weights — `.bin`, `.ckpt`, `.onnx`, `.pkl`, `.h5` | **PASS** — 0 |
| Data-shaped — `.parquet`, `.csv`, `.tsv`, `.feather`, `.arrow`, `.fasta` | **PASS** — 0 |
| Anything over 5 MB | **PASS** — 0; largest is `reports/gates.json` at 78,835 B |
| Hugging-Face-token shapes (`hf_[A-Za-z0-9]{30,}`), all tracked files at HEAD | **PASS** — 0 |
| `scripts/pre_commit_guard.py` on the staged diff | **PASS** — clean |
| `git diff --stat main...HEAD` outside `track_b/` and root `README.md` | **PASS** — nothing |

Repo-wide the scan does hit `.pkl`, `.csv`, `.pdb` and a PDF, every one of
them under a Track A path and every one pre-existing — `track_b/` is what the
guard governs, and it is clean. Embeddings remain only in the gitignored
`track_b/cache/plm/`.

## 4. Merge

`gh pr create --base main` → **PR #18**, `gh pr merge --merge`, branch kept.
No conflict; `main` fast-forwarded. `gh pr view` reported `UNSTABLE` at merge
time, which was CodeRabbit's review still in progress and not a failing check.
After `git pull --ff-only` on `main`: `pytest -q` → **481 passed** again, and
the merged diff touches the same seven files and nothing else.

## 5. Why this mattered enough to finish

The branch's whole content is a narrowing of one sentence. Before the merge,
`main` said the project had found that **ESM-2** does not help Track B. What
was actually measured is that *frozen, mean-pooled* embeddings from
`facebook/esm2_t12_35M_UR50D` — the **smallest** checkpoint, last layer, 480
dims — used as features for four pre-registered variants, do not improve this
classifier on this split. Larger checkpoints, fine-tuning, per-residue or
CDR-restricted pooling, attention- and contact-derived features and
intermediate layers were never tested and are now written down as untested,
claimed in neither direction. The verdict is unchanged: tried, not adopted,
`features.plm.enabled` stays `false`.

Also now on `main`: the mechanism — a VHH's near-constant framework dominates
its sequence length, so one mean over all residues dilutes the CDR variation
that decides binding — recorded as an **explicitly untested hypothesis**, with
the note that the framework-to-CDR length ratio **was not measured**; and the
more careful reading of Track A's Phase 6, which points the same way without
replicating this experiment and which means CDR3-restricted pooling is not
untouched territory.

---

## State at stop

- `main` at `5b34b8c` (merge of PR #18); `track-b-esm2-scope` kept at
  `b86f3c4`. Working tree clean, nothing unpushed on any branch.
- `pytest -q`: **481 passed**, run twice — on the branch tip and again on
  `main` after the fast-forward.
- No experiment ran today, no model was downloaded, no data file was read.
  Every number quoted above is either copied from a file under
  `track_b/reports/` or accompanied by the command that produced it.
- Gates were not re-run and are not stale for any reason introduced today.
- Open: nothing from this pass. The untested alternatives in §5 each need
  their own pre-registration before any of them is a task, and none is
  planned.

---

*Data: `sepiq-2026/SEPIQ-2026-training-data-Track-B` (gated; SEPIQ/COGNANO).
Aggregate statistics only — no sequence, per-clone value or embedding appears
in this log, and embeddings live only in the gitignored cache. This work is
Tier-2 supervision, not a Track B submission: the official Track B deliverable
is atomic complex structures assessed by CAPRI (`track_b/SPEC.md` §1).*
