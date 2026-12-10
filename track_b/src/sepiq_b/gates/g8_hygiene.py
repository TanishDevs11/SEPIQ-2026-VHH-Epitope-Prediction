"""G8 — repo hygiene & licence gate.

A first-class gate over the checks that already guard every commit. All the
logic lives in :mod:`sepiq_b.hygiene` -- the same functions the pre-commit
hook and ``tests/test_hygiene.py`` call -- so the three can never drift. This
module only runs them and reports one measurement per rule.

What it asserts:

* **Tracked files** -- no data-shaped extension and nothing over 5 MB under
  ``track_b/``; no Hugging Face (``hf_...``, ``hf_oauth_...``) or generic
  ``oauth-...`` token shape anywhere in the repository.
* **History** -- no data-shaped path under ``track_b/`` was ever committed on
  any ref (names only; a deleted file is still published).
* **Ignore rules** -- the required ``.gitignore`` entries are present *and*
  effective (probe paths are ignored), and nothing under an ignored data
  directory is tracked anyway.
* **Sequences** -- no sequence-shaped run in ``track_b/reports/`` at all, and
  none in other tracked files outside an explicit, commented allowlist of
  synthetic fixtures. When the real corpus is loaded, every run found
  (allowlisted files included) is checked for exact membership in it.
* **Licence notice** -- ``track_b/README.md`` carries the data-use notice and
  the SEPIQ/COGNANO acknowledgement.
* **Track A untouched** -- against a recorded baseline SHA, not ``main``
  (see the limitation message the gate prints).
"""

from __future__ import annotations

from collections import Counter

from .. import REPO_ROOT, TRACK_B_ROOT
from ..hygiene import (
    MIN_SEQUENCE_RUN,
    SEQUENCE_ALLOWLIST,
    check_gitignore,
    check_gitignore_effective,
    check_readme_notice,
    check_track_a_untouched,
    history_data_paths,
    scan_paths,
    scan_sequence_runs,
    tracked_paths,
)
from .base import Gate, GateContext, GateResult, GateStatus, Measurement


def _count(name: str, value: int, note: str, status_if_bad: GateStatus = GateStatus.FAIL) -> Measurement:
    return Measurement(name, value, 0, "==", status_if_bad if value else GateStatus.PASS, note)


class G8HygieneGate(Gate):
    gate_id = "g8_hygiene"
    name = "Repo hygiene & licence"
    depends_on = ()
    # Uses the corpus for the exact-membership check when it is loaded, but
    # never forces a load: hygiene must be checkable without gated access.
    needs_data = False

    def check(self, context: GateContext) -> GateResult:
        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)
        settings = context.gate_config(self.gate_id)
        repo = REPO_ROOT

        # -- tracked files: extensions, size, token shapes ------------------
        all_tracked = tracked_paths(repo, ".")
        track_b_tracked = [p for p in all_tracked if str(p).replace("\\", "/").startswith("track_b/")]
        scan = scan_paths(all_tracked, repo)
        kinds = Counter(v.kind for v in scan.violations)
        result.measurements.append(self.measure_info("tracked_files_scanned", len(all_tracked), f"{len(track_b_tracked)} under track_b/"))
        result.measurements.append(_count("tracked_data_extension_files", kinds["data-extension"], "track_b/ only"))
        result.measurements.append(_count("tracked_files_over_5mb", kinds["large-file"], "track_b/ only"))
        result.measurements.append(_count("token_shaped_strings", kinds["token-shape"], "hf_, hf_oauth_, oauth- shapes; whole repo"))

        # -- history ----------------------------------------------------------
        history = history_data_paths(repo)
        result.measurements.append(_count("data_paths_ever_committed", len(history), "all refs, names only"))

        # -- ignore rules -----------------------------------------------------
        present = check_gitignore(repo)
        effective = check_gitignore_effective(repo)
        result.measurements.append(_count("gitignore_missing_entries", len(present.violations), "track_b/data|artifacts|cache"))
        result.measurements.append(_count("gitignore_ineffective_or_bypassed", len(effective.violations), "probe paths not ignored, or files force-added"))

        # -- sequences ----------------------------------------------------------
        seq_scan, runs = scan_sequence_runs(track_b_tracked, repo)
        reports_violations = [v for v in seq_scan.violations if v.path.startswith("track_b/reports/")]
        other_violations = [v for v in seq_scan.violations if not v.path.startswith("track_b/reports/")]
        result.measurements.append(_count("sequence_runs_in_reports", len(reports_violations), f"runs of >= {MIN_SEQUENCE_RUN} aa; no allowlist"))
        result.measurements.append(
            _count(
                "sequence_runs_outside_allowlist",
                len(other_violations),
                f"allowlisted synthetic fixtures: {len(SEQUENCE_ALLOWLIST)}",
            )
        )
        dataset = context.dataset
        if dataset is not None and not getattr(dataset, "is_mock", True):
            sequences = set(dataset.frame[context.schema.column("sequence")].astype(str))
            matches = sum(run in sequences for run in runs)
            result.measurements.append(_count("dataset_sequences_in_tracked_files", matches, f"exact match of {len(runs)} run(s) against the real corpus"))
        else:
            result.measurements.append(
                self.measure_info(
                    "dataset_sequences_in_tracked_files",
                    "not checked",
                    "needs the real corpus loaded; the shape rules above still apply",
                )
            )
        for violation in (reports_violations + other_violations)[:10]:
            result.messages.append(f"{violation.path}: {violation.detail}")

        # -- licence notice -----------------------------------------------------
        notice = check_readme_notice(repo)
        result.measurements.append(_count("readme_notice_problems", len(notice.violations), "SEPIQ / COGNANO / not redistribute"))

        # -- Track A untouched --------------------------------------------------
        baseline = str(settings.get("track_a_baseline_sha", "")).strip()
        is_ancestor = bool(baseline) and _ancestor(repo, baseline)
        if is_ancestor:
            untouched = check_track_a_untouched(repo, baseline)
            result.measurements.append(_count("track_a_files_changed_since_baseline", len(untouched.violations), f"vs {baseline[:12]} (pre-Track-B)"))
            for violation in untouched.violations[:10]:
                result.messages.append(str(violation))
        else:
            result.measurements.append(
                Measurement(
                    "track_a_files_changed_since_baseline",
                    "not checked",
                    None,
                    "",
                    GateStatus.WARN,
                    f"baseline {baseline[:12] or '(unset)'} is not in this clone's history (shallow clone?)",
                )
            )
        result.messages.append(
            "Track A check scope: `check_track_a_untouched` used to diff against `main`, which "
            "passes trivially now that track_b is merged. This gate compares against the "
            f"recorded pre-Track-B baseline `{baseline[:12]}` instead "
            "(`gates.g8_hygiene.track_a_baseline_sha`). It proves Track A is byte-identical to "
            "its state before Track B began; if Track A is ever changed on purpose, the "
            "baseline must be advanced deliberately."
        )

        # -- the hook --------------------------------------------------------
        hook = REPO_ROOT / ".git" / "hooks" / "pre-commit"
        installed = hook.is_file() and "pre_commit_guard" in hook.read_text(encoding="utf-8", errors="ignore")
        warn = bool(settings.get("warn_if_hook_missing", True))
        result.measurements.append(
            Measurement(
                "pre_commit_hook_installed",
                installed,
                True,
                "==",
                GateStatus.PASS if installed or not warn else GateStatus.WARN,
                "run `make hooks`; this gate re-runs the hook's rules regardless",
            )
        )
        result.details["sequence_allowlist"] = dict(SEQUENCE_ALLOWLIST)
        result.details["history_data_paths"] = history[:20]
        result.details["track_b_root"] = TRACK_B_ROOT.name
        return result


def _ancestor(repo, sha: str) -> bool:
    import subprocess

    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "HEAD"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    return completed.returncode == 0

