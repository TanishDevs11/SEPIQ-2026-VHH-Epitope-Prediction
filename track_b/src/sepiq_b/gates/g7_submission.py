"""G7 — submission gate.

Validates a produced submission against the contract in ``SPEC.md`` section
10, and reports honestly when that is impossible.

Outcomes, in the order they are decided:

* **FAIL** -- the spec is unreadable; the config allows guessing a format
  (``allow_guessed_format: true`` is itself forbidden, CLAUDE.md rule 4); a
  file sits in the submission directory while the gate is blocked (it can
  only have been produced by guessing); the writer would emit while blocked;
  or, once unblocked, the produced files fail validation or do not exist.
* **BLOCKED** -- the contract has ``UNKNOWN`` fields, or the contract's
  ``artifact`` is not what this pipeline produces (``task_mismatch``). Nothing
  is broken; the gate cannot pass for a reason outside this repository.
  ``BLOCKED`` never counts as a pass and does not halt later gates.
* **PASS** -- the contract is resolved, the artifact matches, and every
  produced file validates.

The logic reads the spec, so the verdict changes with ``SPEC.md``, not with
this file: ``tests/test_gate_g7_submission.py`` fills in a fake spec and gets
PASS for a matching file and FAIL for a non-matching one.

Note the second BLOCKED reason. The official Track B artifact is 3D complex
coordinates scored by DockQ. This pipeline is a per-sequence classifier, so
even a fully known format leaves G7 BLOCKED (``SPEC.md`` §1).
"""

from __future__ import annotations

from pathlib import Path

from .. import TRACK_B_ROOT
from ..submit.validator import ContractError, load_contract, validate_submission
from ..submit.writer import PIPELINE_ARTIFACT, refusal_reasons
from .base import Gate, GateContext, GateResult, GateStatus, Measurement


def _submission_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))


class G7SubmissionGate(Gate):
    gate_id = "g7_submission"
    name = "Submission format"
    depends_on = ("g0_spec",)
    needs_data = False

    def check(self, context: GateContext) -> GateResult:
        from .g0_spec import parse_spec_status

        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)
        settings = context.gate_config(self.gate_id)

        try:
            status_block = parse_spec_status(context.spec_path)
            contract = load_contract(context.spec_path)
        except (FileNotFoundError, ValueError) as exc:  # ContractError is a ValueError
            result.status = GateStatus.FAIL
            result.messages.append(f"SPEC.md cannot be read as a submission contract: {exc}")
            return result

        allow_guess = bool(settings.get("allow_guessed_format", False))
        result.measurements.append(
            Measurement(
                "allow_guessed_format",
                allow_guess,
                False,
                "==",
                GateStatus.FAIL if allow_guess else GateStatus.PASS,
                "guessing a submission format is forbidden (CLAUDE.md rule 4)",
            )
        )

        result.measurements.append(
            self.measure_info("spec.submission_format", status_block.get("submission_format", "UNKNOWN"), "SPEC.md section 9")
        )
        result.measurements.append(self.measure_info("contract.container", contract.container, "SPEC.md section 10"))

        # -- reason 1: unresolved contract fields ---------------------------
        unresolved = contract.unresolved_fields()
        result.measurements.append(
            Measurement(
                "contract.unresolved_fields",
                unresolved,
                [],
                "==",
                GateStatus.BLOCKED if unresolved else GateStatus.PASS,
                "UNKNOWN in SPEC.md section 10; filling one in needs a source, not a guess",
            )
        )

        # -- reason 2: the deliverable is not what this pipeline makes ------
        mismatch = bool(status_block.get("task_mismatch")) or contract.artifact != PIPELINE_ARTIFACT
        result.measurements.append(
            Measurement(
                "contract.artifact",
                contract.artifact,
                PIPELINE_ARTIFACT,
                "==",
                GateStatus.BLOCKED if mismatch else GateStatus.PASS,
                "what the official deliverable is vs what this pipeline produces",
            )
        )
        blocked = bool(unresolved) or mismatch

        # -- the writer must agree with the gate ----------------------------
        reasons = refusal_reasons(context.spec_path)
        writer_consistent = (not blocked) or bool(reasons)
        result.measurements.append(
            Measurement(
                "writer_refuses_while_blocked",
                bool(reasons),
                True if blocked else None,
                "==" if blocked else "",
                GateStatus.PASS if writer_consistent else GateStatus.FAIL,
                "submit/writer.py must refuse to emit a Track B entry while G7 is blocked",
            )
        )

        # -- what is actually on disk ---------------------------------------
        directory = Path(str(settings.get("submission_dir", "artifacts/submission")))
        if not directory.is_absolute():
            directory = TRACK_B_ROOT / directory
        files = _submission_files(directory)

        if blocked:
            result.measurements.append(
                Measurement(
                    "files_in_submission_dir",
                    len(files),
                    0,
                    "==",
                    GateStatus.FAIL if files else GateStatus.PASS,
                    "while blocked, any file there could only have been produced by guessing",
                )
            )
            why: list[str] = []
            if unresolved:
                why.append(
                    "the submission contract in SPEC.md section 10 has UNKNOWN fields: "
                    + ", ".join(f"`{f}`" for f in unresolved)
                )
            if mismatch:
                why.append(
                    f"the official artifact is `{contract.artifact}` (3D complex coordinates "
                    f"scored by DockQ) and this pipeline produces `{PIPELINE_ARTIFACT}`, so no "
                    "file it makes can satisfy the contract even once the format is known"
                )
            result.messages.append(
                "**BLOCKED, not failed.** G7 cannot pass for reasons outside this repository: "
                + "; and ".join(why)
                + ". The writer refuses to emit, and later gates still run."
            )
            return result

        # -- unblocked: validate for real ------------------------------------
        try:
            report = validate_submission(files, contract)
        except ContractError as exc:  # pragma: no cover - guarded by `unresolved` above
            result.status = GateStatus.FAIL
            result.messages.append(str(exc))
            return result

        result.measurements.append(self.measure_info("n_submission_files", len(files), str(directory.name)))
        failures = report.failures
        result.measurements.append(
            Measurement(
                "validation_failures",
                len(failures),
                0,
                "<=",
                GateStatus.FAIL if failures or not report.findings else GateStatus.PASS,
                f"{len(report.findings)} checks run",
            )
        )
        result.details["findings"] = [
            {"check": f.check, "ok": f.ok, "detail": f.detail, "path": f.path} for f in report.findings
        ]
        for failure in failures[:20]:
            where = f" ({failure.path})" if failure.path else ""
            result.messages.append(f"`{failure.check}` failed{where}: {failure.detail}")
        return result
