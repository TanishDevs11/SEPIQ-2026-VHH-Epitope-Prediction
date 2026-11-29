"""G0 — spec and access gate.

Two jobs:

1. **Is the task specification resolved?** Parses the machine-readable status
   block in ``SPEC.md`` section 9 and checks that the fields the pipeline
   cannot proceed without -- task definition, evaluation metric, submission
   format -- are either sourced or manually filled in. ``UNKNOWN`` in any of
   them is a FAIL, because the alternative is building a submission writer on
   a guess.
2. **Is the data reachable?** Reports whether a token is present and, for
   ``--data-source hf``, whether the gated files can actually be listed. It
   does *not* FAIL on unapproved access: "awaiting review" is a status to
   report, so it is ``BLOCKED``, which lets the mock-mode pipeline continue.

G0 additionally surfaces the ``task_mismatch`` flag. When true, the released
training corpus's task is not the official Track B task, and that must be
loud in every gate report rather than buried in a markdown file -- it is the
single most important fact about this pipeline.

This gate never contacts the organisers' evaluation. It reads our own
``SPEC.md`` and, at most, lists files in a dataset we have been granted (or
denied) access to. Probing the evaluation is forbidden (CLAUDE.md rule 2).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .base import Gate, GateContext, GateResult, GateStatus, Measurement

# Vocabulary allowed in the SPEC.md status block. A value outside this set is
# a spec-authoring error and is reported as such rather than silently accepted.
RESOLVED_VALUES = {"FOUND", "FOUND_PARTIAL"}
UNRESOLVED_VALUES = {"UNKNOWN", "UNRESOLVED", "NOT_CONFIRMED", "CLOSED"}
KNOWN_VALUES = RESOLVED_VALUES | UNRESOLVED_VALUES

STATUS_BLOCK_PATTERN = re.compile(
    r"##\s*9\.\s*Machine-readable status block.*?```yaml\s*(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


def parse_spec_status(spec_path: Path) -> dict[str, Any]:
    """Extract SPEC.md's section-9 YAML block.

    Raises ``FileNotFoundError``/``ValueError`` rather than returning a default,
    because an unparseable spec must not look like a resolved one.
    """
    if not spec_path.exists():
        raise FileNotFoundError(f"SPEC.md not found at {spec_path}")
    text = spec_path.read_text(encoding="utf-8")
    match = STATUS_BLOCK_PATTERN.search(text)
    if not match:
        raise ValueError(
            f"{spec_path} has no parseable '## 9. Machine-readable status block' "
            "yaml fence. G0 cannot judge spec completeness without it."
        )
    parsed = yaml.safe_load(match.group(1))
    if not isinstance(parsed, dict):
        raise ValueError(f"{spec_path} section 9 did not parse to a mapping")
    return parsed


class G0SpecGate(Gate):
    gate_id = "g0_spec"
    name = "Spec & access"
    depends_on = ()
    # G0 runs before any data is loaded: it is what tells you whether loading
    # real data is even possible.
    needs_data = False

    def check(self, context: GateContext) -> GateResult:
        from ..io import HF_DATASET_ID, hf_token_present

        settings = context.gate_config(self.gate_id)
        required_fields = list(settings.get("required_spec_fields", []))

        result = GateResult(
            gate_id=self.gate_id,
            name=self.name,
            status=GateStatus.PASS,
            data_tag=context.data_tag,
            data_source=context.source,
        )

        # -- spec completeness ---------------------------------------------
        try:
            status_block = parse_spec_status(context.spec_path)
        except (FileNotFoundError, ValueError) as exc:
            result.status = GateStatus.FAIL
            result.messages.append(str(exc))
            return result

        unknown_vocabulary = {
            key: value
            for key, value in status_block.items()
            if isinstance(value, str) and value not in KNOWN_VALUES
        }
        if unknown_vocabulary:
            result.messages.append(
                "SPEC.md section 9 uses values outside the allowed vocabulary "
                f"({sorted(KNOWN_VALUES)}): {unknown_vocabulary}. Fix the spec."
            )
            result.measurements.append(
                Measurement(
                    "spec_vocabulary_valid", False, True, "==", GateStatus.FAIL
                )
            )

        unresolved: list[str] = []
        for field_name in required_fields:
            value = status_block.get(field_name, "UNKNOWN")
            resolved = isinstance(value, str) and value in RESOLVED_VALUES
            if not resolved:
                unresolved.append(f"{field_name}={value}")
            result.measurements.append(
                Measurement(
                    name=f"spec.{field_name}",
                    value=value,
                    threshold="FOUND or FOUND_PARTIAL",
                    comparison="",
                    status=GateStatus.PASS if resolved else GateStatus.FAIL,
                    note="required for the pipeline to proceed",
                )
            )

        if unresolved:
            result.messages.append(
                "Required spec fields are unresolved: "
                + ", ".join(unresolved)
                + ".\nFill them in manually in SPEC.md (with a source) or stop here. "
                "Do not build the submission writer on a guess."
            )

        # -- the task mismatch, reported loudly ----------------------------
        task_mismatch = bool(status_block.get("task_mismatch", False))
        result.measurements.append(
            Measurement(
                "spec.task_mismatch",
                task_mismatch,
                None,
                "",
                GateStatus.WARN if task_mismatch else GateStatus.PASS,
                "released corpus's task differs from the official deliverable",
            )
        )
        if task_mismatch:
            result.messages.append(
                "**TASK MISMATCH.** SPEC.md records that the official Track B "
                "deliverable (atomic complex structures, CAPRI/DockQ) is NOT the "
                "task the released training corpus supports (sequence -> binder). "
                "This pipeline builds the latter as Tier-2 supervision. The G7 "
                "submission gate FAILS by construction so no file can claim "
                "otherwise. See SPEC.md section 1."
            )

        # -- deadlines ------------------------------------------------------
        for field_name in ("track_b_deadline", "track_a_deadline", "deadline_extension"):
            if field_name in status_block:
                value = status_block[field_name]
                closed = value in {"CLOSED", "UNRESOLVED"}
                result.measurements.append(
                    Measurement(
                        f"spec.{field_name}",
                        value,
                        None,
                        "",
                        GateStatus.WARN if closed else GateStatus.PASS,
                        "informational; does not block the pipeline",
                    )
                )
        if status_block.get("track_b_deadline") == "CLOSED":
            result.messages.append(
                "Track B's published submission window has CLOSED "
                "(CAPRI R66 human prediction end 2026-11-20 23:59). SPEC.md "
                "section 6 records an unconfirmed organiser extension as "
                "UNRESOLVED; confirm it from the email before relying on it."
            )
        if status_block.get("capri_registration") == "NOT_CONFIRMED":
            result.messages.append(
                "CAPRI registration is NOT CONFIRMED and CAPRI registration is "
                "closed. Recorded as-is, not assumed."
            )

        # -- access ---------------------------------------------------------
        token = hf_token_present()
        result.measurements.append(
            Measurement(
                "hf_token_present",
                token,
                None,
                "",
                GateStatus.PASS if token else GateStatus.WARN,
                "read from $HF_TOKEN or the huggingface-cli cache; value never logged",
            )
        )

        access = self._probe_access(HF_DATASET_ID, token)
        result.details["hf_access"] = access
        result.measurements.append(
            Measurement(
                "hf_files_listable",
                access["listable"],
                None,
                "",
                GateStatus.PASS if access["listable"] else GateStatus.WARN,
                access["note"],
            )
        )
        if access["listable"]:
            result.measurements.append(
                self.measure_info("hf_n_files", access["n_files"])
            )

        # Only `--data-source hf` actually needs approved access. Mock mode is
        # unaffected, so blocking it would be wrong.
        if context.source == "hf" and not access["downloadable"]:
            result.status = GateStatus.BLOCKED
            result.messages.append(
                "Real-data access is not approved yet, so --data-source hf cannot "
                "proceed. Check https://huggingface.co/settings/gated-repos -> "
                "Access Requests. Mock mode runs today: "
                "make mock && python scripts/run_gates.py --data-source mock"
            )

        if unresolved or unknown_vocabulary:
            result.status = GateStatus.FAIL

        result.details["spec_status_block"] = status_block
        return result

    @staticmethod
    def _probe_access(dataset_id: str, token_present: bool) -> dict[str, Any]:
        """List the gated repo's files without downloading anything.

        Listing is permitted on a gated dataset even before approval (the Files
        tab says "You can list files but not access them"), so a successful
        listing does NOT imply download rights -- which is why ``listable`` and
        ``downloadable`` are reported separately.
        """
        outcome: dict[str, Any] = {
            "dataset_id": dataset_id,
            "listable": False,
            "downloadable": False,
            "n_files": 0,
            "files": [],
            "note": "",
        }
        try:
            from huggingface_hub import HfApi
        except ImportError:
            outcome["note"] = "huggingface_hub not installed"
            return outcome

        try:
            api = HfApi()
            info = api.dataset_info(dataset_id, files_metadata=False)
            names = [getattr(s, "rfilename", str(s)) for s in (info.siblings or [])]
            outcome["listable"] = True
            outcome["n_files"] = len(names)
            outcome["files"] = sorted(names)
            gated = bool(getattr(info, "gated", False))
            # `private`/`gated` metadata does not tell us whether OUR request is
            # approved, so the only honest test is whether a token exists AND
            # the repo reports no outstanding gate for us.
            outcome["downloadable"] = token_present and not gated
            outcome["note"] = (
                "listed; dataset is gated, so approval still governs download"
                if gated
                else "listed"
            )
        except Exception as exc:
            name = type(exc).__name__
            outcome["note"] = f"listing failed ({name}); offline or not authorised"
        return outcome
