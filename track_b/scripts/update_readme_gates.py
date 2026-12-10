"""Regenerate the Track B gate-progress block in the root README.

    python scripts/run_gates.py --data-source hf
    python scripts/update_readme_gates.py
    python scripts/update_readme_gates.py --check     # exit 1 if stale

Rewrites only the text between ``<!-- TRACK_B_GATES_START -->`` and
``<!-- TRACK_B_GATES_END -->``; every byte outside the markers is preserved.
Running it twice in a row changes nothing (idempotent).

Every number comes from two sources, never typed by hand:

* ``reports/gates.json`` -- the statuses and measured values of the last run.
  The script **refuses** a MOCK run: a README progress table built from
  synthetic data would read as evidence about the task.
* ``GATE_SEQUENCE`` -- which gates are implemented. A planned gate that is not
  in the registry is "Remaining", whatever any older README text says.

The planned gate list (G0-G9) mirrors ``track_b/README.md`` and the gate keys
in ``configs/pipeline.yaml``. A planned gate missing from the registry is shown
as Remaining with its ``remaining_reason``; every other row's text is built
from the measured values in gates.json.

States: Completed (PASS or WARN), Blocked (implemented, correct, cannot pass
for a reason outside the repository -- never a pass, never a halt), Failed,
Remaining (not implemented), Not run (implemented, absent from the run).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

TRACK_B_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRACK_B_ROOT.parent
DEFAULT_GATES_JSON = TRACK_B_ROOT / "reports" / "gates.json"
DEFAULT_README = REPO_ROOT / "README.md"

START_MARKER = "<!-- TRACK_B_GATES_START -->"
END_MARKER = "<!-- TRACK_B_GATES_END -->"

COMPLETED = "✅ Completed"
BLOCKED = "⛔ Blocked"
FAILED = "❌ Failed"
REMAINING = "⏳ Remaining"
NOT_RUN = "⏳ Not run"

BAR_FULL = "█"
BAR_BLOCKED = "▒"
BAR_EMPTY = "░"


class RefuseError(RuntimeError):
    """The inputs are not fit to publish (MOCK data, missing markers, ...)."""


# --------------------------------------------------------------------------
# Planned gates. Order is the README row order.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannedGate:
    gate_id: str
    label: str
    name: str
    # Why the gate is not implemented; ``gates`` is the parsed gates.json so
    # the reason can quote live values (e.g. G0's submission-format status).
    remaining_reason: Callable[[dict[str, dict[str, Any]]], str] | None = None


PLANNED_GATES: tuple[PlannedGate, ...] = (
    PlannedGate("g0_spec", "G0", "Spec & access"),
    PlannedGate("g1_schema", "G1", "Schema & integrity"),
    PlannedGate("g2_labels", "G2", "Label consistency & leakage"),
    PlannedGate("g3_splits", "G3", "Split integrity"),
    PlannedGate("g4_sanity", "G4", "Sanity & null models"),
    PlannedGate("g5_performance", "G5", "Performance"),
    PlannedGate("g6_calibration", "G6", "Calibration & robustness"),
    PlannedGate("g7_submission", "G7", "Submission format"),
    PlannedGate("g8_hygiene", "G8", "Repo hygiene & licence"),
    PlannedGate("g9_reproducibility", "G9", "Reproducibility & provenance"),
)


# --------------------------------------------------------------------------
# "What it measured" for implemented gates, built from gates.json values.
# A template that cannot be filled (a measurement renamed or missing) falls
# back to listing the gate's flagged measurements, so the row never lies.
# --------------------------------------------------------------------------


def _measurements(gate: dict[str, Any]) -> dict[str, Any]:
    return {m["name"]: m.get("value") for m in gate.get("measurements", [])}


def _flagged(gate: dict[str, Any]) -> list[str]:
    return [
        m["name"] for m in gate.get("measurements", []) if m.get("status") in ("WARN", "BLOCKED", "FAIL")
    ]


def _g0(m: dict[str, Any]) -> str:
    bits = []
    if m["spec.task_mismatch"]:
        bits.append("task mismatch (released corpus ≠ official deliverable)")
    bits.append(f"Track B window `{m['spec.track_b_deadline']}`")
    bits.append(f"HF access {'OK' if m['hf_files_listable'] else 'FAILED'}")
    return "; ".join(bits)


def _g1(m: dict[str, Any]) -> str:
    return (
        f"{m['n_rows']:,} × {m['n_columns']}; {m['n_columns_renamed_from_card']} card columns "
        f"renamed in the files; {m['n_cluster_size_mismatches']:,} `Cluster_size` mismatches"
    )


def _g2(m: dict[str, Any]) -> str:
    return (
        f"`label` reproducible from the two IE-score columns at "
        f"**{m['label_agreement_rate'] * 100:.4f}%** (they stay forbidden as features); "
        f"read-count-only AUROC {m['total_only_auroc']:.3f}"
    )


def _g3(m: dict[str, Any]) -> str:
    near = m["fraction_validation_rows_with_near_identical_training_neighbour"]
    return (
        f"{m['shared_clusters_across_folds']} shared groups, "
        f"{m['shared_sequences_across_folds']} shared sequences, "
        f"**{near:.1%} near-duplicates**; MinHash proxy max {m['max_identity_proxy']:.3f}"
    )


def _g4(m: dict[str, Any]) -> str:
    return (
        f"shuffled-label AUROC {m['shuffled_label_mean_auroc']:.4f}; "
        f"strongest baseline {m['strongest_baseline']}"
    )


def _g5(m: dict[str, Any]) -> str:
    return (
        f"AUPRC {m['model_auprc']:.4f}, margin +{m['margin_over_strongest_baseline']:.4f} "
        f"over the strongest baseline; fold std {m['fold_std']:.4f}"
    )


def _g6(m: dict[str, Any]) -> str:
    return (
        f"ECE {m['ece_before']:.4f} → {m['ece_after']:.4f} ({m['calibration_method']}); "
        f"max subgroup lift drop {m['max_relative_auprc_lift_drop']:.0%}"
    )


def _g7(m: dict[str, Any]) -> str:
    unresolved = m["contract.unresolved_fields"]
    artifact = m["contract.artifact"]
    if "validation_failures" in m:
        return f"{m['n_submission_files']} file(s) validated against SPEC.md §10; {m['validation_failures']} check(s) failed"
    bits = []
    if unresolved:
        bits.append("SPEC.md §10 contract has `UNKNOWN` " + ", ".join(f"`{f}`" for f in unresolved))
    if artifact != "per_sequence_probability":
        bits.append(
            f"deliverable is `{artifact}` (3D coordinates, DockQ) and this pipeline makes per-sequence "
            "probabilities, so it stays blocked even once the format is known"
        )
    bits.append("writer refuses" if m["writer_refuses_while_blocked"] else "**writer would emit**")
    return "; ".join(bits)


def _g8(m: dict[str, Any]) -> str:
    dataset = m["dataset_sequences_in_tracked_files"]
    dataset_text = (
        f"{dataset} exact dataset-sequence matches" if isinstance(dataset, int) else "dataset match not checked"
    )
    track_a = m["track_a_files_changed_since_baseline"]
    return (
        f"{m['tracked_files_scanned']} tracked files: {m['tracked_data_extension_files']} data files, "
        f"{m['tracked_files_over_5mb']} over 5 MB, {m['token_shaped_strings']} token shapes; "
        f"{m['data_paths_ever_committed']} data paths in history; `.gitignore` "
        f"{'present and effective' if not (m['gitignore_missing_entries'] or m['gitignore_ineffective_or_bypassed']) else '**broken**'}; "
        f"{m['sequence_runs_in_reports']} sequence runs in reports, {dataset_text}; "
        f"Track A files changed since pre-Track-B baseline: {track_a}"
    )


def _g9(m: dict[str, Any]) -> str:
    digests = [v for k, v in m.items() if k.startswith("raw_sha256_matches.")]
    oof = m.get("oof_max_abs_difference")
    oof_text = f"OOF rerun max abs diff {oof:g}" + (" (bit-for-bit)" if oof == 0 else "") if isinstance(oof, (int, float)) else "OOF rerun not verified"
    if digests:
        digest_text = f"raw SHA-256 matches {sum(d is True for d in digests)}/{len(digests)} records"
    else:
        digest_text = "raw digest " + ("matches its record" if m.get("raw_data_sha256_matches_record") is True else "not verified")
    return (
        f"{oof_text}; {digest_text}; {len(m['pinned_version_mismatches'])} version-pin mismatches; "
        f"seed {m['seed']}, LightGBM deterministic; licence: provenance recorded, "
        f"{m['licence.evaluation_endpoints_in_code']} held-out-target URLs in code"
    )


SUMMARISERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "g0_spec": _g0,
    "g1_schema": _g1,
    "g2_labels": _g2,
    "g3_splits": _g3,
    "g4_sanity": _g4,
    "g5_performance": _g5,
    "g6_calibration": _g6,
    "g7_submission": _g7,
    "g8_hygiene": _g8,
    "g9_reproducibility": _g9,
}


def describe(gate: dict[str, Any]) -> str:
    summariser = SUMMARISERS.get(gate["gate_id"])
    if summariser is not None:
        try:
            text = summariser(_measurements(gate))
        except (KeyError, TypeError, ValueError):
            text = ""
        if text:
            flagged = _flagged(gate)
            if flagged and gate.get("status") in ("WARN", "FAIL") and gate["gate_id"] != "g7_submission":
                text += f" — flagged: {', '.join(f'`{f}`' for f in flagged)}"
            return text
    flagged = _flagged(gate)
    return "flagged: " + ", ".join(f"`{f}`" for f in flagged) if flagged else "all measurements within thresholds"


# --------------------------------------------------------------------------
# Counting and rendering.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    label: str
    name: str
    state: str
    status: str
    what: str


@dataclass(frozen=True)
class Counts:
    planned: int
    implemented: int
    completed: int
    passed: int
    warned: int
    blocked: int
    failed: int
    not_run: int
    remaining: int


def load_gates_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tags = {str(data.get("data_tag", "")).upper()}
    tags |= {str(g.get("data_tag", "")).upper() for g in data.get("gates", []) if g.get("data_tag")}
    if not data.get("data_tag") or "MOCK" in tags:
        raise RefuseError(
            f"{path} is a MOCK run (data_tag={sorted(tags)}). Re-run "
            "`python scripts/run_gates.py --data-source hf` first; a progress table "
            "built from synthetic data would read as evidence about the task."
        )
    return data


def build_rows(data: dict[str, Any], implemented_ids: list[str]) -> tuple[list[Row], Counts]:
    gates = {g["gate_id"]: g for g in data.get("gates", [])}
    implemented = set(implemented_ids)
    planned_ids = {p.gate_id for p in PLANNED_GATES}
    unknown = implemented - planned_ids
    if unknown:
        raise RefuseError(f"GATE_SEQUENCE has gates missing from PLANNED_GATES: {sorted(unknown)}")

    rows: list[Row] = []
    passed = warned = blocked = failed = not_run = remaining = 0
    for plan in PLANNED_GATES:
        if plan.gate_id not in implemented:
            remaining += 1
            reason = plan.remaining_reason(gates) if plan.remaining_reason else "not implemented yet"
            rows.append(Row(plan.label, plan.name, REMAINING, "—", reason))
            continue
        gate = gates.get(plan.gate_id)
        if gate is None:
            not_run += 1
            rows.append(Row(plan.label, plan.name, NOT_RUN, "—", "implemented but absent from the last run"))
            continue
        status = str(gate.get("status", "")).upper()
        if status == "PASS":
            passed += 1
            state = COMPLETED
        elif status == "WARN":
            warned += 1
            state = COMPLETED
        elif status == "BLOCKED":
            blocked += 1
            state = BLOCKED
        elif status == "FAIL":
            failed += 1
            state = FAILED
        else:  # SKIPPED: ran but did not complete
            not_run += 1
            state = NOT_RUN
        rows.append(Row(plan.label, gate.get("name", plan.name), state, status or "—", describe(gate)))

    counts = Counts(
        planned=len(PLANNED_GATES),
        implemented=len(implemented),
        completed=passed + warned,
        passed=passed,
        warned=warned,
        blocked=blocked,
        failed=failed,
        not_run=not_run,
        remaining=remaining,
    )
    return rows, counts


def _escape(cell: str) -> str:
    return cell.replace("|", "\\|").replace("\n", " ")


def render_block(data: dict[str, Any], rows: list[Row], counts: Counts) -> str:
    run = str(data.get("generated_utc", "unknown")).replace("T", " ").replace("Z", " UTC")
    tag = data.get("data_tag", "?")
    summary = (
        f"**Gates: {counts.implemented} of {counts.planned} implemented · "
        f"{counts.passed} PASS · {counts.warned} WARN · {counts.blocked} BLOCKED · {counts.failed} FAIL · "
        f"{counts.remaining} not implemented**"
    )
    if counts.not_run:
        summary += f" · {counts.not_run} implemented but not completed"
    bar = (
        BAR_FULL * counts.completed
        + BAR_BLOCKED * counts.blocked
        + BAR_EMPTY * (counts.planned - counts.completed - counts.blocked)
    )
    bar_text = f"{counts.completed}/{counts.planned} completed"
    if counts.blocked:
        bar_text += f" · {counts.blocked} blocked"

    lines = [
        START_MARKER,
        "<!-- Generated by track_b/scripts/update_readme_gates.py from track_b/reports/gates.json"
        " and GATE_SEQUENCE. Do not edit by hand. -->",
        "",
        summary,
        f"(real-data run {run}, `data_tag: {tag}`)",
        "",
        f"`{bar}` {bar_text}",
        "",
        "| Gate | Name | State | Status | What it measured / why |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        status = f"`{r.status}`" if r.status != "—" else "—"
        lines.append(
            f"| {r.label} | {_escape(r.name)} | {r.state} | {status} | {_escape(r.what)} |"
        )
    lines += [
        "",
        f"- **{COMPLETED}**: implemented and run on real data with status `PASS` or `WARN`.",
        f"- **{BLOCKED}**: implemented and correct, but cannot pass for a reason outside this "
        "repository (status `BLOCKED`). Never counted as a pass, and it does not halt later gates.",
        f"- **{FAILED}**: implemented, status `FAIL`. A FAIL halts the gate run.",
        f"- **{REMAINING}**: not implemented as a gate yet; the last column says why.",
        "",
        "A `WARN` means the gate ran and found something worth knowing, not that it failed. "
        "A `BLOCKED` gate is not a failure either, but it is not a pass.",
        "",
        "How to refresh (from `track_b/`): `python scripts/run_gates.py --data-source hf`, "
        "then `python scripts/update_readme_gates.py`.",
        END_MARKER,
    ]
    return "\n".join(lines)


def replace_block(readme: str, block: str) -> str:
    if readme.count(START_MARKER) != 1 or readme.count(END_MARKER) != 1:
        raise RefuseError(
            f"README must contain exactly one {START_MARKER} and one {END_MARKER}"
        )
    start = readme.index(START_MARKER)
    end = readme.index(END_MARKER) + len(END_MARKER)
    if end <= start:
        raise RefuseError("end marker precedes start marker")
    return readme[:start] + block + readme[end:]


def implemented_gate_ids() -> list[str]:
    sys.path.insert(0, str(TRACK_B_ROOT / "src"))
    from sepiq_b.gates import GATE_SEQUENCE  # noqa: PLC0415

    return [cls.gate_id for cls in GATE_SEQUENCE]


def update(readme_path: Path, gates_json: Path, implemented_ids: list[str]) -> tuple[bool, Counts]:
    """Rewrite the block; return (changed, counts). Raises RefuseError."""
    data = load_gates_json(gates_json)
    rows, counts = build_rows(data, implemented_ids)
    # newline="" keeps line endings byte-identical outside the markers.
    with readme_path.open(encoding="utf-8", newline="") as fh:
        original = fh.read()
    newline = "\r\n" if "\r\n" in original else "\n"
    block = render_block(data, rows, counts).replace("\n", newline)
    updated = replace_block(original, block)
    if updated == original:
        return False, counts
    with readme_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(updated)
    return True, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument("--gates-json", type=Path, default=DEFAULT_GATES_JSON)
    parser.add_argument("--check", action="store_true", help="exit 1 if the README block is stale; write nothing")
    args = parser.parse_args(argv)

    try:
        if args.check:
            data = load_gates_json(args.gates_json)
            rows, counts = build_rows(data, implemented_gate_ids())
            text = args.readme.read_text(encoding="utf-8")
            stale = replace_block(text, render_block(data, rows, counts)) != text
            print("stale" if stale else "up to date")
            return 1 if stale else 0
        changed, counts = update(args.readme, args.gates_json, implemented_gate_ids())
    except RefuseError as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2
    print(
        f"{'updated' if changed else 'unchanged'}: {counts.implemented}/{counts.planned} implemented, "
        f"{counts.passed} PASS, {counts.warned} WARN, {counts.blocked} BLOCKED, {counts.failed} FAIL, "
        f"{counts.remaining} remaining"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
