"""Run the Track B gates in order, halting on the first FAIL.

    python scripts/run_gates.py --data-source mock
    python scripts/run_gates.py --data-source hf
    python scripts/run_gates.py --only g1_schema g2_labels      # diagnostics
    python scripts/run_gates.py --continue-on-fail              # diagnostics

Halting on the first FAIL is the point: a performance number measured on a
leaking split is worse than no number, because it looks like evidence. The
``--continue-on-fail`` flag exists so you can see the whole picture while
debugging, and it marks the report accordingly so a full run and a diagnostic
run cannot be confused.

Results go to ``reports/gates.json`` (machine-readable, one entry per gate)
and ``reports/gates.md`` (human summary with each measured value next to its
threshold). Both are aggregate-only and safe to commit.

Only FAIL halts. A BLOCKED gate (cannot pass for a reason outside this
repository, e.g. G7 while SPEC.md's submission contract has UNKNOWN fields) is
reported and the run continues, so G8 and G9 still produce their evidence.

Exit codes:
  0  no FAIL, and every BLOCKED gate is in ACKNOWLEDGED_BLOCKED below
  1  a gate FAILED (the run halted there)
  2  a gate is BLOCKED and NOT acknowledged (a new block nobody has signed
     off, e.g. G0 when Hugging Face access is refused), or any BLOCKED gate
     under --strict-blocked
  3  the run could not start

An acknowledged block is still reported as BLOCKED everywhere -- gates.json,
gates.md, this script's summary, the README table -- and never counts as a
pass. The exit code exists so that a known, permanent block does not turn
every CI run red (and so stop being read), while a new one still does.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TRACK_B_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK_B_ROOT / "src"))

from sepiq_b import load_pipeline_config, load_schema  # noqa: E402
from sepiq_b.gates import (  # noqa: E402
    GATE_SEQUENCE,
    GATES_BY_ID,
    GateContext,
    GateResult,
    GateStatus,
    write_gate_reports,
)
from sepiq_b.io import DataSourceError, load_dataset  # noqa: E402
from sepiq_b.reproducibility import seed_everything  # noqa: E402

# Gates whose BLOCKED status is known, permanent and signed off, each with the
# reason. Listing a gate here changes only the exit code; it never makes the
# gate pass. Add an entry only with a reason a reader can check, never to get
# a clean exit code (CLAUDE.md rule 11).
ACKNOWLEDGED_BLOCKED: dict[str, str] = {
    "g7_submission": (
        "the official deliverable is DockQ-scored 3D complex coordinates and this "
        "pipeline produces per-sequence probabilities (SPEC.md sections 1 and 10)"
    ),
}

STATUS_GLYPH = {
    GateStatus.PASS: "PASS",
    GateStatus.WARN: "WARN",
    GateStatus.BLOCKED: "BLOCKED",
    GateStatus.SKIPPED: "SKIP",
    GateStatus.FAIL: "FAIL",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__ or "",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-source",
        choices=("mock", "hf"),
        default="mock",
        help="mock = synthetic corpus (default); hf = the real gated dataset",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="GATE_ID",
        help="run only these gates (diagnostics; dependencies are NOT run for you)",
    )
    parser.add_argument(
        "--continue-on-fail",
        action="store_true",
        help="keep going after a FAIL (diagnostics only; the report says so)",
    )
    parser.add_argument(
        "--strict-blocked",
        action="store_true",
        help="exit 2 on ANY blocked gate, acknowledged or not",
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="override reports/gates.json"
    )
    parser.add_argument(
        "--md-out", type=Path, default=None, help="override reports/gates.md"
    )
    return parser.parse_args(argv)


def select_gates(only: list[str] | None) -> list[type]:
    if not only:
        return list(GATE_SEQUENCE)
    unknown = [gate_id for gate_id in only if gate_id not in GATES_BY_ID]
    if unknown:
        raise SystemExit(
            f"Unknown gate id(s): {unknown}. Registered: {sorted(GATES_BY_ID)}"
        )
    # Preserve the canonical order even if the user lists them out of order.
    return [cls for cls in GATE_SEQUENCE if cls.gate_id in set(only)]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected = select_gates(args.only)

    schema = load_schema()
    config = load_pipeline_config()
    context = GateContext(source=args.data_source, schema=schema, config=config)
    # Fix every global RNG before any gate runs; G9 reports what was seeded.
    context.cache["seed_record"] = seed_everything(int(config.get("seed", 0)), config)

    notes: list[str] = []
    if args.only:
        notes.append(
            "> **Partial run.** Only "
            + ", ".join(f"`{cls.gate_id}`" for cls in selected)
            + " were run; the others were not evaluated and their absence is not a PASS."
        )
    if args.continue_on_fail:
        notes.append(
            "> **Diagnostic run** (`--continue-on-fail`): execution did not halt at "
            "the first FAIL, so later gates may have run on data an earlier gate "
            "rejected. Do not treat these results as authorising anything."
        )

    # Load data once, if any selected gate needs it.
    if any(cls.needs_data for cls in selected):
        try:
            context.dataset = load_dataset(args.data_source, schema=schema)
        except DataSourceError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            # A gated-access refusal on --data-source hf is the expected state,
            # not a crash: report G0 as BLOCKED and exit non-zero.
            blocked = GateResult(
                gate_id="g0_spec",
                name="Spec & access",
                status=GateStatus.BLOCKED,
                messages=[str(exc)],
                data_source=args.data_source,
                data_tag="UNAVAILABLE",
            )
            write_gate_reports([blocked], args.json_out, args.md_out, "\n".join(notes))
            return 2 if args.data_source == "hf" else 3

    tag = context.data_tag
    # ASCII only in console output: the default Windows console codepage
    # mangles non-ASCII punctuation, and this line is the first thing a user
    # sees. The markdown report is UTF-8 and may use whatever it likes.
    print(f"\nTrack B gates - source: {args.data_source}  data: {tag}")
    if tag == "MOCK":
        print("  [MOCK] synthetic corpus; every number below is a smoke test.")
    print("-" * 72)

    results: list[GateResult] = []
    exit_code = 0
    blocked: list[str] = []

    for gate_class in selected:
        gate = gate_class()
        try:
            result = gate.run(context)
        except Exception as exc:  # a gate raising is itself a gate failure
            result = GateResult(
                gate_id=gate.gate_id,
                name=gate.name,
                status=GateStatus.FAIL,
                messages=[f"gate raised {type(exc).__name__}: {exc}"],
                data_hash=context.data_hash,
                data_tag=context.data_tag,
                data_source=context.source,
                depends_on=list(gate.depends_on),
            )
        results.append(result)

        print(f"  {STATUS_GLYPH[result.status]:<8} {result.gate_id:<20} {result.name}")
        for message in result.messages:
            for line in message.splitlines():
                print(f"           | {line}")

        if result.status is GateStatus.FAIL:
            exit_code = 1
            if not args.continue_on_fail:
                remaining = [c.gate_id for c in selected[selected.index(gate_class) + 1 :]]
                if remaining:
                    print(
                        f"\n  Halting at the first FAIL. Not run: {', '.join(remaining)}"
                    )
                    notes.append(
                        "> Run halted at the first FAIL. Not run: "
                        + ", ".join(f"`{g}`" for g in remaining)
                    )
                break
        elif result.status is GateStatus.BLOCKED:
            blocked.append(result.gate_id)

    print("-" * 72)
    json_path, md_path = write_gate_reports(
        results, args.json_out, args.md_out, "\n".join(notes)
    )
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status.value] = counts.get(result.status.value, 0) + 1
    summary = "  ".join(f"{status}={count}" for status, count in sorted(counts.items()))
    print(f"  {summary}")
    unacknowledged = [
        g for g in blocked if args.strict_blocked or g not in ACKNOWLEDGED_BLOCKED
    ]
    for gate_id in blocked:
        if gate_id in unacknowledged:
            print(f"  BLOCKED, not acknowledged (exit 2): {gate_id}")
        else:
            print(
                f"  BLOCKED, acknowledged (not a pass; exit unaffected): {gate_id} -- "
                f"{ACKNOWLEDGED_BLOCKED[gate_id]}"
            )
    if exit_code == 0 and unacknowledged:
        exit_code = 2
    print(f"  reports -> {json_path.name}, {md_path.name}  (in {json_path.parent})")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
