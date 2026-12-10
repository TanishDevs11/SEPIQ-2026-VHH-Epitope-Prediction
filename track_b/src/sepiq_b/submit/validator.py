"""Validate a produced submission against the contract recorded in ``SPEC.md``.

The contract is the YAML block in ``SPEC.md`` section 10. Nothing about the
format is hard-coded here: the filename pattern, container, record structure,
model or row counts, target IDs and value ranges all come from that block. A
field whose value is the literal ``UNKNOWN`` is *unresolved*, and an
unresolved contract cannot be validated against -- the G7 gate reports it as
``BLOCKED`` and :mod:`sepiq_b.submit.writer` refuses to emit anything.

Two containers are understood, because they are the two shapes this challenge
uses:

* ``pdb`` -- the CAPRI shape (Track B): one file per target, a ``HEADER``
  record naming the target, ``MODEL``/``ENDMDL``-delimited models, ``TER``
  chain terminators, a final ``END``.
* ``csv`` -- a tabular shape (Track A's family): exact columns, an ID column
  whose values must equal the official target ID set, typed value columns
  with ranges.

Once every contract field is filled in with a sourced value, validation
returns real pass/fail findings with no code change -- the gate flips from
``BLOCKED`` to ``PASS``/``FAIL`` on its own.

CLI (used by ``make submit-check``)::

    python -m sepiq_b.submit.validator --check-spec
    python -m sepiq_b.submit.validator --check-spec --submission FILE [FILE ...]
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

UNKNOWN = "UNKNOWN"

CONTRACT_BLOCK_PATTERN = re.compile(
    r"##\s*10\.\s*Machine-readable submission contract.*?```yaml\s*(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

#: Keys every contract needs, and the extra keys each container needs. A
#: missing key is treated exactly like ``UNKNOWN``.
COMMON_KEYS = ("artifact", "container", "filename_pattern", "target_ids")
CONTAINER_KEYS: dict[str, tuple[str, ...]] = {
    "pdb": (
        "pdb.header_target_pattern",
        "pdb.min_models",
        "pdb.max_models",
        "pdb.require_ter",
    ),
    "csv": (
        "csv.columns",
        "csv.id_column",
        "csv.value_columns",
    ),
}


class ContractError(ValueError):
    """SPEC.md has no parseable submission contract."""


@dataclass
class SubmissionContract:
    raw: dict[str, Any]

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def container(self) -> str:
        return str(self.get("container", UNKNOWN))

    @property
    def artifact(self) -> str:
        return str(self.get("artifact", UNKNOWN))

    @property
    def target_ids(self) -> list[str]:
        value = self.get("target_ids", [])
        return [str(v) for v in value] if isinstance(value, list) else []

    def required_keys(self) -> list[str]:
        return list(COMMON_KEYS) + list(CONTAINER_KEYS.get(self.container, ()))

    def unresolved_fields(self) -> list[str]:
        """Every required key that is missing or ``UNKNOWN``, plus any
        ``UNKNOWN`` nested anywhere else in the block."""
        unresolved: list[str] = []
        for key in self.required_keys():
            value = self.get(key, UNKNOWN)
            if value == UNKNOWN or value is None:
                unresolved.append(key)
        if self.container not in CONTAINER_KEYS and "container" not in unresolved:
            unresolved.append("container")

        def walk(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    walk(v, f"{prefix}.{k}" if prefix else str(k))
            elif isinstance(node, list):
                for item in node:
                    walk(item, prefix)
            elif node == UNKNOWN and prefix not in unresolved:
                unresolved.append(prefix)

        walk(self.raw, "")
        return unresolved

    @property
    def resolved(self) -> bool:
        return not self.unresolved_fields()


def load_contract(spec_path: Path) -> SubmissionContract:
    if not spec_path.exists():
        raise ContractError(f"SPEC.md not found at {spec_path}")
    match = CONTRACT_BLOCK_PATTERN.search(spec_path.read_text(encoding="utf-8"))
    if not match:
        raise ContractError(
            f"{spec_path} has no parseable '## 10. Machine-readable submission "
            "contract' yaml fence. G7 cannot judge a submission without it."
        )
    parsed = yaml.safe_load(match.group(1))
    if not isinstance(parsed, dict):
        raise ContractError(f"{spec_path} section 10 did not parse to a mapping")
    return SubmissionContract(parsed)


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    check: str
    ok: bool
    detail: str = ""
    path: str = ""


@dataclass
class ValidationReport:
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.findings) and all(f.ok for f in self.findings)

    @property
    def failures(self) -> list[Finding]:
        return [f for f in self.findings if not f.ok]

    def add(self, check: str, ok: bool, detail: str = "", path: str = "") -> None:
        self.findings.append(Finding(check, bool(ok), detail, path))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_submission(paths: list[Path], contract: SubmissionContract) -> ValidationReport:
    """Check ``paths`` against a *resolved* contract.

    Raises ``ContractError`` for an unresolved contract: validating against a
    format with ``UNKNOWN`` fields would mean filling them in by guessing.
    """
    unresolved = contract.unresolved_fields()
    if unresolved:
        raise ContractError(f"contract is unresolved ({', '.join(unresolved)}); refusing to guess")

    report = ValidationReport()
    if not paths:
        report.add("files_present", False, "no submission file was produced")
        return report

    pattern = re.compile(str(contract.get("filename_pattern")))
    for path in paths:
        report.add(
            "filename_pattern",
            pattern.fullmatch(path.name) is not None,
            f"{path.name!r} vs /{pattern.pattern}/",
            path.name,
        )

    if contract.container == "pdb":
        _validate_pdb(paths, contract, report)
    elif contract.container == "csv":
        _validate_csv(paths, contract, report)
    return report


def _validate_pdb(paths: list[Path], contract: SubmissionContract, report: ValidationReport) -> None:
    header_re = re.compile(str(contract.get("pdb.header_target_pattern")))
    min_models = int(contract.get("pdb.min_models"))
    max_models = int(contract.get("pdb.max_models"))
    require_ter = bool(contract.get("pdb.require_ter"))
    seen_targets: list[str] = []

    for path in paths:
        name = path.name
        lines = [ln.rstrip("\r\n") for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
        records = [ln for ln in lines if ln.strip()]
        if not records:
            report.add("pdb.non_empty", False, "file is empty", name)
            continue

        match = header_re.match(records[0]) if records[0].startswith("HEADER") else None
        target = match.group("target") if match and "target" in match.groupdict() else None
        report.add("pdb.header_names_target", target is not None, f"first record {records[0][:40]!r}", name)
        if target is not None:
            seen_targets.append(str(int(target)) if target.isdigit() else target)

        report.add("pdb.ends_with_END", records[-1].strip() == "END", f"last record {records[-1][:20]!r}", name)

        # MODEL/ENDMDL structure, serial uniqueness, per-model contents.
        depth_ok = True
        serials: list[str] = []
        n_models = 0
        in_model = False
        atoms_in_model = 0
        ter_in_model = False
        models_without_atoms = 0
        models_without_ter = 0
        bad_coordinates = 0
        for rec in records:
            tag = rec[:6].strip()
            if tag == "MODEL":
                if in_model:
                    depth_ok = False
                in_model = True
                atoms_in_model = 0
                ter_in_model = False
                serials.append(rec[6:].strip())
            elif tag == "ENDMDL":
                if not in_model:
                    depth_ok = False
                in_model = False
                n_models += 1
                models_without_atoms += atoms_in_model == 0
                models_without_ter += not ter_in_model
            elif tag in ("ATOM", "HETATM"):
                if not in_model:
                    depth_ok = False
                atoms_in_model += 1
                try:
                    coords = [float(rec[30:38]), float(rec[38:46]), float(rec[46:54])]
                    if not all(math.isfinite(c) for c in coords):
                        bad_coordinates += 1
                except ValueError:
                    bad_coordinates += 1
            elif tag == "TER":
                ter_in_model = True
        if in_model:
            depth_ok = False

        report.add("pdb.model_endmdl_balanced", depth_ok, "MODEL/ENDMDL nesting and atoms inside models", name)
        report.add(
            "pdb.model_count",
            min_models <= n_models <= max_models,
            f"{n_models} models (allowed {min_models}-{max_models})",
            name,
        )
        report.add(
            "pdb.unique_model_serials",
            len(serials) == len(set(serials)),
            f"{len(serials) - len(set(serials))} duplicate MODEL serial(s)",
            name,
        )
        report.add("pdb.models_have_atoms", models_without_atoms == 0, f"{models_without_atoms} empty model(s)", name)
        if require_ter:
            report.add("pdb.models_have_TER", models_without_ter == 0, f"{models_without_ter} model(s) without TER", name)
        report.add(
            "pdb.coordinates_finite",
            bad_coordinates == 0,
            f"{bad_coordinates} ATOM/HETATM record(s) with unparseable or non-finite x/y/z",
            name,
        )

    expected = {str(int(t)) if t.isdigit() else t for t in contract.target_ids}
    report.add(
        "target_ids.no_duplicates",
        len(seen_targets) == len(set(seen_targets)),
        f"targets seen: {sorted(seen_targets)}",
    )
    report.add(
        "target_ids.set_equality",
        set(seen_targets) == expected,
        f"seen {sorted(set(seen_targets))}, expected {sorted(expected)}",
    )


def _validate_csv(paths: list[Path], contract: SubmissionContract, report: ValidationReport) -> None:
    columns = [str(c) for c in contract.get("csv.columns")]
    id_column = str(contract.get("csv.id_column"))
    value_columns: dict[str, dict[str, Any]] = dict(contract.get("csv.value_columns") or {})
    expected_rows = contract.get("csv.expected_rows")
    expected_ids = set(contract.target_ids)

    all_ids: list[str] = []
    for path in paths:
        name = path.name
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                report.add("csv.non_empty", False, "file is empty", name)
                continue
            rows = list(reader)
        report.add("csv.columns_exact", header == columns, f"got {header}, expected {columns}", name)
        if header != columns:
            continue
        if expected_rows not in (None, UNKNOWN):
            report.add("csv.row_count", len(rows) == int(expected_rows), f"{len(rows)} rows, expected {expected_rows}", name)

        id_index = header.index(id_column)
        ids = [row[id_index] if id_index < len(row) else "" for row in rows]
        all_ids.extend(ids)
        report.add("csv.ragged_rows", all(len(r) == len(header) for r in rows), "every row has every column", name)

        for column, rule in value_columns.items():
            index = header.index(column)
            dtype = str(rule.get("dtype", "float"))
            low = rule.get("min")
            high = rule.get("max")
            n_bad_type = n_nonfinite = n_out_of_range = 0
            for row in rows:
                raw = row[index] if index < len(row) else ""
                try:
                    value = int(raw) if dtype == "int" else float(raw)
                except ValueError:
                    n_bad_type += 1
                    continue
                if isinstance(value, float) and not math.isfinite(value):
                    n_nonfinite += 1
                    continue
                if (low is not None and value < low) or (high is not None and value > high):
                    n_out_of_range += 1
            report.add(f"csv.{column}.type_{dtype}", n_bad_type == 0, f"{n_bad_type} unparseable value(s)", name)
            report.add(f"csv.{column}.no_nan_inf", n_nonfinite == 0, f"{n_nonfinite} NaN/inf value(s)", name)
            report.add(f"csv.{column}.range", n_out_of_range == 0, f"{n_out_of_range} outside [{low}, {high}]", name)

    report.add("target_ids.no_duplicates", len(all_ids) == len(set(all_ids)), f"{len(all_ids) - len(set(all_ids))} duplicate ID(s)")
    report.add(
        "target_ids.set_equality",
        set(all_ids) == expected_ids,
        f"{len(expected_ids - set(all_ids))} missing, {len(set(all_ids) - expected_ids)} unexpected",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    from .. import TRACK_B_ROOT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, default=TRACK_B_ROOT / "SPEC.md")
    parser.add_argument("--check-spec", action="store_true", help="report whether the contract is resolved")
    parser.add_argument("--submission", nargs="*", type=Path, default=[])
    args = parser.parse_args(argv)

    contract = load_contract(args.spec)
    unresolved = contract.unresolved_fields()
    if args.check_spec or not args.submission:
        state = "RESOLVED" if not unresolved else "BLOCKED (unresolved: " + ", ".join(unresolved) + ")"
        print(f"submission contract: container={contract.container} artifact={contract.artifact} -> {state}")
        if unresolved:
            return 2
        if not args.submission:
            return 0
    report = validate_submission(list(args.submission), contract)
    for finding in report.findings:
        print(f"  {'ok  ' if finding.ok else 'FAIL'} {finding.check:<32} {finding.path} {finding.detail}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
