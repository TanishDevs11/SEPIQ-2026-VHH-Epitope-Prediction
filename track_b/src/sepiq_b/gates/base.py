"""The gate framework: one structured result per gate, and the shared context.

A gate is a check that must hold before the next stage is allowed to run. Each
one is a small class with a stable ``gate_id``, a list of gates it depends on,
and a ``run`` method returning a :class:`GateResult`. The runner
(``scripts/run_gates.py``) executes them in dependency order and halts on the
first ``FAIL``.

Two design decisions worth stating:

**Thresholds never live in code.** Every gate reads its own numbers from
``configs/pipeline.yaml`` and records both the measured value and the threshold
it was compared against in its result. A reader of ``reports/gates.md`` can
therefore see *why* a gate passed, not just that it did, and tightening a
threshold needs no code change.

**Results are keyed by data hash.** A recorded PASS is only meaningful for the
data it was computed on. ``GateResult`` carries the dataset's hash and tag, and
:func:`require_fresh_gates` refuses to let a later stage run against a PASS
recorded for different data -- which is what stops "the gates passed last week
on mock" from authorising a real-data training run.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

from .. import REPORT_DIR, SchemaConfig

GATES_JSON = REPORT_DIR / "gates.json"
GATES_MD = REPORT_DIR / "gates.md"


class GateStatus(str, Enum):
    """Outcomes, ordered from best to worst for aggregation purposes.

    ``BLOCKED`` is distinct from ``FAIL`` on purpose: a gate blocked on an
    unresolved spec field or unapproved data access has not found a defect, it
    simply cannot run yet. Conflating the two would make "we don't know"
    indistinguishable from "we checked and it's broken".
    """

    PASS = "PASS"
    WARN = "WARN"
    BLOCKED = "BLOCKED"
    SKIPPED = "SKIPPED"
    FAIL = "FAIL"

    @property
    def is_blocking(self) -> bool:
        return self is GateStatus.FAIL

    @property
    def counts_as_pass(self) -> bool:
        """WARN still lets dependents run; it is an advisory, not a defect."""
        return self in (GateStatus.PASS, GateStatus.WARN)


@dataclass
class Measurement:
    """One measured value with the threshold it was judged against."""

    name: str
    value: Any
    threshold: Any = None
    comparison: str = ""
    status: GateStatus = GateStatus.PASS
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": _jsonable(self.value),
            "threshold": _jsonable(self.threshold),
            "comparison": self.comparison,
            "status": self.status.value,
            "note": self.note,
        }

    def render_value(self) -> str:
        if isinstance(self.value, float):
            return f"{self.value:.4g}"
        if isinstance(self.value, dict):
            return "{...}" if len(self.value) > 4 else str(self.value)
        return str(self.value)

    def render_threshold(self) -> str:
        if self.threshold is None:
            return "-"
        prefix = f"{self.comparison} " if self.comparison else ""
        if isinstance(self.threshold, float):
            return f"{prefix}{self.threshold:.4g}"
        return f"{prefix}{self.threshold}"


@dataclass
class GateResult:
    gate_id: str
    name: str
    status: GateStatus
    measurements: list[Measurement] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    data_hash: str = ""
    data_tag: str = ""
    data_source: str = ""
    duration_seconds: float = 0.0
    depends_on: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "name": self.name,
            "status": self.status.value,
            "measurements": [m.as_dict() for m in self.measurements],
            "messages": list(self.messages),
            "data_hash": self.data_hash,
            "data_tag": self.data_tag,
            "data_source": self.data_source,
            "duration_seconds": round(self.duration_seconds, 3),
            "depends_on": list(self.depends_on),
            "details": _jsonable(self.details),
        }

    def worst_measurement_status(self) -> GateStatus:
        order = [
            GateStatus.PASS,
            GateStatus.SKIPPED,
            GateStatus.WARN,
            GateStatus.BLOCKED,
            GateStatus.FAIL,
        ]
        worst = GateStatus.PASS
        for measurement in self.measurements:
            if order.index(measurement.status) > order.index(worst):
                worst = measurement.status
        return worst


@dataclass
class GateContext:
    """Everything the gates share, so expensive work happens once.

    The splits and the supervised subset are computed by G3 and cached here for
    G4-G6 to reuse; recomputing a StratifiedGroupKFold per gate would be both
    slow and a correctness hazard, because two gates could then disagree about
    which rows are in which fold.
    """

    source: str
    schema: SchemaConfig
    config: dict[str, Any]
    dataset: Any = None
    cache: dict[str, Any] = field(default_factory=dict)
    spec_path: Path = field(default_factory=lambda: REPORT_DIR.parent / "SPEC.md")

    @property
    def data_hash(self) -> str:
        return getattr(self.dataset, "data_hash", "") if self.dataset is not None else ""

    @property
    def data_tag(self) -> str:
        return getattr(self.dataset, "tag", "UNKNOWN") if self.dataset is not None else "UNKNOWN"

    def gate_config(self, key: str) -> dict[str, Any]:
        return dict(self.config.get("gates", {}).get(key, {}))


class Gate(ABC):
    """Base class. Subclasses set the three class attributes and implement
    :meth:`check`; :meth:`run` handles timing, provenance and status roll-up."""

    gate_id: str = ""
    name: str = ""
    depends_on: tuple[str, ...] = ()
    #: True if the gate inspects the corpus (so the runner must load data).
    needs_data: bool = True

    @abstractmethod
    def check(self, context: GateContext) -> GateResult:
        """Do the work. Set ``status`` only for conditions ``run`` cannot infer."""

    def run(self, context: GateContext) -> GateResult:
        started = time.perf_counter()
        result = self.check(context)
        result.duration_seconds = time.perf_counter() - started
        result.gate_id = result.gate_id or self.gate_id
        result.name = result.name or self.name
        result.depends_on = list(self.depends_on)
        result.data_hash = result.data_hash or context.data_hash
        result.data_tag = result.data_tag or context.data_tag
        result.data_source = result.data_source or context.source

        # If the gate did not set a terminal status itself, derive it from the
        # worst individual measurement. This keeps every gate's status
        # consistent with the numbers printed beside it.
        if result.status is None:  # pragma: no cover - defensive
            result.status = result.worst_measurement_status()
        elif result.status == GateStatus.PASS:
            result.status = result.worst_measurement_status()
        return result

    # -- helpers for subclasses --------------------------------------------

    @staticmethod
    def measure_max(
        name: str,
        value: float,
        limit: float | None,
        fail_status: GateStatus = GateStatus.FAIL,
        note: str = "",
    ) -> Measurement:
        """``value`` must be <= ``limit``."""
        status = GateStatus.PASS
        if limit is not None and value > limit:
            status = fail_status
        return Measurement(name, value, limit, "<=", status, note)

    @staticmethod
    def measure_min(
        name: str,
        value: float,
        limit: float | None,
        fail_status: GateStatus = GateStatus.FAIL,
        note: str = "",
    ) -> Measurement:
        """``value`` must be >= ``limit``."""
        status = GateStatus.PASS
        if limit is not None and value < limit:
            status = fail_status
        return Measurement(name, value, limit, ">=", status, note)

    @staticmethod
    def measure_info(name: str, value: Any, note: str = "") -> Measurement:
        """A reported number with no pass/fail opinion."""
        return Measurement(name, value, None, "", GateStatus.PASS, note)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Coerce numpy/pandas scalars so ``json.dump`` cannot choke mid-write."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, GateStatus):
        return value.value
    return value


def write_gate_reports(
    results: Iterable[GateResult],
    json_path: Path | None = None,
    markdown_path: Path | None = None,
    context_note: str = "",
) -> tuple[Path, Path]:
    """Write ``reports/gates.json`` and ``reports/gates.md``.

    Both files hold aggregate statistics only -- never a sequence -- so they
    are safe to commit under the dataset licence.
    """
    results = list(results)
    json_path = json_path or GATES_JSON
    markdown_path = markdown_path or GATES_MD
    json_path.parent.mkdir(parents=True, exist_ok=True)

    tags = {r.data_tag for r in results if r.data_tag and r.data_tag != "UNKNOWN"}
    payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_tag": sorted(tags)[0] if len(tags) == 1 else sorted(tags),
        "context_note": context_note,
        "gates": [r.as_dict() for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(results, context_note), encoding="utf-8")
    return json_path, markdown_path


def render_markdown(results: Iterable[GateResult], context_note: str = "") -> str:
    results = list(results)
    tags = {r.data_tag for r in results if r.data_tag and r.data_tag != "UNKNOWN"}
    tag = sorted(tags)[0] if len(tags) == 1 else "/".join(sorted(tags)) or "UNKNOWN"

    lines: list[str] = [
        "# Track B gate report",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  ",
        f"**Data:** `{tag}`",
        "",
    ]
    if tag == "MOCK":
        lines += [
            "> **Every number in this report is from SYNTHETIC data.** The mock corpus",
            "> has a planted sequence signal and is a pipeline smoke test only. None of",
            "> these values is evidence about the real SEPIQ task.",
            "",
        ]
    if context_note:
        lines += [context_note, ""]

    lines += ["## Summary", "", "| Gate | Name | Status | Time |", "|---|---|---|---|"]
    for result in results:
        lines.append(
            f"| `{result.gate_id}` | {result.name} | **{result.status.value}** | "
            f"{result.duration_seconds:.2f}s |"
        )
    lines.append("")

    for result in results:
        lines += [f"## `{result.gate_id}` — {result.name}", "", f"**Status:** {result.status.value}", ""]
        if result.messages:
            for message in result.messages:
                lines.append(f"- {message}")
            lines.append("")
        if result.measurements:
            lines += ["| Measurement | Value | Threshold | Status |", "|---|---|---|---|"]
            for measurement in result.measurements:
                note = f" — {measurement.note}" if measurement.note else ""
                lines.append(
                    f"| {measurement.name}{note} | `{measurement.render_value()}` | "
                    f"`{measurement.render_threshold()}` | {measurement.status.value} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def load_gate_results(json_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Read a previous run's ``gates.json``, keyed by ``gate_id``."""
    json_path = json_path or GATES_JSON
    if not json_path.exists():
        return {}
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    return {entry["gate_id"]: entry for entry in payload.get("gates", [])}


class StaleGateError(RuntimeError):
    """A later stage was asked to run without a fresh PASS from its gates."""


def require_fresh_gates(
    gate_ids: Iterable[str],
    data_hash: str,
    json_path: Path | None = None,
) -> None:
    """Refuse to continue unless each named gate PASSed on *this* data.

    This is the mechanism that stops a training run inheriting authority from
    gates that were last run on a different corpus -- most importantly, from a
    MOCK run authorising a real-data run.
    """
    recorded = load_gate_results(json_path)
    problems: list[str] = []
    for gate_id in gate_ids:
        entry = recorded.get(gate_id)
        if entry is None:
            problems.append(f"{gate_id}: never run")
            continue
        status = GateStatus(entry["status"])
        if not status.counts_as_pass:
            problems.append(f"{gate_id}: status {status.value}")
            continue
        if entry.get("data_hash") != data_hash:
            problems.append(
                f"{gate_id}: recorded against data_hash "
                f"{str(entry.get('data_hash'))[:12]}..., current data is "
                f"{data_hash[:12]}..."
            )
    if problems:
        raise StaleGateError(
            "Refusing to run: required gates are missing, failed, or were "
            "recorded against different data.\n  "
            + "\n  ".join(problems)
            + "\n\nRun the gates first:  python scripts/run_gates.py --data-source <mock|hf>"
        )
