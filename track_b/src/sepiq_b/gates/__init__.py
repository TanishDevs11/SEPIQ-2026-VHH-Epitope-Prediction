"""Gate registry.

``GATE_SEQUENCE`` is the authoritative order. The runner executes gates in
this order and halts on the first FAIL, so the order encodes the real
dependency structure: there is no point measuring model performance (G5) on a
split that has not been proven leak-free (G3), on labels that have not been
proven self-consistent (G2), in a schema that has not been validated (G1).

Only ``FAIL`` halts. ``BLOCKED`` (implemented and correct, but unable to pass
for a reason outside the repository -- G7 while the submission contract has
``UNKNOWN`` fields) is reported, never counts as a pass, and lets G8 and G9
run, so hygiene and reproducibility evidence is produced on every run.

Gates are registered here as they are implemented. ``scripts/run_gates.py``
reports any gate named in a ``--only`` selection that is not registered, rather
than skipping it quietly.
"""

from __future__ import annotations

from .base import (  # noqa: F401
    Gate,
    GateContext,
    GateResult,
    GateStatus,
    Measurement,
    StaleGateError,
    load_gate_results,
    render_markdown,
    require_fresh_gates,
    write_gate_reports,
)
from .g0_spec import G0SpecGate
from .g1_schema import G1SchemaGate
from .g2_labels import G2LabelLeakageGate
from .g3_splits import G3SplitGate
from .g4_sanity import G4SanityGate
from .g5_performance import G5PerformanceGate
from .g6_calibration import G6CalibrationGate
from .g7_submission import G7SubmissionGate
from .g8_hygiene import G8HygieneGate
from .g9_reproducibility import G9ReproducibilityGate

GATE_SEQUENCE: tuple[type[Gate], ...] = (
    G0SpecGate,
    G1SchemaGate,
    G2LabelLeakageGate,
    G3SplitGate,
    G4SanityGate,
    G5PerformanceGate,
    G6CalibrationGate,
    G7SubmissionGate,
    G8HygieneGate,
    G9ReproducibilityGate,
)

GATES_BY_ID: dict[str, type[Gate]] = {cls.gate_id: cls for cls in GATE_SEQUENCE}

__all__ = [
    "Gate",
    "GateContext",
    "GateResult",
    "GateStatus",
    "Measurement",
    "StaleGateError",
    "GATE_SEQUENCE",
    "GATES_BY_ID",
    "load_gate_results",
    "render_markdown",
    "require_fresh_gates",
    "write_gate_reports",
]
